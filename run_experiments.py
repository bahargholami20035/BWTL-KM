#!/usr/bin/env python3
"""Reproducible benchmark for BWTL-KM and clustering baselines.

Every completed run is checkpointed in the selected output directory.
Re-running the command skips successful rows and resumes unfinished slots.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import platform
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

# Prevent nested BLAS/OpenMP pools before importing NumPy/scikit-learn.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import psutil
import sklearn
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.datasets import fetch_covtype, fetch_kddcup99, fetch_openml
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.metrics.pairwise import pairwise_distances_argmin
from sklearn.preprocessing import RobustScaler
from threadpoolctl import threadpool_info, threadpool_limits


METRICS = [
    "runtime_seconds",
    "peak_memory_delta_mb",
    "sse",
    "calinski_harabasz",
    "davies_bouldin",
    "silhouette_sampled",
    "n_iter",
    "t_f",
]

QUICK_SAMPLE_SIZE = 5_000
SKIN_SEGMENTATION_OPENML_ID = 1502


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.json")
    parser.add_argument("--only-dataset", action="append", default=[])
    parser.add_argument("--only-k", action="append", type=int, default=[])
    parser.add_argument("--only-algorithm", action="append", default=[])
    parser.add_argument(
        "--study",
        choices=("all", "ablation", "fairness"),
        default="all",
        help="Run the complete matrix or a named algorithm subset",
    )
    parser.add_argument("--output-dir", help="Optional output directory override")
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run a 5,000-row smoke test using the Skin Segmentation dataset",
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def read_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    base = path.parent.resolve()
    for key in ("data_dir", "output_dir"):
        value = Path(config[key])
        config[key] = str(value if value.is_absolute() else base / value)
    return config


def select_quick_dataset(datasets: list[str], config: dict) -> str:
    """Return the configured Skin Segmentation dataset without assuming its filename."""
    if not datasets:
        raise ValueError("Quick test has no dataset to run after applying filters")

    sklearn_datasets = config.get("sklearn_datasets", {})
    for dataset in datasets:
        spec = sklearn_datasets.get(dataset, {})
        if (
            spec.get("loader") == "fetch_openml"
            and int(spec.get("data_id", -1)) == SKIN_SEGMENTATION_OPENML_ID
        ):
            return dataset

    # Also support a locally supplied Skin Segmentation file with no fetch spec.
    for dataset in datasets:
        normalized_name = Path(dataset).stem.lower().replace("-", "_")
        if "skin" in normalized_name and "segmentation" in normalized_name:
            return dataset

    raise ValueError(
        "Quick test requires the Skin Segmentation dataset to be present in "
        "config['datasets'] (OpenML data_id 1502 or a filename containing "
        "'skin' and 'segmentation')"
    )


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def atomic_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(tmp, index=False)
    os.replace(tmp, path)


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(chunk_size):
            digest.update(block)
    return digest.hexdigest()


def system_info() -> dict:
    cpu_name = platform.processor()
    try:
        text = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore")
        model_lines = [line.split(":", 1)[1].strip() for line in text.splitlines() if line.startswith("model name")]
        if model_lines:
            cpu_name = model_lines[0]
    except Exception:
        pass
    return {
        "timestamp_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "python": sys.version,
        "cpu_model": cpu_name,
        "logical_cpu_count": os.cpu_count(),
        "physical_cpu_count": psutil.cpu_count(logical=False),
        "ram_gib": round(psutil.virtual_memory().total / 2**30, 3),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "threadpools": threadpool_info(),
        "git_commit": git_commit(),
    }


def git_commit() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except Exception:
        return None


def stage_dataset(source: Path, config: dict) -> Path:
    if not config.get("stage_data_to_local_disk", True):
        return source
    stage_dir = Path(
        config.get("local_stage_dir", Path(tempfile.gettempdir()) / "bwtl_km_v6_data")
    )
    stage_dir.mkdir(parents=True, exist_ok=True)
    target = stage_dir / source.name
    if not target.exists() or target.stat().st_size != source.stat().st_size:
        print(f"Staging {source.name} to local runtime disk ...", flush=True)
        shutil.copy2(source, target)
    return target


def materialize_sklearn_dataset(source: Path, config: dict) -> dict | None:
    """Fetch or generate a configured scikit-learn dataset as a local .npy cache."""
    spec = config.get("sklearn_datasets", {}).get(source.name)
    if spec is None:
        return None
    if source.exists():
        return {"provider": "scikit-learn", **spec, "cache_hit": True}

    source.parent.mkdir(parents=True, exist_ok=True)
    loader = spec["loader"]
    print(f"Preparing {source.name} with scikit-learn ({loader}) ...", flush=True)
    if loader == "fetch_covtype":
        raw = fetch_covtype(data_home=str(source.parent / ".sklearn_cache")).data
    elif loader == "fetch_kddcup99":
        bunch = fetch_kddcup99(
            subset=spec.get("subset"),
            percent10=bool(spec.get("percent10", True)),
            data_home=str(source.parent / ".sklearn_cache"),
        )
        # KDD Cup 99 columns 1-3 are byte-string categorical features. The
        # remaining 38 numeric features form a dense, K-Means-compatible view.
        numeric_columns = [i for i in range(bunch.data.shape[1]) if i not in (1, 2, 3)]
        raw = bunch.data[:, numeric_columns].astype(np.float32)
    elif loader == "fetch_openml":
        raw = fetch_openml(
            data_id=int(spec["data_id"]),
            as_frame=False,
            data_home=str(source.parent / ".sklearn_cache"),
        ).data
    else:
        raise ValueError(f"Unsupported scikit-learn dataset loader: {loader}")

    raw = np.asarray(raw, dtype=np.float32)
    tmp = source.with_suffix(source.suffix + ".tmp")
    with tmp.open("wb") as handle:
        np.save(handle, raw, allow_pickle=False)
    os.replace(tmp, source)
    return {"provider": "scikit-learn", **spec, "cache_hit": False}


def preprocess_dataset(raw: np.ndarray, spec: dict | None) -> tuple[np.ndarray, dict]:
    """Apply dataset-specific, reproducible feature selection and encoding.

    Numeric features are robust-scaled. Explicitly categorical integer columns
    are one-hot encoded and are not scaled.
    """
    spec = spec or {}
    drop_columns = sorted(set(map(int, spec.get("drop_columns", []))))
    categorical_columns = sorted(set(map(int, spec.get("categorical_columns", []))))
    n_raw_features = raw.shape[1]
    invalid = [i for i in drop_columns + categorical_columns if i < 0 or i >= n_raw_features]
    if invalid:
        raise ValueError(f"Preprocessing refers to invalid columns: {invalid}")
    overlap = set(drop_columns) & set(categorical_columns)
    if overlap:
        raise ValueError(f"Columns cannot be both dropped and categorical: {sorted(overlap)}")

    numeric_columns = [
        i for i in range(n_raw_features)
        if i not in drop_columns and i not in categorical_columns
    ]
    parts: list[np.ndarray] = []
    if numeric_columns:
        numeric = RobustScaler().fit_transform(raw[:, numeric_columns])
        parts.append(numeric.astype(np.float32, copy=False))

    category_manifest = {}
    configured_categories = spec.get("categories", {})
    for column in categorical_columns:
        configured = configured_categories.get(str(column))
        categories = (
            np.asarray(configured, dtype=raw.dtype)
            if configured is not None
            else np.unique(raw[:, column])
        )
        observed = np.unique(raw[:, column])
        unknown = observed[~np.isin(observed, categories)]
        if len(unknown):
            raise ValueError(
                f"Column {column} contains categories absent from config: {unknown.tolist()}"
            )
        encoded = (raw[:, column, None] == categories[None, :]).astype(np.float32)
        parts.append(encoded)
        category_manifest[str(column)] = [float(value) for value in categories]

    if not parts:
        raise ValueError("Preprocessing removed every feature")
    processed = np.concatenate(parts, axis=1) if len(parts) > 1 else parts[0]
    expected_feature_count = spec.get("expected_feature_count")
    if expected_feature_count is not None and processed.shape[1] != int(expected_feature_count):
        raise ValueError(
            f"Expected {expected_feature_count} processed features, got {processed.shape[1]}"
        )
    manifest = {
        "raw_feature_count": n_raw_features,
        "processed_feature_count": int(processed.shape[1]),
        "dropped_columns_zero_based": drop_columns,
        "numeric_columns_zero_based": numeric_columns,
        "categorical_columns_zero_based": categorical_columns,
        "one_hot_categories": category_manifest,
        "description": spec.get("description", "Robust scaling of numeric features"),
    }
    return processed, manifest


def load_dataset(
    path: Path,
    expected_shape: list[int] | None,
    preprocessing_spec: dict | None,
) -> tuple[np.ndarray, dict]:
    raw = np.load(path, allow_pickle=False)
    if raw.ndim == 1:
        raw = raw.reshape(-1, 1)
    if raw.ndim != 2:
        raise ValueError(f"{path.name}: expected a 2-D array, got {raw.shape}")
    if expected_shape and list(raw.shape) != list(expected_shape):
        raise ValueError(f"{path.name}: expected shape {expected_shape}, got {list(raw.shape)}")
    if not np.isfinite(raw).all():
        raise ValueError(f"{path.name}: NaN or infinite values found")
    return preprocess_dataset(raw, preprocessing_spec)


FitOutput = tuple[np.ndarray, int | None, np.ndarray, int | None]


def measure(
    func: Callable[[], FitOutput],
) -> tuple[np.ndarray, int | None, np.ndarray, int | None, float, float]:
    gc.collect()
    process = psutil.Process(os.getpid())
    baseline = process.memory_info().rss
    peak = baseline
    stop = threading.Event()

    def sample() -> None:
        nonlocal peak
        while not stop.wait(0.01):
            try:
                peak = max(peak, process.memory_info().rss)
            except psutil.Error:
                return

    sampler = threading.Thread(target=sample, daemon=True)
    sampler.start()
    start = time.perf_counter()
    try:
        labels, n_iter, centers, final_n_iter = func()
    finally:
        elapsed = time.perf_counter() - start
        stop.set()
        sampler.join(timeout=1)
        try:
            peak = max(peak, process.memory_info().rss)
        except psutil.Error:
            pass
    return (
        labels,
        n_iter,
        centers,
        final_n_iter,
        elapsed,
        max(0.0, (peak - baseline) / 2**20),
    )


def centers_and_sse(X: np.ndarray, labels: np.ndarray, k: int) -> tuple[np.ndarray, float]:
    centers = np.empty((k, X.shape[1]), dtype=np.float32)
    sse = 0.0
    for cluster in range(k):
        points = X[labels == cluster]
        if len(points) == 0:
            centers[cluster] = 0
            continue
        center = points.mean(axis=0, dtype=np.float64).astype(np.float32)
        centers[cluster] = center
        diff = points - center
        sse += float(np.einsum("ij,ij->", diff, diff, dtype=np.float64))
    return centers, sse


def sse_to_centers(X: np.ndarray, labels: np.ndarray, centers: np.ndarray) -> float:
    """Return SSE against the centers actually produced by an algorithm."""
    if centers.ndim != 2 or centers.shape[1] != X.shape[1]:
        raise ValueError(f"Invalid center shape {centers.shape} for X with shape {X.shape}")
    if labels.shape != (len(X),):
        raise ValueError(f"Invalid label shape {labels.shape}; expected {(len(X),)}")
    if labels.min() < 0 or labels.max() >= len(centers):
        raise ValueError("Labels refer to a center outside the returned center array")
    sse = 0.0
    for cluster, center in enumerate(centers):
        points = X[labels == cluster]
        if len(points):
            diff = points - center
            sse += float(np.einsum("ij,ij->", diff, diff, dtype=np.float64))
    return sse


def shared_silhouette_indices(labels: np.ndarray, size: int, seed: int) -> np.ndarray | None:
    """Create a reproducible silhouette sample with every cluster represented.

    The initial random sample is shared through the seed. If an unusually small
    cluster is absent, only the minimum number of sampled positions is replaced
    to make the silhouette score well-defined.
    """
    n = len(labels)
    if size <= 0 or n <= size:
        return None
    rng = np.random.RandomState(seed + 1_000_003)
    indices = rng.choice(n, size=size, replace=False)
    sampled_labels = labels[indices]
    clusters = np.unique(labels)
    missing = clusters[~np.isin(clusters, np.unique(sampled_labels))]
    if not len(missing):
        return indices

    sampled_counts = {
        cluster: int(np.count_nonzero(sampled_labels == cluster))
        for cluster in np.unique(sampled_labels)
    }
    for cluster in missing:
        replace_at = next(
            position
            for position, sampled_cluster in enumerate(sampled_labels)
            if sampled_counts[sampled_cluster] > 1
        )
        old_cluster = sampled_labels[replace_at]
        candidates = np.flatnonzero(labels == cluster)
        indices[replace_at] = candidates[rng.randint(len(candidates))]
        sampled_labels[replace_at] = cluster
        sampled_counts[old_cluster] -= 1
        sampled_counts[cluster] = 1
    return indices


def calculate_metrics(
    X: np.ndarray,
    labels: np.ndarray,
    k: int,
    runtime: float,
    memory_delta: float,
    n_iter: int | None,
    final_n_iter: int | None,
    centers: np.ndarray,
    silhouette_size: int,
    seed: int,
) -> dict:
    """Calculate quality metrics and record final full-data Lloyd iterations.

    ``t_f`` is zero when an algorithm deliberately omits the final full-data
    refinement, and is null for algorithms without a comparable Lloyd stage.
    ``n_iter`` is retained for backward-compatible algorithm diagnostics.
    """
    unique = np.unique(labels)
    if len(unique) < 2:
        raise ValueError("Algorithm returned fewer than two non-empty clusters")
    if centers.shape[0] != k:
        raise ValueError(f"Algorithm returned {centers.shape[0]} centers; expected {k}")
    sse = sse_to_centers(X, labels, centers)
    indices = shared_silhouette_indices(labels, silhouette_size, seed)
    if indices is None:
        silhouette = silhouette_score(X, labels, metric="euclidean")
    else:
        silhouette = silhouette_score(X[indices], labels[indices], metric="euclidean")
    return {
        "runtime_seconds": runtime,
        "peak_memory_delta_mb": memory_delta,
        "sse": sse,
        "calinski_harabasz": calinski_harabasz_score(X, labels),
        "davies_bouldin": davies_bouldin_score(X, labels),
        "silhouette_sampled": silhouette,
        "n_iter": n_iter,
        "t_f": final_n_iter,
    }


def fit_kmeans(
    X: np.ndarray,
    k: int,
    seed: int,
    config: dict,
    init: str,
    *,
    n_init: int | str | None = None,
) -> FitOutput:
    settings = config["kmeans"]
    effective_n_init = settings["n_init"] if n_init is None else n_init
    model = KMeans(
        n_clusters=k,
        init=init,
        n_init=effective_n_init,
        max_iter=settings["max_iter"],
        tol=settings["tol"],
        random_state=seed,
    ).fit(X)
    iterations = int(model.n_iter_)
    return model.labels_, iterations, model.cluster_centers_.astype(np.float32), iterations


def fit_minibatch(X: np.ndarray, k: int, seed: int, config: dict) -> FitOutput:
    settings = config["minibatch"]
    model = MiniBatchKMeans(
        n_clusters=k,
        init="k-means++",
        batch_size=settings["batch_size"],
        n_init=settings["n_init"],
        max_iter=settings["max_iter"],
        tol=settings["tol"],
        max_no_improvement=settings["max_no_improvement"],
        reassignment_ratio=settings["reassignment_ratio"],
        random_state=seed,
    ).fit(X)
    return model.labels_, int(model.n_iter_), model.cluster_centers_.astype(np.float32), None


def pbt_batch_size(n: int, k: int, settings: dict) -> int:
    value = int(np.ceil(settings["confidence_constant"] * k**2 / settings["error_tolerance"] ** 2))
    return max(100, min(value, n))


def pbt_training_slices(n: int, batch_size: int) -> list[tuple[int, int]]:
    """Return the complete batches used for PBT training.

    Algorithm 1 reserves an incomplete remainder for the final mapping step.
    If the complete dataset is smaller than one requested batch, it is used as
    a single batch so that the baseline remains defined on small datasets.
    """
    if n <= 0 or batch_size <= 0:
        raise ValueError("n and batch_size must be positive")
    if n <= batch_size:
        return [(0, n)]
    complete_end = (n // batch_size) * batch_size
    return [
        (start, start + batch_size)
        for start in range(0, complete_end, batch_size)
    ]


def fit_parallel_batch(X: np.ndarray, k: int, seed: int, config: dict) -> FitOutput:
    settings = config["parallel_batch"]
    batch_size = pbt_batch_size(len(X), k, settings)
    slices = pbt_training_slices(len(X), batch_size)

    def local(item: tuple[int, int, int]) -> np.ndarray:
        batch_id, start, end = item
        model = KMeans(
            n_clusters=k,
            init="random",
            n_init=settings["local_n_init"],
            max_iter=settings["local_max_iter"],
            random_state=seed + batch_id,
        ).fit(X[start:end])
        return model.cluster_centers_.astype(np.float32)

    workers = max(1, min(int(config["num_workers"]), len(slices), os.cpu_count() or 1))
    with ThreadPoolExecutor(max_workers=workers) as executor:
        local_centers = list(executor.map(local, [(i, a, b) for i, (a, b) in enumerate(slices)]))
    representatives = np.vstack(local_centers)
    final = KMeans(
        n_clusters=k,
        init="random",
        n_init=settings["final_n_init"],
        max_iter=config["kmeans"]["max_iter"],
        tol=config["kmeans"]["tol"],
        random_state=seed,
    ).fit(representatives)
    final_centers = final.cluster_centers_.astype(np.float32)
    labels = pairwise_distances_argmin(X, final_centers, metric="euclidean")
    return labels, int(final.n_iter_), final_centers, 0


def fit_bwtl(
    X: np.ndarray,
    k: int,
    seed: int,
    budget: int | None,
    config: dict,
    *,
    weighted: bool = True,
    full_refinement: bool = True,
    local_k_only: bool = False,
) -> FitOutput:
    """Fit Budgeted, population-Weighted Two-Level K-Means.

    The representative budget B is distributed across random disjoint chunks.
    Each representative receives its local population as a weight. The weighted
    meta centers either initialize a final full-data Lloyd run or are mapped
    directly to the full dataset for the no-full-refinement ablation.
    """
    settings = config["bwtl"]
    num_chunks = int(settings["num_chunks"])
    if num_chunks < 1:
        raise ValueError("bwtl.num_chunks must be at least 1")

    if local_k_only:
        local_cluster_counts = [k] * num_chunks
    else:
        if budget is None:
            raise ValueError("A representative budget is required")
        if budget < max(num_chunks, k):
            raise ValueError(
                f"Representative budget {budget} must be at least max(num_chunks, k)="
                f"{max(num_chunks, k)}"
            )
        base_local_k, remainder = divmod(budget, num_chunks)
        local_cluster_counts = [
            base_local_k + (1 if chunk_id < remainder else 0)
            for chunk_id in range(num_chunks)
        ]

    rng = np.random.RandomState(seed)
    chunks = np.array_split(rng.permutation(len(X)), num_chunks)
    use_minibatch = len(X) > int(settings["local_minibatch_threshold"])

    def local(item: tuple[np.ndarray, int, int]) -> list[tuple[np.ndarray, int]]:
        indices, requested_k, chunk_seed = item
        Xi = X[indices]
        actual_k = min(requested_k, len(Xi))
        if use_minibatch:
            model = MiniBatchKMeans(
                n_clusters=actual_k,
                init="k-means++",
                n_init=settings["local_n_init"],
                max_iter=settings["local_max_iter"],
                batch_size=settings["local_minibatch_size"],
                tol=settings["local_tol"],
                max_no_improvement=settings["local_max_no_improvement"],
                reassignment_ratio=settings["local_reassignment_ratio"],
                random_state=chunk_seed,
            ).fit(Xi)
        else:
            model = KMeans(
                n_clusters=actual_k,
                init="k-means++",
                n_init=settings["local_n_init"],
                max_iter=settings["local_max_iter"],
                tol=settings["tol"],
                random_state=chunk_seed,
            ).fit(Xi)
        counts = np.bincount(model.labels_, minlength=actual_k)
        return [
            (model.cluster_centers_[j].astype(np.float32), int(counts[j]))
            for j in range(actual_k)
            if counts[j] > 0
        ]

    seeds = rng.randint(0, np.iinfo(np.int32).max, size=len(chunks))
    workers = max(1, min(int(config["num_workers"]), len(chunks), os.cpu_count() or 1))
    representatives: list[tuple[np.ndarray, int]] = []
    local_jobs = list(zip(chunks, local_cluster_counts, map(int, seeds)))
    with ThreadPoolExecutor(max_workers=workers) as executor:
        for result in executor.map(local, local_jobs):
            representatives.extend(result)

    if len(representatives) < k:
        raise ValueError(f"Only {len(representatives)} non-empty representatives for k={k}")
    points = np.vstack([item[0] for item in representatives]).astype(np.float32)
    weights = np.asarray([item[1] for item in representatives], dtype=np.float64)
    meta = KMeans(
        n_clusters=k,
        init="k-means++",
        n_init=settings["meta_n_init"],
        max_iter=settings["meta_max_iter"],
        tol=settings["tol"],
        random_state=seed,
    )
    if weighted:
        meta.fit(points, sample_weight=weights)
    else:
        meta.fit(points)
    meta_centers = meta.cluster_centers_.astype(np.float32)

    if not full_refinement:
        labels = pairwise_distances_argmin(X, meta_centers, metric="euclidean")
        return labels, int(meta.n_iter_), meta_centers, 0

    final = KMeans(
        n_clusters=k,
        init=meta_centers,
        n_init=1,
        max_iter=settings["final_max_iter"],
        tol=settings["tol"],
        random_state=seed,
    ).fit(X)
    final_iterations = int(final.n_iter_)
    return (
        final.labels_,
        final_iterations,
        final.cluster_centers_.astype(np.float32),
        final_iterations,
    )


def algorithm_runner(name: str, config: dict) -> Callable[[np.ndarray, int, int], FitOutput]:
    if name == "kmeans_pp":
        return lambda X, k, seed: fit_kmeans(X, k, seed, config, "k-means++")
    if name == "kmeans_pp_ninit3":
        return lambda X, k, seed: fit_kmeans(
            X, k, seed, config, "k-means++", n_init=3
        )
    if name == "kmeans_random":
        return lambda X, k, seed: fit_kmeans(X, k, seed, config, "random")
    if name == "minibatch_kmeans":
        return lambda X, k, seed: fit_minibatch(X, k, seed, config)
    if name == "parallel_batch_kmeans":
        return lambda X, k, seed: fit_parallel_batch(X, k, seed, config)
    if name.startswith("bwtl_bs"):
        budget = int(name.removeprefix("bwtl_bs"))
        return lambda X, k, seed: fit_bwtl(X, k, seed, budget, config)
    if name.startswith("bwtl_unweighted_nofullrefine_bs"):
        budget = int(name.removeprefix("bwtl_unweighted_nofullrefine_bs"))
        return lambda X, k, seed: fit_bwtl(
            X,
            k,
            seed,
            budget,
            config,
            weighted=False,
            full_refinement=False,
        )
    if name.startswith("bwtl_unweighted_bs"):
        budget = int(name.removeprefix("bwtl_unweighted_bs"))
        return lambda X, k, seed: fit_bwtl(
            X, k, seed, budget, config, weighted=False
        )
    if name.startswith("bwtl_nofullrefine_bs"):
        budget = int(name.removeprefix("bwtl_nofullrefine_bs"))
        return lambda X, k, seed: fit_bwtl(
            X, k, seed, budget, config, full_refinement=False
        )
    if name == "bwtl_localk":
        return lambda X, k, seed: fit_bwtl(
            X, k, seed, None, config, local_k_only=True
        )
    raise KeyError(f"Unknown algorithm: {name}")


def algorithm_metadata(name: str, config: dict) -> dict:
    """Return explicit settings needed to audit fairness and ablations."""
    metadata = {
        "algorithm_family": name,
        "representative_budget": None,
        "population_weighted": None,
        "full_data_refinement": None,
        "kmeans_n_init": None,
    }
    if name in {"kmeans_pp", "kmeans_random"}:
        metadata["algorithm_family"] = "kmeans"
        metadata["full_data_refinement"] = True
        metadata["kmeans_n_init"] = config["kmeans"]["n_init"]
    elif name == "kmeans_pp_ninit3":
        metadata["algorithm_family"] = "kmeans"
        metadata["full_data_refinement"] = True
        metadata["kmeans_n_init"] = 3
    elif name.startswith("bwtl_"):
        metadata["algorithm_family"] = "bwtl"
        if name != "bwtl_localk":
            metadata["representative_budget"] = int(name.rsplit("bs", 1)[1])
        metadata["population_weighted"] = "unweighted" not in name
        metadata["full_data_refinement"] = "nofullrefine" not in name
        metadata["kmeans_n_init"] = 1 if metadata["full_data_refinement"] else 0
    return metadata


def summarize(raw: pd.DataFrame, output_dir: Path) -> None:
    ok = raw[raw["status"] == "ok"].copy()
    if ok.empty:
        return
    keys = ["dataset", "k", "algorithm"]
    summary = ok.groupby(keys, as_index=False)[METRICS].agg(["mean", "std"])
    summary.columns = ["_".join(filter(None, map(str, col))) for col in summary.columns]
    summary = summary.reset_index(drop=True)
    counts = ok.groupby(keys).size().rename("successful_runs").reset_index()
    summary = summary.merge(counts, on=keys, how="left")
    atomic_csv(output_dir / "summary_mean_std.csv", summary)


def main() -> int:
    args = parse_args()
    config_path = Path(args.config).resolve()
    config = read_config(config_path)
    if args.output_dir:
        config["output_dir"] = str(Path(args.output_dir).resolve())
    output_dir = Path(config["output_dir"])
    if args.quick:
        output_dir = output_dir / "smoke_test"
        config["output_dir"] = str(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    atomic_json(output_dir / "system_info.json", system_info())
    atomic_json(output_dir / "resolved_config.json", config)

    datasets = list(config["datasets"])
    k_values = list(map(int, config["k_values"]))
    seeds = list(map(int, config["seeds"]))
    if args.study != "all":
        study_algorithms = config.get("studies", {}).get(args.study)
        if not study_algorithms:
            raise ValueError(f"No algorithms configured for study: {args.study}")
        configured = set(config["algorithms"])
        missing = set(study_algorithms) - configured
        if missing:
            raise ValueError(
                f"Study {args.study} refers to unconfigured algorithms: {sorted(missing)}"
            )
        config["algorithms"] = list(study_algorithms)
    if args.only_dataset:
        datasets = [name for name in datasets if name in set(args.only_dataset)]
    if args.only_k:
        k_values = [k for k in k_values if k in set(args.only_k)]
    if args.only_algorithm:
        requested_algorithms = set(args.only_algorithm)
        config["algorithms"] = [
            name for name in config["algorithms"] if name in requested_algorithms
        ]
        missing = requested_algorithms - set(config["algorithms"])
        if missing:
            raise ValueError(f"Unknown requested algorithms: {sorted(missing)}")
    if args.quick:
        datasets = [select_quick_dataset(datasets, config)]
        k_values, seeds = [2], seeds[:1]
        config["algorithms"] = config["algorithms"][:1]

    # Fail before downloading data if an algorithm name or required config is invalid.
    for algorithm in config["algorithms"]:
        algorithm_runner(algorithm, config)

    raw_path = output_dir / "raw_runs.csv"
    if raw_path.exists():
        raw = pd.read_csv(raw_path)
    else:
        raw = pd.DataFrame()
    completed = set()
    if not raw.empty:
        completed = set(
            zip(
                raw.loc[raw["status"] == "ok", "dataset"],
                raw.loc[raw["status"] == "ok", "k"].astype(int),
                raw.loc[raw["status"] == "ok", "algorithm"],
                raw.loc[raw["status"] == "ok", "seed"].astype(int),
            )
        )

    planned = len(datasets) * len(k_values) * len(config["algorithms"]) * len(seeds)
    print(f"Planned run slots: {planned}; already completed: {len(completed)}")
    if args.dry_run:
        print("Datasets:", datasets)
        print("k values:", k_values)
        print("algorithms:", config["algorithms"])
        print("seeds:", seeds)
        return 0

    data_manifest = {}
    with threadpool_limits(limits=int(config.get("blas_threads", 1))):
        for dataset in datasets:
            source = Path(config["data_dir"]) / dataset
            sklearn_source = materialize_sklearn_dataset(source, config)
            if not source.exists():
                raise FileNotFoundError(f"Dataset not found: {source}")
            data_manifest[dataset] = {
                "source": str(source),
                "bytes": source.stat().st_size,
                "sha256": sha256_file(source),
            }
            if sklearn_source is not None:
                data_manifest[dataset]["origin"] = sklearn_source
            local_path = stage_dataset(source, config)
            print(f"Loading and scaling {dataset} ...", flush=True)
            X, preprocessing_manifest = load_dataset(
                local_path,
                config.get("expected_shapes", {}).get(dataset),
                config.get("preprocessing", {}).get(dataset),
            )
            if args.quick:
                original_sample_size = len(X)
                sampled = original_sample_size > QUICK_SAMPLE_SIZE
                if sampled:
                    row_indices = np.random.default_rng(seeds[0]).choice(
                        original_sample_size, QUICK_SAMPLE_SIZE, replace=False
                    )
                    X = X[row_indices]
                preprocessing_manifest["smoke_test_sampling"] = {
                    "original_sample_size": original_sample_size,
                    "sample_size": len(X),
                    "seed": seeds[0],
                    "sampled": sampled,
                    "without_replacement": sampled,
                }
            data_manifest[dataset]["preprocessing"] = preprocessing_manifest
            data_manifest[dataset]["processed_shape"] = list(X.shape)
            atomic_json(output_dir / "data_manifest.json", data_manifest)
            print(f"{dataset}: shape={X.shape}, dtype={X.dtype}")

            for k in k_values:
                if k >= len(X):
                    print(f"Skipping {dataset}, k={k}: k >= n_samples")
                    continue
                for algorithm in config["algorithms"]:
                    runner = algorithm_runner(algorithm, config)
                    for seed in seeds:
                        key = (dataset, k, algorithm, seed)
                        if key in completed:
                            print(f"SKIP {key}")
                            continue
                        print(f"RUN  dataset={dataset} k={k} algorithm={algorithm} seed={seed}", flush=True)
                        row = {
                            "dataset": dataset,
                            "n_samples": len(X),
                            "n_features": X.shape[1],
                            "k": k,
                            "algorithm": algorithm,
                            "seed": seed,
                            "status": "failed",
                            "error": "",
                            "finished_utc": "",
                        }
                        row.update(algorithm_metadata(algorithm, config))
                        try:
                            labels, n_iter, centers, final_n_iter, runtime, memory = measure(
                                lambda: runner(X, k, seed)
                            )
                            row.update(
                                calculate_metrics(
                                    X,
                                    labels,
                                    k,
                                    runtime,
                                    memory,
                                    n_iter,
                                    final_n_iter,
                                    centers,
                                    int(config["silhouette_sample_size"]),
                                    seed,
                                )
                            )
                            row["status"] = "ok"
                            completed.add(key)
                            print(f" OK  runtime={runtime:.3f}s memory_delta={memory:.1f}MB")
                        except Exception as exc:
                            row["error"] = f"{type(exc).__name__}: {exc}"
                            traceback.print_exc()
                        row["finished_utc"] = pd.Timestamp.now(tz="UTC").isoformat()
                        raw = pd.concat([raw, pd.DataFrame([row])], ignore_index=True)
                        atomic_csv(raw_path, raw)
                        summarize(raw, output_dir)
                        gc.collect()

            del X
            gc.collect()
            atomic_json(output_dir / "data_manifest.json", data_manifest)

    print(f"Finished. Results: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
