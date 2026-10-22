# BWTL-KM

Budgeted Weighted Two-Level Initialization for Large-Scale K-Means Clustering
is a research prototype for constructing starting centers from a bounded set
of local representatives. This repository preserves the implementation used
for the experiments in the accompanying manuscript. The method is competitive
on several reported quality measures, but is not uniformly better or faster
than the baselines.

## Method

For cluster count `k`, representative budget `B`, and `L` chunks, BWTL-KM:

1. Randomly permutes observations with the run seed and divides them into
   disjoint chunks.
2. Allocates `B` requested local clusters across the chunks as evenly as possible.
3. Fits a local clustering model and keeps its nonempty centers as representatives.
4. Weights each representative by its assigned local population.
5. Fits weighted K-means to the representatives to obtain `k` starting centers.
6. Runs one final K-means fit on the full dataset from those centers.

The code requires `B >= max(L, k)`. Empty local clusters are omitted, so the
realized representative count can be smaller than `B`. `B` is configured
independently of `k` within that constraint. On the six reported large datasets,
local fits use `MiniBatchKMeans`; meta-clustering and final refinement use full
`KMeans`. See `fit_bwtl` in `run_experiments.py` and `config.json` for exact settings.

## Datasets

The runner expects these `.npy` arrays in `data/`. The first three are fetched
and cached automatically on first use, which requires internet access. The
last three are local cleaned arrays and are not generated automatically.

| Dataset | Raw shape | Used shape | Source and experiment preprocessing |
| --- | ---: | ---: | --- |
| Covtype | 581,012 × 54 | 581,012 × 54 | `fetch_covtype`; robust scaling |
| KDD Cup 99, 10% | 494,021 × 38 | 494,021 × 38 | `fetch_kddcup99`; discard three categorical fields before caching; robust scaling |
| Skin Segmentation | 245,057 × 3 | 245,057 × 3 | OpenML ID 1502; B, G, R features; robust scaling |
| Household | 2,049,280 × 9 | 2,049,280 × 7 | UCI source; drop timestamp and row index; robust scaling |
| Poker | 1,025,010 × 10 | 1,025,010 × 25 | UCI source; one-hot encode five suit fields; robust-scale five rank fields |
| Spatial | 434,874 × 4 | 434,874 × 3 | UCI source; drop OSM identifier; robust scaling |

The researcher confirmed UCI as the origin of the three local datasets. Their
original records and UCI-stated CC BY 4.0 licenses are linked in
`data/README.md`. The exact lineage of the local `.npy` files remains to be
confirmed, so they stay out of Git. To run the full matrix, provide
`household_cleaned.npy`, `poker_cleaned.npy`, and `spatial_cleaned.npy` in `data/`
with the shapes above. The current Household preprocessing script does not
recreate its cached array as written; Poker and Spatial transformations were
independently checked against their raw files. See `data/README.md`.

## Installation and quick start

The recorded experiments used Windows 11, Python 3.13.16, NumPy 2.5.4,
pandas 2.3.3, and scikit-learn 1.9.1. `requirements.txt` gives compatible
version ranges rather than an exact lockfile. The complete dense datasets
must fit in memory.

From the repository root, create and activate a Python environment, then run:

```bash
python -m venv .venv
python -m pip install -r requirements-notebook.txt
python -m jupyter lab BWTL_KM_v6_Colab.ipynb
```

Activate `.venv` before the last two commands. In VS Code, open the notebook
and select that environment as its kernel. Launch JupyterLab or VS Code from
the repository root because the notebook locates files using its working
directory. The filename retains `Colab` for historical continuity; the current
notebook runs locally without Google Drive.

1. Leave `RUN_MODE = 'smoke'` and run all cells. This downloads Skin Segmentation
   if needed and tests 5,000 rows with `k=2`, one seed, and one algorithm.
2. After it passes, change `RUN_MODE` in the first code cell to `'full'`,
   `'ablation'`, or `'fairness'` and run all cells again.
3. The full benchmark has 990 slots, ablation has 360, and fairness has 270.
   The full benchmark already includes the study algorithms; running each
   separate study as well repeats those computations in separate directories.
4. New results persist under `results/reproductions/`, separate from the
   reference CSV measurements in `results/`. Console logs are appended under
   `results/reproductions/logs/`.
5. Interrupting the kernel stops its benchmark subprocess. Rerunning skips
   completed successful slots. Keep the same configuration when resuming;
   use a new `RESULTS_DIR` if experiment settings change.

The notebook creates `results/reproductions/notebook_config.json` with local
paths and `stage_data_to_local_disk=false`; `config.json` is not modified. The local
Household, Poker, and Spatial arrays are required only for the full, fairness,
or ablation modes. Keep the computer awake during long runs.

## Run from the command line

The CLI can run directly with `config.json`. Always provide a separate output
directory for new runs so the previously reported rows in `results/` are not
treated as completed slots:

```bash
python run_experiments.py --config config.json --dry-run --output-dir results/reproductions/notebook_checks
python run_experiments.py --config config.json --quick --output-dir results/reproductions
python run_experiments.py --config config.json --output-dir results/reproductions
```

The smoke test writes to `results/reproductions/smoke_test/`; the full benchmark
writes to `results/reproductions/`. Completed experiment slots are checkpointed
and skipped on rerun.
The resume key contains only dataset, `k`, algorithm, and seed: it does not
detect changed preprocessing or hyperparameters. Use a new output directory
when any experiment setting changes.

## Full matrix, ablation, and fairness studies

`config.json` specifies six datasets, `k` in `{2, 3, 5, 10, 15}`, seeds
`{42, 43, 44}`, and 11 algorithm variants: 990 full-matrix slots. The main
seven-method comparison uses K-means++, random K-means, MiniBatchKMeans,
Parallel Batch, and BWTL budgets 500, 250, and 125. The full matrix also
contains the three-start fairness comparator and BWTL ablation variants.

Run the four BWTL-125 ablations:

```bash
python run_experiments.py --config config.json --study ablation --output-dir results/reproductions/ablation
```

The four variants are `bwtl_bs125` (weighted + final refinement),
`bwtl_unweighted_bs125` (unweighted + final refinement),
`bwtl_nofullrefine_bs125` (weighted, init-only), and
`bwtl_unweighted_nofullrefine_bs125` (unweighted, init-only).

Run the three-way fairness comparison, including one K-means++ estimator
configured with `n_init=3`:

```bash
python run_experiments.py --config config.json --study fairness --output-dir results/reproductions/fairness
```

The standard K-means baselines use `n_init=1`; `kmeans_pp_ninit3` uses three
restarts in one fit. These dedicated studies repeat variants already in the
full matrix in separate timing passes. They do not enforce equal CPU work.

`raw_runs.csv` records `t_f`, the number of iterations in the final full-data
Lloyd stage. It is `0` for init-only variants and empty for algorithms without a
comparable final Lloyd stage. The legacy `n_iter` field is retained. The log also
records the representative budget, weighting/refinement flags, and effective
K-Means `n_init` for each run.

## Metrics, runtime, and memory

SSE is calculated against the centers returned by each method.
Calinski–Harabasz and Davies–Bouldin use all observations. Silhouette uses a
deterministic sample of 10,000 observations per seed, with minimal sample
replacements if a cluster is missing. The manuscript ranks algorithms within
matched `(dataset, k, seed)` blocks. Its numerical tie convention and table
generation code are not yet recorded in the repository.

`runtime_seconds` covers the entire clustering call, including initialization,
but excludes loading, preprocessing, quality metrics, and writing results.
`peak_memory_delta_mb` samples the process RSS increase every 10 ms; it is not
total memory use. BWTL and Parallel Batch local fits use up to three workers,
while BLAS/OpenMP are limited to one thread per fit. The recorded machine had
four physical CPU cores and 7.825 GiB RAM. Wall times may change with hardware,
load, and caching.

The Parallel Batch baseline uses ordered contiguous batches and performs no
final full-data Lloyd update. BWTL uses four initializations per local fit and
ten in its meta fit. Its total runtime includes these costs. The three-start
K-means++ comparator is a stronger quality check, but its compute schedule is
not identical to BWTL's. Fewer final Lloyd iterations do not imply less total
wall time.

## Reported results and verification status

The CSV files in `results/` contain previously reported measurements, not
fresh runs made while preparing this repository. A read-only audit found
990/990 successful main slots, 360/360 ablation slots, and 270/270 fairness
slots with no duplicate run keys. The manuscript tables were independently
recalculated from those CSV rows with an inferred numerical tie rule. The
original table-generation code is missing, and the complete experiments have
not been independently rerun on a second environment.

The documented CLI smoke test was run during repository preparation on 5,000
Skin Segmentation rows. Its new output is kept under the ignored
`results/reproductions/smoke_test/` directory; it is not a reproduction of the
manuscript's full experiment matrix.

The results are descriptive evidence from six datasets and three seeds. BWTL
is not uniformly best: three-start K-means++ has stronger aggregate quality
ranks in the dedicated fairness study. The local MiniBatchKMeans centers used
by the code need not equal exact means of their final assigned cells. The
manuscript now gives a conditional bound valid for these fitted centers and
states the sharper centroid bound only for exact cell means. The implementation
and reported measurements are preserved.

Additional reproduction limits: the current Household raw-data preprocessing
script does not recreate its cached array as written; local-array provenance,
attribution and redistribution review, an exact dependency lock, and an
immutable Git commit for the recorded runs are not yet available. Filtered-study
`resolved_config.json` files list the unfiltered algorithms because they are
written before command-line filters are applied; the CSV rows show what ran.

## Manuscript, citation, and acknowledgments

The manuscript source is in `paper/BWTL_KM_report.tex`; the compiled version
is `paper/BWTL_KM_report.pdf`. Its complete-results appendix is generated from
`results/summary_mean_std.csv` by running
`python scripts/generate_full_results_table.py`. Add an arXiv link and final
bibliographic citation after publication. `CITATION.cff` records Fatemeh
Gholami Ghahderijani as the sole author of this software; it does not yet claim
a published paper, DOI, or arXiv identifier.

## License and content scope

The original software code and its software documentation are released under
the [MIT License](LICENSE), copyright 2026 Fatemeh Gholami Ghahderijani.
This does not grant redistribution rights for the datasets, the manuscript in
`paper/`, or the historical measurement files in `results/`; those materials
are outside the software license. Third-party packages retain their own
licenses. Check the relevant rights before redistributing any non-code material.

The experiments use NumPy, pandas, scikit-learn, and threadpoolctl, with
dataset access through scikit-learn, OpenML, and UCI. The three local datasets'
UCI records state CC BY 4.0, but the exact local-array provenance and any
additional third-party attribution still need review before redistribution.
