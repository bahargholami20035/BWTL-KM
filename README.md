# BWTL-KM

**Budgeted Weighted Two-Level Initialization for Large-Scale K-Means Clustering**

BWTL-KM is a research prototype for constructing K-means starting centers
from a bounded set of weighted local representatives. This repository
contains the experiment implementation, all six experiment input arrays,
configuration files, reference measurements, and instructions for running
the experiments.

The method provides an empirical quality–cost trade-off. It is not
uniformly better or faster than the baselines.

## Repository contents

- `run_experiments.py`: experiment runner and algorithm implementations.
- `config.json`: datasets, preprocessing, algorithms, and experiment settings.
- `BWTL_KM_v6_Colab.ipynb`: notebook for smoke, full, ablation, and fairness runs.
- `data/`: all six experiment input arrays, distributed through Git LFS.
- `data/README.md`: dataset sources, attribution, and preparation details.
- `results/`: reference measurements and the data manifest.
- `scripts/generate_full_results_table.py`: complete-results appendix generator.
- `paper/`: manuscript source, compiled manuscript, and generated appendix.
- `requirements.txt`: experiment dependencies.
- `requirements-notebook.txt`: notebook dependencies.
- `CITATION.cff`: software citation metadata.
- `LICENSE`: MIT license for the original software and its documentation.

## Method

For cluster count `k`, representative budget `B`, and `L` chunks, BWTL-KM:

1. Randomly permutes observations with the run seed and divides them into
   disjoint chunks.
2. Allocates `B` requested local clusters across the chunks as evenly as possible.
3. Fits a local clustering model and retains its nonempty centers.
4. Weights each representative by its assigned local population.
5. Fits weighted K-means to the representatives to obtain `k` starting centers.
6. Runs one final K-means fit on the full dataset from those centers.

The code requires `B >= max(L, k)`. Empty local clusters are omitted, so
the realized representative count can be smaller than `B`. The budget is
configured independently of `k` within that constraint.

For the six reported datasets, local fits use `MiniBatchKMeans`.
Meta-clustering and final refinement use full `KMeans`.

See `fit_bwtl` in `run_experiments.py` and `config.json` for exact settings.

## Datasets

All six experiment input arrays are supplied in `data/` through Git LFS.
Reviewers do not need to request the three locally prepared arrays
separately from the author.

| Dataset | Stored array shape | Shape used by the experiment | Experiment preparation |
| --- | ---: | ---: | --- |
| Covtype | 581,012 × 54 | 581,012 × 54 | Robust scaling of all features |
| KDD Cup 99, 10% | 494,021 × 38 | 494,021 × 38 | Three categorical fields removed before caching; robust scaling of numeric features |
| Skin Segmentation | 245,057 × 3 | 245,057 × 3 | B, G, R features; class label excluded; robust scaling |
| Household | 2,049,280 × 9 | 2,049,280 × 7 | Drop timestamp and row index; robust scaling of seven measurements |
| Poker | 1,025,010 × 10 | 1,025,010 × 25 | One-hot encode five suit fields; robust-scale five rank fields |
| Spatial | 434,874 × 4 | 434,874 × 3 | Drop OSM identifier; robust scaling |

The `.npy` files contain the unscaled experiment inputs. The runner
applies the configured scaling and feature transformations when loading
them. The filenames ending in `_cleaned.npy` still contain columns that
the runner subsequently drops or encodes.

Dataset sources, attribution, license information, and Household
missing-row accounting are documented in
[data/README.md](data/README.md).

File sizes, SHA-256 checksums, and processed shapes are recorded in
[results/data_manifest.json](results/data_manifest.json).

The three `sklearn_*.npy` arrays can also be fetched and cached by the
runner if absent, using scikit-learn dataset loaders and OpenML.
That alternative requires internet access. Automatic raw-source
generation is not implemented for Household, Poker, or Spatial;
use the supplied arrays.

## Download the repository and data

Install Git and Git LFS, then run:

```bash
git lfs install
git clone https://github.com/bahargholami20035/BWTL-KM.git
cd BWTL-KM
git lfs pull
git lfs fsck
```

`git lfs pull` downloads the actual dataset files.
`git lfs fsck` checks the local LFS objects for integrity.

LFS pointer files are small text files and cannot be loaded by NumPy.
If data loading encounters a pointer instead of an array, complete
`git lfs pull` before running the experiments.

Use the clone-and-LFS workflow above to obtain the experiment inputs.

## Installation

The recorded experiment environment was Windows 11 with Python 3.13.16,
NumPy 2.5.4, pandas 2.3.3, and scikit-learn 1.9.1.
These are reported historical environment details.
The dependency files provide version ranges rather than an exact
environment lock.

The full benchmark uses dense arrays that must fit in memory.

From the repository root, create a Python environment:

```bash
python -m venv .venv
```

Activate it on Linux or macOS:

```bash
source .venv/bin/activate
```

Or in Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

For command-line experiments:

```bash
python -m pip install -r requirements.txt
```

For notebook use:

```bash
python -m pip install -r requirements-notebook.txt
```

## Notebook quick start

After activating the environment and installing notebook dependencies:

```bash
python -m jupyter lab BWTL_KM_v6_Colab.ipynb
```

Alternatively, open the notebook in VS Code and select the environment
as its kernel.

Launch JupyterLab or VS Code from the repository root because the
notebook locates files using its working directory. The filename retains
`Colab` for historical continuity; the current notebook runs locally
without Google Drive.

1. Leave `RUN_MODE = 'smoke'` and run all cells.
   This tests 5,000 Skin Segmentation rows with `k=2`,
   one seed, and one algorithm.
2. After the smoke test passes, change `RUN_MODE` to
   `'full'`, `'ablation'`, or `'fairness'` and run all cells again.
3. The full benchmark has 990 slots, ablation has 360,
   and fairness has 270.
4. New results are written under `results/reproductions/`,
   separately from the reference measurements.
   Console logs are appended under `results/reproductions/logs/`.
5. Interrupting the kernel stops the benchmark subprocess.
   Rerunning skips completed successful slots.

The notebook creates `results/reproductions/notebook_config.json`
with local paths and `stage_data_to_local_disk=false`;
it does not modify `config.json`.

The full benchmark already includes the study algorithms.
Running the separate ablation and fairness studies repeats those
computations in separate output directories.

Keep the computer awake during long runs.

## Command-line execution

Always provide a separate output directory for new runs.
Otherwise, the reference rows in `results/` may be treated as
already completed experiment slots.

Check the configuration without running the clustering benchmark:

```bash
python run_experiments.py --config config.json --dry-run --output-dir results/reproductions/notebook_checks
```

Run the smoke test:

```bash
python run_experiments.py --config config.json --quick --output-dir results/reproductions
```

Run the full benchmark:

```bash
python run_experiments.py --config config.json --output-dir results/reproductions
```

The smoke test writes to `results/reproductions/smoke_test/`.
The full benchmark writes to `results/reproductions/`.

Completed successful slots are checkpointed and skipped on rerun.
The resume key contains only dataset, `k`, algorithm, and seed.
It does not detect changed preprocessing or hyperparameters.

Use a new output directory whenever experiment settings change.

## Full experiment matrix

`config.json` specifies:

- Six datasets.
- Cluster counts `{2, 3, 5, 10, 15}`.
- Random seeds `{42, 43, 44}`.
- Eleven algorithm variants.

This gives `6 × 5 × 3 × 11 = 990` experiment slots.

The main seven-method comparison includes:

- K-means++.
- Random-start K-means.
- MiniBatchKMeans.
- Parallel Batch K-means.
- BWTL-500.
- BWTL-250.
- BWTL-125.

The full matrix also contains the three-restart K-means++ comparator
and BWTL ablation variants.

## Ablation study

Run the four BWTL-125 variants:

```bash
python run_experiments.py --config config.json --study ablation --output-dir results/reproductions/ablation
```

| Variant | Population weights | Final full-data refinement |
| --- | --- | --- |
| `bwtl_bs125` | Yes | Yes |
| `bwtl_unweighted_bs125` | No | Yes |
| `bwtl_nofullrefine_bs125` | Yes | No |
| `bwtl_unweighted_nofullrefine_bs125` | No | No |

The dedicated ablation study contains 360 slots.

## Fairness study

Run the three-way comparison:

```bash
python run_experiments.py --config config.json --study fairness --output-dir results/reproductions/fairness
```

The study compares:

- K-means++ with `n_init=1`.
- K-means++ with `n_init=3`.
- BWTL-125.

The three-restart comparator uses one K-means estimator configured with
`n_init=3`, returning its lowest-inertia solution.

The dedicated fairness study contains 270 slots.
These studies do not enforce equal CPU work across methods.

## Metrics, runtime, and memory

SSE is calculated against the centers returned by each method.
Calinski–Harabasz and Davies–Bouldin use all observations.

Silhouette uses a deterministic sample of 10,000 observations per seed.
If a cluster is absent from the initial sample, the implementation
replaces a minimal number of sampled positions to include it.

The manuscript ranks methods within matched
`(dataset, k, seed)` blocks.

`runtime_seconds` covers the clustering call, including initialization.
It excludes loading, preprocessing, quality metrics, and writing results.

`peak_memory_delta_mb` samples the process RSS increase every 10 ms.
It is an increase relative to the pre-fit baseline, not total memory use,
and short peaks may be missed.

BWTL and Parallel Batch local fits use up to three workers.
BLAS/OpenMP are limited to one thread per fit.
The recorded machine had four physical CPU cores and 7.825 GiB RAM.

Wall times can change with hardware, system load, and caching.

The Parallel Batch baseline uses ordered contiguous batches and does
not perform a final full-data Lloyd update.

BWTL uses four initializations per local fit and ten in its meta fit.
Its runtime includes these costs. Fewer final Lloyd iterations therefore
do not necessarily imply lower total runtime.

### Iteration fields

`raw_runs.csv` records `t_f`, the number of iterations in the final
full-data Lloyd stage.

- It is `0` for init-only variants and the mapping-only Parallel Batch baseline.
- It is empty for algorithms without a comparable final Lloyd stage,
  such as MiniBatchKMeans.
- For multi-start K-means, it describes the selected solution rather than
  the sum of iterations across all restarts.

The legacy `n_iter` field is retained.
Logs also record the representative budget, weighting and refinement
flags, and effective K-means `n_init`.

## Regenerate the complete-results appendix

From the repository root, run:

```bash
python scripts/generate_full_results_table.py
```

The script reads:

```text
results/summary_mean_std.csv
```

and writes:

```text
paper/generated/full_results_table.tex
```

It does not modify the source CSV or rerun clustering.

The appendix reports all 330 summary rows.
Each row aggregates three seeds and reports mean and sample
standard deviation.

Best values are selected within each `(dataset, k)` block:

- Lower is better for runtime, memory delta, SSE, and Davies–Bouldin.
- Higher is better for Calinski–Harabasz and silhouette.
- Iteration columns are reported but not ranked.

Appendix best-value ties use `math.isclose` with:

```text
rel_tol = 1e-12
abs_tol = 1e-12
```

This script generates the complete-results appendix.
It does not generate the main aggregate-rank, fairness, or ablation
summary tables. The original aggregate-rank analysis script is
not included.

## Reference results and verification status

The CSV files in `results/` contain previously reported measurements.
They are not fresh runs generated when a reader clones the repository.

A prior read-only audit found:

- 990/990 successful main slots.
- 360/360 successful ablation slots.
- 270/270 successful fairness slots.
- No duplicate run keys.

The manuscript summary tables were independently recalculated from
those CSV rows using an inferred numerical tie rule.
That audit rule is separate from the documented best-value rule used
by the complete-results appendix generator.

A CLI smoke test on 5,000 Skin Segmentation rows was run during
repository preparation. Its output was stored under the ignored
`results/reproductions/smoke_test/` directory.

A smoke test is not a reproduction of the complete manuscript
experiment matrix. The complete experiments have not been independently
rerun on a second environment.

The results are descriptive evidence from six datasets and three seeds.
BWTL is not uniformly best: three-restart K-means++ has stronger
aggregate quality ranks in the dedicated fairness study.

The local MiniBatchKMeans centers need not equal exact means of their
final assigned cells. The manuscript gives a conditional bound for
these fitted centers and states the sharper centroid bound only for
exact cell means.

## Remaining reproduction limitations

An executable pipeline reconstructing the Household array from the
original UCI raw file is not included. The prepared experiment input
array is provided through Git LFS, with its checksum recorded in
`results/data_manifest.json`.

The author reports removing 25,979 rows with missing measurements.
Matching that row count alone does not establish byte-for-byte
reconstruction from the raw source.

An exact dependency lock and the original run-time Git commit
identifier are not available. Current repository commits identify the
distributed reproduction package rather than certify the software
state at the time of the historical runs.

Filtered-study `resolved_config.json` files list the unfiltered
algorithms because they are written before command-line filters
are applied. The CSV rows identify the algorithms that actually ran.

The resume mechanism does not detect changed preprocessing or
hyperparameters. Use a new output directory when changing settings.

## Manuscript and citation

The manuscript source is:

```text
paper/BWTL_KM_report.tex
```

The compiled manuscript is:

```text
paper/BWTL_KM_report.pdf
```

Its complete-results appendix is generated using the command above.

`CITATION.cff` records Fatemeh Gholami Ghahderijani as the sole author
of this software. It does not claim a published journal article,
DOI, or arXiv identifier.

## License and content scope

The original software code and its software documentation are released
under the [MIT License](LICENSE), copyright 2026
Fatemeh Gholami Ghahderijani.

The software license does not grant redistribution rights for the
datasets, the manuscript in `paper/`, or the historical measurement
files in `results/`. Third-party packages retain their own licenses.

The six dataset adaptations are distributed through Git LFS.
Original dataset credits, source links, license information, and
documented preparation are listed in
[data/README.md](data/README.md).

The software's MIT license does not replace the dataset license terms.
