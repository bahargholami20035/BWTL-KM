# Dataset files

The complete benchmark requires these locally supplied cleaned arrays in this
directory. They are excluded from Git pending dataset redistribution review:

- `household_cleaned.npy`
- `poker_cleaned.npy`
- `spatial_cleaned.npy`

The following datasets are prepared automatically on first use through
`sklearn.datasets` and cached here; their cached `.npy` files are also excluded
from Git:

- `sklearn_covtype.npy` via `fetch_covtype` (581,012 x 54)
- `sklearn_kddcup99_10pct.npy` via `fetch_kddcup99` (494,021 x 38 numeric features)
- `sklearn_skin_segmentation.npy` via `fetch_openml(data_id=1502)` (245,057 x 3)

Expected shapes and source settings are recorded in
`../config.json` and validated before every run.

The researcher identified UCI as the origin of the raw Household, Poker, and
Spatial files. Exact download URLs and licensing details still need to be
recorded. The raw-to-clean transformations for Poker and Spatial were checked
against the existing arrays. The available Household preprocessing script does
not reproduce its cached array as written.
