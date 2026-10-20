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
Spatial files. The original dataset records are:

| Local array | Original UCI dataset record | License stated by UCI |
| --- | --- | --- |
| `household_cleaned.npy` | [Individual Household Electric Power Consumption](https://doi.org/10.24432/C58K54) | CC BY 4.0 |
| `poker_cleaned.npy` | [Poker Hand](https://doi.org/10.24432/C5KW38) | CC BY 4.0 |
| `spatial_cleaned.npy` | [3D Road Network (North Jutland, Denmark)](https://doi.org/10.24432/C5GP51) | CC BY 4.0 |

These links identify the original datasets and their stated licenses; they do
not establish the complete lineage of the local `.npy` arrays. The raw-to-clean
transformations for Poker and Spatial were checked against the existing arrays.
The available Household preprocessing script does not reproduce its cached
array as written. Keep these arrays out of Git until their exact provenance is
confirmed and attribution requirements are reviewed.
