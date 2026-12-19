# Dataset files

The six `.npy` arrays in this directory are the **unscaled inputs** to the
benchmark. `run_experiments.py` validates their raw shapes and applies
`RobustScaler` when loading them. The filenames ending in `_cleaned.npy` still
contain the columns that the experiment later drops or encodes. The arrays use
`float32` and are stored in Git LFS.

| Array | Stored shape | Shape used by the experiment | Preparation |
| --- | ---: | ---: | --- |
| `sklearn_covtype.npy` | 581,012 x 54 | 581,012 x 54 | Keep all 54 features; robust scaling. |
| `sklearn_kddcup99_10pct.npy` | 494,021 x 38 | 494,021 x 38 | Remove three byte-string categorical fields before caching; robust scaling. |
| `sklearn_skin_segmentation.npy` | 245,057 x 3 | 245,057 x 3 | Keep B, G, R; exclude the class label; robust scaling. |
| `household_cleaned.npy` | 2,049,280 x 9 | 2,049,280 x 7 | Drop Unix timestamp and sequential row index; robust scaling of seven measurements. |
| `poker_cleaned.npy` | 1,025,010 x 10 | 1,025,010 x 25 | One-hot encode five suit columns with fixed categories 1–4; robust scaling of five rank columns. |
| `spatial_cleaned.npy` | 434,874 x 4 | 434,874 x 3 | Drop OSM identifier; robust scaling of longitude, latitude, and altitude. |

The three `sklearn_*.npy` files can also be regenerated on first use by the
loaders specified in `../config.json`. `results/data_manifest.json` records the
SHA-256 hashes of the committed arrays. Full Git LFS downloads are needed to
run the benchmark; LFS pointer files alone cannot be loaded by NumPy.

## Sources and attribution

UCI lists the original datasets below under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The repository distributes feature-only, `float32` `.npy` adaptations; labels
are excluded, and the experiment applies the preparation in the table above.
Credit and license terms for each original dataset follow.

| Array | Original dataset and credit |
| --- | --- |
| `sklearn_covtype.npy` | [Blackard, J. (1998). Covertype. UCI Machine Learning Repository.](https://doi.org/10.24432/C50K5N) |
| `sklearn_kddcup99_10pct.npy` | [Stolfo, S., Fan, W., Lee, W., Prodromidis, A., & Chan, P. (1999). KDD Cup 1999 Data. UCI Machine Learning Repository.](https://doi.org/10.24432/C51C7N) |
| `sklearn_skin_segmentation.npy` | [Bhatt, R. & Dhall, A. (2009). Skin Segmentation. UCI Machine Learning Repository.](https://doi.org/10.24432/C5T30C) |
| `household_cleaned.npy` | [Hebrail, G. & Berard, A. (2006). Individual Household Electric Power Consumption. UCI Machine Learning Repository.](https://doi.org/10.24432/C58K54) |
| `poker_cleaned.npy` | [Cattral, R. & Oppacher, F. (2002). Poker Hand. UCI Machine Learning Repository.](https://doi.org/10.24432/C5KW38) |
| `spatial_cleaned.npy` | [Kaul, M. (2013). 3D Road Network (North Jutland, Denmark). UCI Machine Learning Repository.](https://doi.org/10.24432/C5GP51) |

The cached arrays match their expected shapes and recorded hashes. Their field
values were also checked against the feature definitions. Poker and Spatial
were previously checked against their raw source files.

For Household, the researcher confirmed that rows with missing measurements
were removed. The [UCI source](https://doi.org/10.24432/C58K54) has 2,075,259
rows; a [published analysis](https://pmc.ncbi.nlm.nih.gov/articles/PMC13507100/)
reports 25,979 rows with missing measurements. Removing that number leaves
2,049,280 rows, matching this array. The local
array contains no NaN or infinite values, and its row-index column runs from
0 through 2,049,279. The available raw-data preprocessing script does not
reproduce the cached array byte-for-byte as written, so this count and the
researcher's confirmation do not establish its exact construction history.
