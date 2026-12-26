# Melbourne House Price Prediction — machine learning coursework

Historical team project comparing linear, generalized additive, generalized linear, neural network and support vector approaches with property-related business questions. The original [readme.txt](readme.txt) documents the team's authorship and chapter assignments: Vignesh Govindraj's credited contribution was the SVM and optimisation work; other model chapters belong to the respective teammates. The [SVM/optimisation folder](Vignesh_Govindaraj_SVM_Optimisation/) and original team report, plots, datasets and code remain unchanged.

## Independent future-sale regression benchmark

The AI-assisted extension in `research/` is a separate Python experiment, not a reconstruction of coursework results. It compares a training median baseline, regularized linear regression (Ridge) and RBF support vector regression (SVR). The original R workflows are retained.

### Run locally

Tested with Python 3.12.16 and the pinned direct dependencies in `requirements-research.txt`.

```bash
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements-research.txt
python -m unittest discover -s tests -v
python -m research.benchmark --output output
```

The CLI prints and writes summary metrics and per-sale predictions. Reports can be overwritten by future runs. Dependencies are directly pinned, not a full transitive lock.

### Dataset and protocol

The deterministic generator creates fictional sale observations for 1,200 properties over 2019–2024. The simulated price uses rooms, building/land area, distance, region, type, time effects and noise; some properties sell twice. Missing features and a previously unseen category are deliberately introduced. No addresses, real transactions, external data downloads or private records are used. Values use illustrative AUD units, not current Melbourne valuations.

The split uses a fixed date boundary (1 January 2023). Training contains earlier sales. The holdout retains only the *first* future sale of each property not seen during training. This estimates performance on unseen properties in a later period rather than predicting repeat sales; it is not a spatially blocked validation. The property identifier and target are excluded from predictors. Median imputation, scaling and categorical vocabulary are fitted on training only. Unknown categories are encoded safely. Ridge and SVR regress the natural log of price and invert predictions to AUD before scoring; all hyperparameters are predeclared, with no test-set tuning.

### Observed synthetic run

Default seed 42, 1,515 generated sale rows: 952 training sales (764 properties), 563 future sales. Excluding 67 sales of previously seen properties and 60 repeated future sales leaves 436 unique held-out properties.

| Model | MAE (AUD) | RMSE (AUD) | R² |
| --- | ---: | ---: | ---: |
| Training median | 193,296 | 251,068 | -0.0541 |
| Ridge | 92,911 | 118,711 | 0.7643 |
| RBF SVR | 145,251 | 184,932 | 0.4281 |

Ridge was better than the fixed RBF SVR on all three observed metrics. The data generator embeds a largely log-linear signal; this is not evidence that Ridge or SVR would perform similarly on real market data. Regional error summaries include the new category and missing-region group; a single synthetic experiment is not a fairness or real-market analysis. The code reports all exact metrics.

Eight regression tests cover data generation, chronological/group separation, row order, training-only preprocessing, unknown categories, target leakage, invalid records and metric accounting. The GitHub CI workflow repeats the tests and benchmark.

## Original coursework and next steps

The original work uses R, including e1071, caret, dplyr and ggplot2. The package versions, data source licenses and historical model outputs have not been independently reproduced. Several SVM sketches use random observation splits or whole-dataset predictions; these are not evidence of future unseen-property accuracy. The historical data files and results are not used in the independent extension. Before real-data evaluation, confirm dataset provenance and permission, document repeat-sale identifiers, predeclare geographic/time validation and tuning, and preserve the original team attribution. No current market or financial advice is provided.
