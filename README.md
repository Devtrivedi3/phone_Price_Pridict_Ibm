# Mobile Price Prediction

A Streamlit application that estimates a mobile phone's listed price in Indian rupees from its brand and specifications. The project reads the supplied CSV automatically, trains a regression model, and provides both a prediction form and a dataset overview.

## Project files

```text
.
├── app.py
├── Mobile Price Prediction Datatset.csv
├── requirements.txt
├── mobile_price_prediction_project_report.pdf
└── README.md
```

Keep the CSV in the same folder as `app.py`. The filename is used directly by the application and must remain `Mobile Price Prediction Datatset.csv`.

## Run the application

From this project folder, create and activate a virtual environment, install the requirements, and start Streamlit.

### Linux or macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run app.py
```

### Windows PowerShell

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```

Streamlit prints a local URL when the app starts. Open that URL in a browser. No CSV upload is required for the supplied dataset.

## What the app provides

- **Predict a price:** choose a manufacturer and enter rating, RAM, storage, screen size, rear camera, selfie camera, and battery capacity. Submit the form to see the estimated price.
- **Dataset & model:** review the record and brand counts, median listed price, missing-value count, price distribution, model description, and a preview of the source rows.
- **Automatic loading:** the app reads the CSV next to `app.py` and caches the fitted model for the current CSV contents.
- **Unlisted brands:** users can enter a manufacturer that was not in the training data. The encoder ignores unseen brand categories, and the model uses the numeric specifications.

## Dataset

The supplied CSV has 836 usable records and these relevant columns:

| CSV column | Meaning |
| --- | --- |
| `Brand me` | Product name text used to derive a manufacturer label |
| `Ratings` | User rating out of 5 |
| `RAM` | Memory capacity in GB |
| `ROM` | Storage capacity in GB |
| `Mobile_Size` | Screen size in inches |
| `Primary_Cam` | Rear camera resolution in MP |
| `Selfi_Cam` | Selfie camera resolution in MP |
| `Battery_Power` | Battery capacity in mAh |
| `Price` | Listed price and prediction target, in rupees |

The CSV also includes an unnamed index column. It is not used as a model feature. The source has 68 normalized manufacturer groups and 313 missing values across model input fields; 269 are in `Selfi_Cam`.

## Model and validation

The app normalizes manufacturer labels from `Brand me`, converts numeric fields, and removes rows with missing or negative prices. Numeric inputs are filled with training-set medians. Brand values are filled with the most frequent training value and one-hot encoded; unseen categories are ignored.

The model is an `ExtraTreesRegressor` inside a scikit-learn pipeline. It uses 500 trees, `min_samples_leaf=2`, `max_features=0.9`, and random state 42. Prices are log-transformed with `log1p` during fitting and converted back with `expm1` for predictions.

Validation uses an 80/20 train/test split with random state 42. On the 168 held-out rows, the results are:

| Metric | Result |
| --- | ---: |
| Mean absolute error (MAE) | Rs. 5,045.24 |
| Median absolute error | Rs. 131.52 |
| R-squared | 0.4296 |
| Test rows | 168 |

The app displays rounded values such as an MAE of Rs. 5,045 and an R-squared score of 0.43.

## Technologies

| Package or technology | Use |
| --- | --- |
| Python | Application code and model workflow |
| Streamlit | Web interface, forms, tabs, charts, metrics, and CSV preview |
| pandas | CSV loading and tabular data preparation |
| NumPy | Numeric operations and target transformation functions |
| scikit-learn | Imputation, one-hot encoding, regression pipeline, data split, and evaluation metrics |

Install package versions from `requirements.txt`.

## Limitations

Prices are highly skewed: the dataset median is Rs. 1,697 and the maximum is Rs. 573,000. A few expensive records make the mean absolute error much larger than the median absolute error. The dataset is limited in size and contains missing input values. The fixed random holdout does not measure performance on future devices or current retail prices. Treat predictions as dataset-based estimates, not live retail quotes.
