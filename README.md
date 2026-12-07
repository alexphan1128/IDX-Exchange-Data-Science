# IDX Exchange Data Science Internship: California Home Price Prediction

This project predicts the final sale price (`ClosePrice`) of California single-family homes from listing data. It walks through the full pipeline: exploring and cleaning MLS sales records, building and comparing regression models, engineering features (including a school-district spatial join), and deploying a simple Streamlit app that predicts a price from a home's size.

**Best result:** Gradient Boosting (deeper trees) on January 2025 sales, with a median absolute percentage error of **2.65%**, an MAE of **$66,197**, and an R² of **0.651**.

---

## Repository structure

```
IDX-Exchange-Data-Science/
├── README.md                     # This file
├── week1_notes.md                # Week 1: project goal, data access, key columns
├── requirements.txt              # Packages for the Streamlit app
├── train_models.py               # Trains the model used by the app → model.joblib
├── app.py                        # Streamlit prediction app
├── model.joblib                  # Trained model loaded by the app
└── notebooks/
    ├── 01_exploration.ipynb          # Week 2: EDA
    ├── 02_preprocessing.ipynb        # Week 3: cleaning, split, training-window test
    ├── 03_baseline_modeling.ipynb    # Week 4: Linear Regression baseline
    ├── 04_modeling_comparison.ipynb  # Week 5: Linear vs. Decision Tree vs. Random Forest
    ├── 05_feature_engineering.ipynb  # Week 6: new features + school-district join
    ├── 05_advanced_models.ipynb      # Week 6–7: feature comparison + Gradient Boosting tuning
    ├── 06_evaluation.ipynb.ipynb     # Week 8: final evaluation
    ├── metrics_summary.csv           # Final Gradient Boosting metrics
    ├── cleaned_california_single_family_sales.csv   # Output of preprocessing
    └── data/
        ├── CRMLSSold2024MM*.csv / CRMLSSold202501*.csv  # Monthly raw sales files
        ├── CRMLSSold20220101_20231231_filled.csv       # Not used in modeling
        └── DistrictAreas2425/                          # CA school-district shapefile
```

---

## Dataset

### Source

- **Sales data:** California Regional MLS (CRMLS) closed-sale records (`CRMLSSold*.csv`), provided through the IDX Exchange internship (`/raw/California`).
- **Months used:** June, July, September, October, November and December 2024, plus January 2025. August 2024 was not available, so there is a one-month gap.
- **School districts:** the California Department of Education's 2024–25 school-district boundary shapefile (`DistrictAreas2425`), used for a spatial join in Week 6.
- The combined `CRMLSSold20220101_20231231_filled.csv` file is in the repo but is excluded from all modeling.

### Size

| Stage | Rows |
|---|---|
| All monthly files combined | 154,367 |
| After filtering to single-family homes with a valid price | **78,580** |
| Training set (Jun–Dec 2024) | 70,436 |
| Test set (Jan 2025) | 8,144 |

The cleaned data covers 59 counties and 911 cities. The median sale price is $900,000 and the median living area is 1,788 sq ft.

### Key columns

| Column | Use |
|---|---|
| `ClosePrice` | **Target**: the final sale price |
| `LivingArea`, `BedroomsTotal`, `BathroomsTotalInteger`, `LotSizeSquareFeet`, `YearBuilt` | Property features |
| `ListPrice`, `DaysOnMarket` | Market features |
| `Latitude`, `Longitude`, `City`, `CountyOrParish` | Location features |
| `CloseDate` | Used to build the time-based train/test split |
| `ListingKey` | Used to remove duplicate listings (not a model feature) |
| `PropertyType`, `PropertySubType` | Used for filtering only |

See `week1_notes.md` for the full column descriptions.

---

## Preprocessing

Done in `02_preprocessing.ipynb`. The output is saved as `notebooks/cleaned_california_single_family_sales.csv`.

1. **Combine** the seven monthly `CRMLSSold` files.
2. **Filter** to `PropertyType == "Residential"` and `PropertySubType == "SingleFamilyResidence"`.
3. **Convert** numeric columns to numbers. Invalid values become missing.
4. **Drop** rows with a missing or non-positive `ClosePrice`, since a supervised model can't learn from them.
5. **Remove duplicate listings** using `ListingKey`.
6. **Handle missing values** inside the model pipeline, fit on training data only so no test information leaks in:
   - Numeric features are filled with the training median, then standardized.
   - Categorical features (`City`, `CountyOrParish`) are filled with `"Unknown"`, then one-hot encoded.
7. **Split by time, not randomly.** January 2025 is the test month, and earlier months are used for training. This mimics using past sales to predict future ones.

### Training-window experiment

To choose how many months to train on, the baseline model was trained on the last 1 to 6 available months and tested on January 2025:

| Training months | Training rows | Test R² |
|---|---|---|
| 1 | 10,618 | 0.6476 |
| 2 | 21,290 | 0.6502 |
| 3 | 33,630 | 0.6504 |
| 4 | 44,525 | 0.6506 |
| 5 | 57,899 | 0.6510 |
| **6** | **70,436** | **0.6511** |

Six months gave the best result, so it was used for every model after this.

### Feature engineering (Week 6)

Added in `05_feature_engineering.ipynb`:

- **`BedBathRatio`**: bedrooms ÷ bathrooms (zero bathrooms treated as missing).
- **`PropertyAge`**: sale year minus `YearBuilt` (negative ages set to missing).
- **`SchoolDistrict`**: each home's latitude/longitude is spatially joined to the 2024–25 school-district boundaries using GeoPandas.

---

## Models tested

All models use the same preprocessing, the same Jun–Dec 2024 training data and the same January 2025 test set, so the comparisons are fair.

### Week 4–5: Baseline and model comparison (original features)

| Model | R² | MAE | RMSE |
|---|---|---|---|
| Linear Regression (baseline) | 0.6511 | $77,432 | $1,009,587 |
| Decision Tree (`max_depth=20`, `min_samples_leaf=5`) | 0.6499 | $76,702 | $1,011,343 |
| Random Forest (50 trees, `max_depth=20`) | 0.6445 | $67,012 | $1,019,098 |

### Week 6: Original vs. engineered features

| Model | Original features R² / MAE | + BedBathRatio, PropertyAge, SchoolDistrict R² / MAE |
|---|---|---|
| Linear Regression | 0.6511 / $77,432 | 0.6510 / $77,532 |
| Decision Tree | 0.6499 / $76,702 | 0.6499 / $76,643 |
| Random Forest | 0.6445 / $67,012 | 0.6477 / $66,920 |

The engineered features made only a small difference. Random Forest improved slightly, and the other two stayed about the same.

### Week 7: Gradient Boosting tuning (engineered features)

| Model | Settings | R² | MAE | RMSE |
|---|---|---|---|---|
| GB – Baseline | 100 trees, lr 0.05, depth 3 | 0.6510 | $72,156 | $1,009,687 |
| **GB – Deeper** | **100 trees, lr 0.05, depth 5** | **0.6514** | **$66,059** | **$1,009,126** |
| GB – More Trees | 200 trees, lr 0.05, depth 3 | 0.6328 | $71,631 | $1,035,755 |
| GB – Faster Learning | 100 trees, lr 0.10, depth 3 | 0.6484 | $69,665 | $1,013,454 |

---

## Best results

Final evaluation of the Gradient Boosting models (`notebooks/metrics_summary.csv`):

| Model | R² | MAE | RMSE | MAPE | MdAPE |
|---|---|---|---|---|---|
| GB – Baseline | 0.6507 | $71,972 | $1,010,092 | 6.17% | 3.10% |
| **GB – Deeper** | **0.6513** | **$66,197** | **$1,009,224** | **4.84%** | **2.65%** |
| GB – More Trees | 0.6279 | $71,051 | $1,042,562 | 5.25% | 2.73% |
| GB – Faster Learning | 0.6512 | $68,866 | $1,009,493 | 5.13% | 2.84% |

**The best model is Gradient Boosting – Deeper.** For a typical January 2025 home, its prediction was within **2.65%** of the actual sale price. Deeper trees helped, while adding more trees made results worse.

### Interpreting the metrics

- **MAE and MdAPE are the most useful metrics here.** They show that most predictions are close to the actual price.
- **RMSE (about $1M) is much larger than MAE (about $66K).** This means a small number of test homes have very large errors. The raw data includes extreme values, such as a $142.6M sale and records with 150+ bathrooms. Squared errors from these few outliers dominate RMSE, and they also hold R² down to about 0.65.
- `ListPrice` is a very strong predictor of `ClosePrice`, which explains much of the low percentage error.

### Limitations and next steps

- Remove or cap extreme outliers and data-entry errors before training, then re-evaluate.
- Try modeling `log(ClosePrice)`, since prices are strongly right-skewed.
- August 2024 is missing from the data.
- Test on more than one month to check that the results hold over time.

---

## Streamlit prediction app (Week 9)

`app.py` is a simple app where a user enters **living area, bedrooms, bathrooms and lot size** and gets a predicted closing price, the price per square foot and a typical price range.

The app uses its own model, trained by `train_models.py`:

- **Features:** `LivingArea`, `BedroomsTotal`, `BathroomsTotalInteger`, `LotSizeSquareFeet`
- **Model:** Gradient Boosting (300 trees, depth 5, learning rate 0.05), trained on `log(ClosePrice)`
- **Cleaning:** the top and bottom 1% of prices, plus the largest 1% of living areas and lot sizes, are removed from the training data
- **Test performance (Jan 2025):** R² 0.22, MAE about $515K, median error about 32%

The app's model is much less accurate than the notebook models because it has no location or list-price inputs. The same house is priced very differently in Fresno and Palo Alto, and the app can't tell them apart. Treat its output as a rough statewide estimate.

---

## How to re-run the project

### 1. Clone the repo and set up Python

Requires Python 3.10+.

```bash
git clone https://github.com/alexphan1128/IDX-Exchange-Data-Science.git
cd IDX-Exchange-Data-Science
pip install -r requirements.txt
pip install jupyter matplotlib seaborn geopandas   # extra packages for the notebooks
```

On a Mac, use `pip3` and `python3` if `pip` or `python` isn't found.

### 2. Run the notebooks

```bash
jupyter notebook
```

Open the `notebooks/` folder and run the notebooks **in order**, from `01_exploration` to `06_evaluation`. Each notebook finds the `CRMLSSold*.csv` files and the school-district shapefile automatically by searching inside the project folder, so no paths need editing.

- `02_preprocessing.ipynb` writes `cleaned_california_single_family_sales.csv`, which the app's training script uses.
- The first cell of the Week 6–8 notebooks installs pinned versions (`numpy==1.26.4`, `pandas==2.2.3`) plus `geopandas`. Restart the kernel after it runs.

### 3. Train the app's model

From the **repo root**:

```bash
python train_models.py
```

This takes about 15 seconds. It prints the test scores and saves `model.joblib`. This step is optional because `model.joblib` is already included, but rerun it if you change the training code or data.

### 4. Launch the app

From the **repo root**:

```bash
streamlit run app.py
```

A browser tab opens at <http://localhost:8501>. Enter the home's details and click **Predict price**. Press **Ctrl + C** in the terminal to stop the app.

**Troubleshooting**

- `command not found: streamlit`: run `python -m streamlit run app.py` instead.
- `model.joblib not found`: run `python train_models.py` from the repo root first.
- `No such file or directory: requirements.txt`: make sure you're in the repo root (`ls` should show `app.py` and `notebooks`).

---

## Tools

Python, pandas, NumPy, scikit-learn, GeoPandas, Matplotlib, Seaborn, Streamlit, joblib, Jupyter
