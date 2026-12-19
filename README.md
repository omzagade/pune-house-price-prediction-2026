# 🏠 Pune House Price Prediction

An end-to-end machine learning project that predicts the asking price of a residential
property in Pune from its location, size and amenities, with a small web app on top.

**Hold-out results (186 unseen listings):** R² = **0.69** on price (0.82 on log-price),
mean absolute error ≈ **₹37 lakh**, typical error ≈ **24%**. A naive "always predict the median"
model scores R² < 0, so the model is learning real signal.

![Actual vs predicted](reports/figures/06_actual_vs_predicted.png)

## What this project covers

| Stage | What was done |
|-------|---------------|
| Data | 930 scraped Pune property listings (price, area, floor, parking, locality, ...) |
| Cleaning | Parsed `1.75 Cr` / `61.6 Lac` prices, `6 out of 12` floors, `2 Covered, 1 Open` parking; extracted BHK, property type and locality from free-text titles; merged spelling variants of the same locality; removed duplicates and impossible areas |
| EDA | Price distribution, price by locality, area vs price, correlations ([figures](reports/figures)) |
| Modelling | Ridge, Random Forest, Gradient Boosting, HistGradientBoosting vs a median baseline; 5-fold CV; randomized hyper-parameter search |
| Evaluation | Untouched 20% hold-out set; R², MAE, RMSE, MAPE; error plots; permutation importance |
| Deployment | Streamlit app giving a price estimate with an approximate 80% range |

## Decisions worth knowing about

* **Data leakage avoided.** The raw file has a `Rate_per_SqFt` column. It is simply price ÷ area,
  so using it would let the model "see" the answer. It is excluded.
* **Log-transformed target.** House prices are right-skewed; training on `log(price)` makes errors
  proportional (a ₹10 lakh miss matters more on a ₹50 lakh flat than on a ₹5 crore one).
* **Locality encoding.** ~190 localities for 930 rows is too sparse for one-hot encoding, so locality
  uses a cross-fitted target encoding (computed inside each CV fold, so no leakage). This lifted
  the best model's CV R² from ≈0.61 to ≈0.65.
* **Missing values** are imputed inside the sklearn `Pipeline` (median + missing-indicator), so the
  same preprocessing is applied at training and prediction time.

## Model comparison (5-fold CV on the training split)

| Model | CV R² | CV MAE (lakh) |
|-------|-------|---------------|
| Gradient Boosting (tuned → **final**) | 0.66 | 45 |
| HistGradientBoosting | 0.64 | 46 |
| Random Forest | 0.64 | 45 |
| Ridge Regression | 0.36 | 50 |
| Median baseline | -0.09 | 93 |

Full table: [`reports/model_comparison.csv`](reports/model_comparison.csv).
Top drivers of price: BHK, locality, area per bedroom, property type
([`reports/figures/08_feature_importance.png`](reports/figures/08_feature_importance.png)).

## Run it

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python src/train.py                       # cleans data, trains, saves model + figures (~2 min)
streamlit run app/streamlit_app.py        # opens the web app
```

## Project structure

```
data/      raw scraped listings and the cleaned table
src/       features.py (cleaning), train.py (EDA + modelling), predict.py (inference)
app/       streamlit_app.py
models/    saved pipeline (house_price_model.joblib) and metrics.json
reports/   figures and model comparison tables
```

## Limitations (honest ones)

* Prices are **asking prices** from a listing site, not registered sale prices.
* Only ~900 rows: the model is least reliable for luxury homes (>₹5 Cr) and for rarely listed localities.
* No exact location, builder reputation, age of building or listing date, which all affect price.
* Predictions are a guide, not a valuation.

## Ideas for next steps

Add geocoded distance to IT parks / metro, use builder/society as a feature, try XGBoost/LightGBM
and SHAP explanations, scrape more listings, and track experiments with MLflow.
