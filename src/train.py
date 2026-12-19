"""Train, compare and save house price models.

Run from the project root:  python src/train.py
Outputs: models/house_price_model.joblib, models/metrics.json,
         reports/figures/*.png, reports/model_comparison.csv
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import (
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, RandomizedSearchCV, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import (  # noqa: E402
    BINARY_FEATURES,
    CATEGORICAL_FEATURES,
    FEATURES,
    NUMERIC_FEATURES,
    TARGET,
    clean_listings,
)

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "reports" / "figures"
SEED = 42
sns.set_theme(style="whitegrid", context="notebook", palette="deep")
FIG.mkdir(parents=True, exist_ok=True)
(ROOT / "models").mkdir(exist_ok=True)


# ----------------------------------------------------------------- EDA plots
def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=150, bbox_inches="tight")
    plt.close(fig)


def eda(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    sns.histplot(df[TARGET], bins=40, kde=True, ax=ax[0], color="#4C72B0")
    ax[0].set(title="Price distribution (right-skewed)", xlabel="Price (lakh INR)")
    sns.histplot(np.log1p(df[TARGET]), bins=40, kde=True, ax=ax[1], color="#55A868")
    ax[1].set(title="After log transform (used for training)", xlabel="log(1 + price)")
    save(fig, "01_price_distribution.png")

    top = df["locality"].value_counts().head(12).index
    sub = df[df["locality"].isin(top)]
    order = sub.groupby("locality")[TARGET].median().sort_values(ascending=False).index
    fig, ax = plt.subplots(figsize=(10, 5.5))
    sns.boxplot(data=sub, y="locality", x=TARGET, order=order, ax=ax, color="#8172B2",
                fliersize=2)
    ax.set(title="Price by locality (12 most listed)", xlabel="Price (lakh INR)", ylabel="")
    ax.set_xscale("log")
    save(fig, "02_price_by_locality.png")

    fig, ax = plt.subplots(figsize=(8, 5.5))
    sns.scatterplot(data=df, x="carpet_area", y=TARGET, hue="bhk", palette="viridis",
                    alpha=0.7, ax=ax)
    ax.set(title="Carpet area vs price", xlabel="Carpet area (sq ft)", ylabel="Price (lakh INR)")
    ax.set_yscale("log")
    save(fig, "03_area_vs_price.png")

    num = df[[TARGET] + NUMERIC_FEATURES + BINARY_FEATURES]
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(num.corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax,
                annot_kws={"size": 7}, cbar_kws={"shrink": 0.7})
    ax.set_title("Correlation heatmap")
    save(fig, "04_correlation_heatmap.png")

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    sns.boxplot(data=df, x="bhk", y=TARGET, ax=ax[0], color="#4C72B0")
    ax[0].set(title="Price by BHK", xlabel="BHK", ylabel="Price (lakh INR)")
    ax[0].set_yscale("log")
    sns.boxplot(data=df, x="furnishing", y=TARGET, ax=ax[1], color="#55A868",
                order=["Unfurnished", "Semi-Furnished", "Furnished"])
    ax[1].set(title="Price by furnishing", xlabel="", ylabel="")
    ax[1].set_yscale("log")
    save(fig, "05_price_by_bhk_furnishing.png")


# ------------------------------------------------------------------ modelling
def build_preprocessor(scale: bool) -> ColumnTransformer:
    num_steps = [("impute", SimpleImputer(strategy="median", add_indicator=True))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    return ColumnTransformer(
        [
            ("num", Pipeline(num_steps), NUMERIC_FEATURES),
            ("bin", "passthrough", BINARY_FEATURES),
            # Locality has ~190 values: a cross-fitted target encoding (no leakage)
            # captures "how expensive is this area" far better than 190 dummy columns.
            ("loc", TargetEncoder(target_type="continuous", smooth=10.0, random_state=SEED),
             ["locality"]),
            (
                "cat",
                OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=8,
                              sparse_output=False),
                [c for c in CATEGORICAL_FEATURES if c != "locality"],
            ),
        ]
    )


def make_model(estimator, scale=False) -> TransformedTargetRegressor:
    """Pipeline whose target is log-transformed, so errors are relative (percentage-like)."""
    pipe = Pipeline([("prep", build_preprocessor(scale)), ("model", estimator)])
    return TransformedTargetRegressor(regressor=pipe, func=np.log1p, inverse_func=np.expm1)


def scores(y_true, y_pred) -> dict:
    return {
        "R2": r2_score(y_true, y_pred),
        "R2_log": r2_score(np.log1p(y_true), np.log1p(y_pred)),
        "MAE_lakh": mean_absolute_error(y_true, y_pred),
        "RMSE_lakh": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAPE_pct": float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100),
    }


def main() -> None:
    raw = pd.read_csv(ROOT / "data" / "pune_listings_raw.csv")
    df = clean_listings(raw)
    df.to_csv(ROOT / "data" / "pune_listings_clean.csv", index=False)
    print(f"Clean dataset: {df.shape[0]} rows, {df.shape[1]} columns")
    eda(df)

    X, y = df[FEATURES], df[TARGET]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=SEED)

    candidates = {
        "Baseline (median)": make_model(DummyRegressor(strategy="median")),
        "Ridge Regression": make_model(Ridge(alpha=3.0), scale=True),
        "Random Forest": make_model(
            RandomForestRegressor(n_estimators=400, min_samples_leaf=2, n_jobs=-1,
                                  random_state=SEED)),
        "Gradient Boosting": make_model(
            GradientBoostingRegressor(n_estimators=400, learning_rate=0.05, max_depth=3,
                                      subsample=0.8, random_state=SEED)),
        "HistGradientBoosting": make_model(
            HistGradientBoostingRegressor(learning_rate=0.05, max_iter=300, random_state=SEED)),
    }

    cv = KFold(n_splits=5, shuffle=True, random_state=SEED)
    rows = []
    for name, model in candidates.items():
        res = cross_validate(
            model, X_tr, y_tr, cv=cv, n_jobs=-1,
            scoring={"r2": "r2", "mae": "neg_mean_absolute_error"},
        )
        rows.append({
            "Model": name,
            "CV R2 (mean)": res["test_r2"].mean(),
            "CV R2 (std)": res["test_r2"].std(),
            "CV MAE (lakh)": -res["test_mae"].mean(),
        })
        print(f"{name:22s} CV R2={res['test_r2'].mean():.3f}  MAE={-res['test_mae'].mean():.1f} lakh")
    comp = pd.DataFrame(rows).sort_values("CV R2 (mean)", ascending=False)
    comp.to_csv(ROOT / "reports" / "model_comparison.csv", index=False)

    # Tune the best tree ensemble among the contenders.
    best_name = comp[~comp.Model.str.startswith("Baseline")].iloc[0]["Model"]
    print("Tuning:", best_name)
    spaces = {
        "Gradient Boosting": (
            make_model(GradientBoostingRegressor(random_state=SEED)),
            {
                "regressor__model__n_estimators": [200, 400, 600],
                "regressor__model__learning_rate": [0.02, 0.05, 0.1],
                "regressor__model__max_depth": [2, 3, 4, 5],
                "regressor__model__subsample": [0.7, 0.85, 1.0],
                "regressor__model__min_samples_leaf": [1, 3, 5, 10],
            },
        ),
        "Random Forest": (
            make_model(RandomForestRegressor(random_state=SEED, n_jobs=-1)),
            {
                "regressor__model__n_estimators": [300, 500, 800],
                "regressor__model__max_depth": [None, 10, 16],
                "regressor__model__min_samples_leaf": [1, 2, 4],
                "regressor__model__max_features": [0.4, 0.6, 1.0],
            },
        ),
        "HistGradientBoosting": (
            make_model(HistGradientBoostingRegressor(random_state=SEED)),
            {
                "regressor__model__learning_rate": [0.02, 0.05, 0.1],
                "regressor__model__max_iter": [200, 400, 600],
                "regressor__model__max_leaf_nodes": [8, 15, 31],
                "regressor__model__min_samples_leaf": [5, 10, 20],
            },
        ),
    }
    base, grid = spaces.get(best_name, spaces["Gradient Boosting"])
    search = RandomizedSearchCV(base, grid, n_iter=20, cv=cv, scoring="r2",
                                random_state=SEED, n_jobs=-1)
    search.fit(X_tr, y_tr)
    model = search.best_estimator_
    print("Best params:", search.best_params_, f"CV R2={search.best_score_:.3f}")

    # Honest hold-out evaluation (data never touched during tuning).
    pred = model.predict(X_te)
    test = scores(y_te, pred)
    base_test = scores(y_te, candidates["Baseline (median)"].fit(X_tr, y_tr).predict(X_te))
    print("Hold-out:", {k: round(v, 3) for k, v in test.items()})

    # Residual spread, used by the app for an approximate price range.
    log_resid = np.log1p(y_te) - np.log1p(pred)
    interval = {
        "low_factor": float(np.exp(np.quantile(log_resid, 0.1))),
        "high_factor": float(np.exp(np.quantile(log_resid, 0.9))),
    }

    # ---- diagnostic plots
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    ax[0].scatter(y_te, pred, alpha=0.7, color="#4C72B0", edgecolor="white", linewidth=0.4)
    lim = [min(y_te.min(), pred.min()) * 0.9, max(y_te.max(), pred.max()) * 1.1]
    ax[0].plot(lim, lim, "r--", lw=1.2, label="Perfect prediction")
    ax[0].set(xscale="log", yscale="log", xlabel="Actual price (lakh)",
              ylabel="Predicted price (lakh)",
              title=f"Actual vs predicted (R² = {test['R2']:.2f})")
    ax[0].legend()
    pct = (pred - y_te) / y_te * 100
    sns.histplot(pct, bins=30, kde=True, ax=ax[1], color="#C44E52")
    ax[1].axvline(0, color="k", lw=1)
    ax[1].set(title="Prediction error (%)", xlabel="(Predicted - Actual) / Actual × 100")
    save(fig, "06_actual_vs_predicted.png")

    fig, ax = plt.subplots(figsize=(8, 4))
    plot_df = comp.set_index("Model")["CV R2 (mean)"].sort_values()
    sns.barplot(x=plot_df.values, y=plot_df.index, ax=ax, color="#4C72B0")
    for i, v in enumerate(plot_df.values):
        ax.text(max(v, 0) + 0.01, i, f"{v:.3f}", va="center")
    ax.set(title="5-fold cross-validated R² by model", xlabel="R²", ylabel="")
    save(fig, "07_model_comparison.png")

    imp = permutation_importance(model, X_te, y_te, n_repeats=20, random_state=SEED,
                                 scoring="r2", n_jobs=-1)
    imp_df = (pd.DataFrame({"feature": FEATURES, "importance": imp.importances_mean,
                            "std": imp.importances_std})
              .sort_values("importance", ascending=False))
    imp_df.to_csv(ROOT / "reports" / "feature_importance.csv", index=False)
    top = imp_df.head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(top.feature, top.importance, xerr=top["std"], color="#55A868")
    ax.set(title="What drives the price? (permutation importance)",
           xlabel="Drop in R² when the feature is shuffled")
    save(fig, "08_feature_importance.png")

    # ---- refit on all data and save
    final = search.best_estimator_.fit(X, y)
    joblib.dump(final, ROOT / "models" / "house_price_model.joblib", compress=3)

    locality_stats = (df.groupby("locality")[TARGET].agg(["count", "median"])
                      .sort_values("count", ascending=False))
    meta = {
        "best_model": best_name,
        "best_params": {k.replace("regressor__model__", ""): v
                        for k, v in search.best_params_.items()},
        "cv_r2_tuned": float(search.best_score_),
        "holdout": test,
        "baseline_holdout": base_test,
        "interval": interval,
        "n_rows": int(len(df)),
        "n_train": int(len(X_tr)),
        "n_test": int(len(X_te)),
        "localities": locality_stats.index[locality_stats["count"] >= 3].tolist(),
        "ranges": {
            "carpet_area": [float(df.carpet_area.min()), float(df.carpet_area.max())],
            "median_carpet_area_by_bhk": df.groupby("bhk").carpet_area.median().round().to_dict(),
        },
    }
    (ROOT / "models" / "metrics.json").write_text(json.dumps(meta, indent=2, default=float))
    print("Saved model and metrics.")


if __name__ == "__main__":
    main()
