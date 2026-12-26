"""Synthetic future-sale benchmark; no real addresses or historical market data."""
import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVR

NUMERIC = ["rooms", "distance_km", "land_m2", "building_m2", "sale_month"]
CATEGORICAL = ["property_type", "region"]
REQUIRED = ["property_id", "sale_date", "price_aud", *NUMERIC[:-1], *CATEGORICAL]


def synthetic_sales(n_properties=1200, seed=42):
    """Fictitious property characteristics, sale dates, repeat sales and price noise."""
    if n_properties < 1:
        raise ValueError("n_properties must be positive")
    rng = np.random.default_rng(seed)
    records = []
    for i in range(n_properties):
        first_month = int(rng.integers(0, 72))
        kind = rng.choice(["house", "unit", "townhouse"], p=[0.6, 0.25, 0.15])
        region = rng.choice(["north", "south", "east", "west"])
        if first_month >= 48 and rng.random() < 0.15:
            region = "new_zone"  # Unseen category at historical calibration.
        rooms = int(rng.integers(2, 6))
        distance = float(rng.uniform(1, 35))
        building = max(45, 37 * rooms + rng.normal(0, 20))
        land = max(50, building + rng.uniform(30, 500)) if kind == "house" else max(30, building * 0.8)
        property_effect = rng.normal(0, 0.09)
        months = [first_month]
        if rng.random() < 0.35:
            repeat_month = first_month + int(rng.integers(6, 24))
            if repeat_month < 72:
                months.append(repeat_month)
        for month in months:
            region_effect = {"north": 0.0, "south": 0.17, "east": 0.1,
                             "west": -0.07, "new_zone": -0.03}[region]
            type_effect = {"house": 0.13, "unit": -0.12, "townhouse": 0.02}[kind]
            log_price = (12.50 + 0.08 * rooms + 0.0025 * building
                         + 0.00025 * land + 0.40 * np.exp(-distance / 9)
                         + 0.002 * month + region_effect + type_effect
                         + property_effect + rng.normal(0, 0.12))
            records.append({
                "property_id": f"DEMO_{i:05d}",
                "sale_date": pd.Timestamp("2019-01-01") + pd.DateOffset(months=month),
                "price_aud": round(float(np.exp(log_price)), 2),
                "rooms": rooms, "distance_km": distance, "land_m2": land,
                "building_m2": building, "property_type": kind, "region": region,
            })
    sales = pd.DataFrame(records)
    # Missingness is injected after the target is generated, not inferred from price.
    for column in ["land_m2", "building_m2", "region"]:
        sales.loc[rng.random(len(sales)) < 0.08, column] = np.nan
    return sales


@dataclass
class TemporalSplit:
    train: pd.DataFrame
    test: pd.DataFrame
    excluded_known_property: int
    excluded_repeat_future: int
    future_rows: int


def split_sales(sales, cutoff="2023-01-01"):
    """Train on earlier sales; score the first future sale of each unseen property."""
    if not set(REQUIRED).issubset(sales.columns) or sales.empty:
        raise ValueError("missing required fields or no observations")
    if (sales.property_id.isna().any() or
            not sales.property_id.map(lambda x: isinstance(x, str) and bool(x.strip())).all()):
        raise ValueError("property identifiers must be nonempty strings")
    if not pd.api.types.is_datetime64_any_dtype(sales.sale_date) or sales.sale_date.isna().any():
        raise ValueError("sale dates must be valid datetime values")
    if sales.duplicated(["property_id", "sale_date"]).any():
        raise ValueError("duplicate property/date sale")
    if not pd.api.types.is_numeric_dtype(sales.price_aud) or (
            not np.isfinite(sales.price_aud).all() or (sales.price_aud <= 0).any()):
        raise ValueError("price must be finite and positive")
    for col in NUMERIC[:-1]:
        if not pd.api.types.is_numeric_dtype(sales[col]):
            raise ValueError(f"{col} must be numeric")
        values = sales[col].dropna()
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError(f"{col} must be finite and nonnegative when observed")
    for col in CATEGORICAL:
        if not sales[col].dropna().map(lambda x: isinstance(x, str) and bool(x.strip())).all():
            raise ValueError(f"{col} must be text when observed")
    boundary = pd.Timestamp(cutoff)
    ordered = sales.sort_values(["sale_date", "property_id"])
    train = ordered[ordered.sale_date < boundary].copy()
    future = ordered[ordered.sale_date >= boundary].copy()
    unseen = future[~future.property_id.isin(train.property_id)]
    test = unseen.drop_duplicates("property_id", keep="first").copy()
    if train.empty or test.empty:
        raise ValueError("cutoff leaves no training or eligible future rows")
    return TemporalSplit(train, test, len(future) - len(unseen),
                         len(unseen) - len(test), len(future))


def features(sales):
    frame = sales[NUMERIC[:-1] + CATEGORICAL].copy()
    frame["sale_month"] = (sales.sale_date.dt.year - 2019) * 12 + sales.sale_date.dt.month - 1
    return frame[NUMERIC + CATEGORICAL]


def preprocessor():
    return ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUMERIC),
        ("categorical", make_pipeline(SimpleImputer(strategy="most_frequent"),
                                     OneHotEncoder(handle_unknown="ignore")), CATEGORICAL),
    ])


def model_pipeline(regressor):
    # Fit both imputation and category vocabularies only to the training frame.
    return TransformedTargetRegressor(
        regressor=make_pipeline(preprocessor(), regressor),
        func=np.log, inverse_func=np.exp,
    )


def fit_models(train):
    x, y = features(train), train.price_aud
    return {
        "ridge": model_pipeline(Ridge(alpha=1.0)).fit(x, y),
        "rbf_svr": model_pipeline(SVR(C=10.0, epsilon=0.05, gamma="scale")).fit(x, y),
    }


def predict_models(train, test):
    predictions = pd.DataFrame({
        "property_id": test.property_id.to_numpy(),
        "sale_date": test.sale_date.to_numpy(),
        "region": test.region.to_numpy(),
        "actual": test.price_aud.to_numpy(),
        "median": np.full(len(test), train.price_aud.median()),
    })
    for name, model in fit_models(train).items():
        predictions[name] = model.predict(features(test))
    return predictions


def metrics(predictions):
    result = {}
    groups = [("all", predictions), *[
        (f"region:{region}", group)
        for region, group in predictions.groupby(predictions.region.fillna("(missing)"))
    ]]
    for region, group in groups:
        result[region] = {
            model: {
                "rows": len(group),
                "mae_aud": float(mean_absolute_error(group.actual, group[model])),
                "rmse_aud": float(root_mean_squared_error(group.actual, group[model])),
                "r2": float(r2_score(group.actual, group[model])) if len(group) > 1
                      and group.actual.nunique() > 1 else None,
            }
            for model in ["median", "ridge", "rbf_svr"]
        }
    return result


def evaluate(n_properties=1200, seed=42, cutoff="2023-01-01"):
    sales = synthetic_sales(n_properties, seed)
    split = split_sales(sales, cutoff)
    predictions = predict_models(split.train, split.test)
    summary = {
        "seed": seed, "cutoff": cutoff, "generated_sales": len(sales),
        "train_rows": len(split.train), "train_properties": split.train.property_id.nunique(),
        "future_rows": split.future_rows, "excluded_known_property": split.excluded_known_property,
        "excluded_repeat_future": split.excluded_repeat_future, "test_rows": len(split.test),
        "train_end": split.train.sale_date.max().date().isoformat(),
        "test_start": split.test.sale_date.min().date().isoformat(),
        "test_end": split.test.sale_date.max().date().isoformat(),
        "metrics": metrics(predictions),
    }
    return summary, predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--properties", type=int, default=1200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, help="directory for generated reports")
    args = parser.parse_args()
    summary, predictions = evaluate(args.properties, args.seed)
    print(json.dumps(summary, indent=2, allow_nan=False))
    if args.output:
        args.output.mkdir(parents=True, exist_ok=True)
        predictions.to_csv(args.output / "predictions.csv", index=False)
        (args.output / "metrics.json").write_text(
            json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
