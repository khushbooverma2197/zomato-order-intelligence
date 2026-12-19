"""Feature engineering shared by training (Part B) and serving (Part E).

build_features is always the first step of every saved pipeline, wrapped as
FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts}).
"""
from functools import lru_cache

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.common import DATA, SEED

# Columns a request / raw order row must provide for build_features.
INPUT_COLUMNS = ["restaurant_id", "order_ts", "city", "items", "order_value_inr", "distance_km",
                 "rider_load", "weather", "payment_mode", "promo_used"]
NUMERIC_FEATURES = ["distance_km", "rider_load", "items", "order_value_inr", "promo_used", "hour_sin", "hour_cos",
                    "is_peak", "rest_rating", "avg_prep_min", "price_tier", "restaurant_freq", "dist_x_rain"]
CATEGORICAL_FEATURES = ["city", "weather", "payment_mode", "cuisine", "distance_band"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
DISTANCE_BINS = [0, 3, 7, np.inf]
DISTANCE_LABELS = ["short", "medium", "long"]

# Leakage register (Stage 1 + Stage 2): columns of orders.csv that are NOT model inputs.
LEAKAGE_REGISTER = [
    ("order_id", "identifier; no causal information, would let a model memorise rows"),
    ("customer_id", "identifier; high-cardinality, personal (quasi-)identifier, not needed"),
    ("restaurant_id", "raw id replaced by restaurant attributes (joined) and a training-set frequency encoding"),
    ("order_ts", "raw timestamp replaced by hour, cyclical hour and peak flag"),
    ("delivery_time_min", "Stage 1 target; recorded after delivery, so also a leak for Stage 2"),
    ("cancelled", "Stage 2 target; outcome known only after the order ends"),
    ("refund_issued", "recorded after the order outcome (1 for every cancelled order) - direct target leak"),
    ("prep_time_min", "EXCLUDED: realised kitchen time of this order, only known when the food is ready, i.e. after the ETA is "
                      "shown; the restaurant's historical avg_prep_min (restaurants.csv) is used instead"),
    ("rider_load", "KEPT (listed for the decision): number of orders already assigned to the rider is known by dispatch at order time"),
    ("is_value_outlier", "Part A audit flag derived from order_value_inr; redundant with the raw value"),
]


@lru_cache(maxsize=1)
def _restaurants() -> pd.DataFrame:
    r = pd.read_csv(DATA / "restaurants.csv").rename(columns={"rating": "rest_rating"})
    return r.set_index("restaurant_id")


def build_features(df: pd.DataFrame, freq_counts: dict) -> pd.DataFrame:
    """Raw order rows -> model feature frame. freq_counts = training-set restaurant order counts."""
    df = df.reset_index(drop=True)
    rest = _restaurants()
    rid = df["restaurant_id"].astype(int)
    out = pd.DataFrame(index=df.index)
    for c in ["distance_km", "rider_load", "items", "order_value_inr", "promo_used"]:
        out[c] = pd.to_numeric(df[c], errors="coerce").astype(float)
    hour = pd.to_datetime(df["order_ts"], format="ISO8601").dt.hour
    out["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    out["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    out["is_peak"] = hour.between(19, 21).astype(float)
    joined = rest.reindex(rid.values)
    for c in ["rest_rating", "avg_prep_min", "price_tier"]:
        out[c] = joined[c].to_numpy(dtype=float)
    out["restaurant_freq"] = rid.map(lambda i: freq_counts.get(int(i), 0)).astype(float)
    weather = df["weather"].astype(object).where(df["weather"].notna(), np.nan)
    rain = weather.isin(["rain", "heavy_rain"]).astype(float)
    out["dist_x_rain"] = out["distance_km"] * rain
    for c in ["city", "weather", "payment_mode"]:
        out[c] = df[c].astype(object).where(df[c].notna(), np.nan)
    out["cuisine"] = joined["cuisine"].to_numpy(dtype=object)
    band = pd.cut(out["distance_km"], bins=DISTANCE_BINS, labels=DISTANCE_LABELS, right=False)
    out["distance_band"] = band.astype(object).where(band.notna(), "missing")
    return out[FEATURES]


def training_freq_counts(train: pd.DataFrame) -> dict:
    return {int(k): int(v) for k, v in train["restaurant_id"].value_counts().to_dict().items()}


def make_preprocessor(linear: bool) -> ColumnTransformer:
    """linear=True -> drop='first' one-hot so the design matrix with intercept has full column rank."""
    num = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    cat = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(drop="first" if linear else None, handle_unknown="ignore", sparse_output=False))])
    return ColumnTransformer([("num", num, NUMERIC_FEATURES), ("cat", cat, CATEGORICAL_FEATURES)])


def feature_step(freq_counts: dict) -> FunctionTransformer:
    return FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})


def make_pipeline(model, freq_counts: dict, linear: bool, pipeline_cls=Pipeline, sampler=None):
    steps = [("features", feature_step(freq_counts)), ("prep", make_preprocessor(linear))]
    if sampler is not None:
        steps.append(("sampler", sampler))
    steps.append(("model", model))
    return pipeline_cls(steps)


def load_split(name: str) -> pd.DataFrame:
    return pd.read_csv(DATA / f"{name}.csv")


def eta_val_split(train: pd.DataFrame):
    """The single ETA validation split used for every val_rmse, the RF OOB comparison and XGBoost early stopping."""
    return train_test_split(train, test_size=0.2, random_state=SEED)
