"""Part A cleaning: four ordered cleaning steps, post-cleaning assertions, outlier flags and train-only imputation."""
import numpy as np
import pandas as pd

CITIES = ["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"]
MISSING_COLS = ["distance_km", "prep_time_min", "rider_load", "weather"]
IMPUTE_NUMERIC = ["distance_km", "prep_time_min", "rider_load"]
TS_MIN = pd.Timestamp("2026-01-01 00:00")
TS_MAX = pd.Timestamp("2026-04-30 23:59")


def load_raw_orders(path="data/orders.csv") -> pd.DataFrame:
    # keep the text "NA" in weather until cleaning step 2; only empty cells become NaN
    return pd.read_csv(path, keep_default_na=False, na_values=[""])


def _missing(df: pd.DataFrame) -> int:
    return int(df[MISSING_COLS].isna().sum().sum())


def parse_order_ts(s: pd.Series) -> pd.Series:
    """Parse the two known formats separately, each with its own explicit format string."""
    s = s.astype(str).str.strip()
    year_first = s.str.match(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}$")
    day_first = s.str.match(r"^\d{2}/\d{2}/\d{4} \d{2}:\d{2}$")
    out = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]")
    out[year_first] = pd.to_datetime(s[year_first], format="%Y-%m-%d %H:%M")
    out[day_first] = pd.to_datetime(s[day_first], format="%d/%m/%Y %H:%M")
    return out


def parse_inr(s: pd.Series) -> pd.Series:
    cleaned = s.astype(str).str.replace("INR", "", regex=False).str.replace(",", "", regex=False).str.strip()
    return pd.to_numeric(cleaned, errors="raise").astype(float)


def clean_orders(df: pd.DataFrame):
    """Apply cleaning steps 1-4 in order. Returns (cleaned frame, log rows)."""
    log = [{"step": "raw", "description": "raw file as loaded", "rows": len(df), "missing_cells": _missing(df)}]

    # step 1: exact duplicates
    df = df.drop_duplicates(keep="first").reset_index(drop=True)
    log.append({"step": "1", "description": "remove exact duplicate rows (keep first)", "rows": len(df), "missing_cells": _missing(df)})

    # step 2: standardise strings
    df = df.copy()
    for col in df.select_dtypes(include=["object", "string"]).columns:
        df[col] = df[col].where(df[col].isna(), df[col].astype(str).str.strip())
    df["city"] = df["city"].str.title().replace({"Bangalore": "Bengaluru"})
    df["weather"] = df["weather"].replace({"NA": np.nan})
    log.append({"step": "2", "description": "strip strings, title-case city, Bangalore->Bengaluru, weather 'NA'->missing", "rows": len(df), "missing_cells": _missing(df)})

    # step 3: correct types
    df["order_value_inr"] = parse_inr(df["order_value_inr"])
    df["order_ts"] = parse_order_ts(df["order_ts"])
    log.append({"step": "3", "description": "order_value_inr text->float; order_ts parsed per explicit format", "rows": len(df), "missing_cells": _missing(df)})

    # step 4: impossible values (NaN distance is kept; only negative values are impossible)
    bad = (df["items"] == 0) | (df["distance_km"] < 0)
    df = df.loc[~bad].reset_index(drop=True)
    log.append({"step": "4", "description": "remove items == 0 and distance_km < 0", "rows": len(df), "missing_cells": _missing(df)})
    return df, log


def assert_clean(df: pd.DataFrame) -> None:
    assert not df.duplicated().any(), "duplicate rows remain"
    assert set(df["city"].unique()) == set(CITIES), f"unexpected cities: {sorted(df['city'].unique())}"
    assert (df["items"] >= 1).all(), "items < 1 present"
    d = df["distance_km"].dropna()
    assert (d > 0).all(), "non-positive distance present"
    assert df["order_ts"].notna().all(), "unparsed order_ts"
    assert df["order_ts"].between(TS_MIN, TS_MAX).all(), "order_ts outside 2026-01-01..2026-04-30 23:59"
    assert pd.api.types.is_numeric_dtype(df["order_value_inr"]), "order_value_inr not numeric"


def iqr_fences(values: pd.Series):
    q1, q3 = values.quantile([0.25, 0.75])
    iqr = q3 - q1
    return q1 - 1.5 * iqr, q3 + 1.5 * iqr


def flag_outliers(train: pd.DataFrame, test: pd.DataFrame):
    """Fences from the training set only; flagged rows are kept, never removed or capped."""
    lo, hi = iqr_fences(train["order_value_inr"])
    train, test = train.copy(), test.copy()
    for df in (train, test):
        df["is_value_outlier"] = ((df["order_value_inr"] < lo) | (df["order_value_inr"] > hi)).astype(int)
    return train, test, {"lower_fence": float(lo), "upper_fence": float(hi)}


def impute_train_test(train: pd.DataFrame, test: pd.DataFrame):
    """Medians (numeric) and mode (weather) learned on train only, applied to both."""
    values = {c: float(train[c].median()) for c in IMPUTE_NUMERIC}
    values["weather"] = train["weather"].mode().iloc[0]
    train, test = train.copy(), test.copy()
    for df in (train, test):
        for c, v in values.items():
            df[c] = df[c].fillna(v)
    assert train.isna().sum().sum() == 0 and test.isna().sum().sum() == 0, "missing values remain after imputation"
    return train, test, values
