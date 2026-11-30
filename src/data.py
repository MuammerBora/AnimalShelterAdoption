"""
Data loading, intake-outcome matching and feature engineering
for the PawPredict project (Austin Animal Center data).

Both team members import this module, so Logistic Regression and the
Decision Tree are trained on exactly the same rows and features.

Usage:
    from src.data import build_dataset, FEATURES
    df = build_dataset()           # her satır = bir ziyaret
    X, y, groups = df[FEATURES], df["adopted"], df["animal_id"]
"""

from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Dosya yolları ve sabitler
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
INTAKES_CSV = RAW_DIR / "Austin_Animal_Center_Intakes.csv"
OUTCOMES_CSV = RAW_DIR / "Austin_Animal_Center_Outcomes.csv"

DATETIME_FORMAT = "%m/%d/%Y %I:%M:%S %p"   # örn. 01/03/2019 04:19:00 PM
POSITIVE_OUTCOMES = ["Adoption", "Rto-Adopt"]  # hedef = 1
RANDOM_STATE = 42

# Model girdileri, türe göre (proposal: 5 + 7 + 3 = 15)
NUMERIC_FEATURES = ["age_days", "intake_year", "intake_month",
                    "intake_day", "intake_hour"]
CATEGORICAL_FEATURES = ["animal_type", "breed", "primary_color",
                        "intake_type", "intake_condition", "gender",
                        "intake_dayofweek"]
BINARY_FEATURES = ["is_neutered", "is_mixed_breed", "has_name"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES + BINARY_FEATURES

TARGET = "adopted"
GROUP = "animal_id"


# ---------------------------------------------------------------------------
# 1. Yükleme
# ---------------------------------------------------------------------------
def load_raw():
    """Read both CSV files, drop exact duplicate rows, parse the timestamps."""
    if not INTAKES_CSV.exists() or not OUTCOMES_CSV.exists():
        raise FileNotFoundError(
            f"CSV files not found in {RAW_DIR}. Download the dataset from "
            "https://www.kaggle.com/datasets/jackdaoud/animal-shelter-analytics "
            "and put the two CSV files into data/raw/ (see README)."
        )
    intakes = pd.read_csv(INTAKES_CSV).drop_duplicates()
    outcomes = pd.read_csv(OUTCOMES_CSV).drop_duplicates()

    intakes["intake_dt"] = pd.to_datetime(intakes["DateTime"], format=DATETIME_FORMAT)
    outcomes["outcome_dt"] = pd.to_datetime(outcomes["DateTime"], format=DATETIME_FORMAT)
    return intakes, outcomes


# ---------------------------------------------------------------------------
# 2. Kronolojik eşleştirme: her girişe kendisinden sonraki ilk çıkış
# ---------------------------------------------------------------------------
def match_visits(intakes, outcomes):
    """
    One animal can enter the shelter several times, so a plain merge on
    Animal ID would pair visits wrongly. For each intake we take the first
    outcome of the same animal that happens at or after the intake time.
    If that outcome comes after the animal's NEXT intake, it belongs to the
    next visit, so the current visit is left without an outcome (dropped).
    """
    intakes = intakes.sort_values(["Animal ID", "intake_dt"]).copy()
    intakes["next_intake_dt"] = intakes.groupby("Animal ID")["intake_dt"].shift(-1)

    outcomes = outcomes.dropna(subset=["Outcome Type"])
    outcomes = outcomes[["Animal ID", "outcome_dt", "Outcome Type"]]

    visits = pd.merge_asof(
        intakes.sort_values("intake_dt"),
        outcomes.sort_values("outcome_dt"),
        left_on="intake_dt", right_on="outcome_dt",
        by="Animal ID", direction="forward",
    )
    wrong_visit = visits["next_intake_dt"].notna() & (visits["outcome_dt"] > visits["next_intake_dt"])
    visits.loc[wrong_visit, ["outcome_dt", "Outcome Type"]] = np.nan
    return visits


# ---------------------------------------------------------------------------
# 3. Özellik üretimi (sadece giriş anında bilinen bilgiler)
# ---------------------------------------------------------------------------
_AGE_UNIT_DAYS = {"day": 1, "week": 7, "month": 30.44, "year": 365.25}


def age_to_days(text):
    """'2 years' -> 730.5, '3 weeks' -> 21, invalid or negative -> NaN."""
    if not isinstance(text, str):
        return np.nan
    parts = text.split()
    if len(parts) != 2:
        return np.nan
    number, unit = parts
    unit = unit.rstrip("s")
    try:
        days = float(number) * _AGE_UNIT_DAYS[unit]
    except (ValueError, KeyError):
        return np.nan
    return days if days >= 0 else np.nan


def add_features(visits):
    df = pd.DataFrame(index=visits.index)
    df[GROUP] = visits["Animal ID"]

    # sayısal
    df["age_days"] = visits["Age upon Intake"].map(age_to_days)
    df["intake_year"] = visits["intake_dt"].dt.year
    df["intake_month"] = visits["intake_dt"].dt.month
    df["intake_day"] = visits["intake_dt"].dt.day
    df["intake_hour"] = visits["intake_dt"].dt.hour

    # kategorik
    df["animal_type"] = visits["Animal Type"]
    breed = visits["Breed"].str.replace(" Mix", "", regex=False)
    df["breed"] = breed.str.split("/").str[0].str.strip()
    df["primary_color"] = visits["Color"].str.split("/").str[0].str.strip()
    df["intake_type"] = visits["Intake Type"]
    df["intake_condition"] = visits["Intake Condition"]
    sex = visits["Sex upon Intake"].fillna("Unknown")
    df["gender"] = np.select([sex.str.contains("Female"), sex.str.contains("Male")],
                             ["Female", "Male"], default="Unknown")
    df["intake_dayofweek"] = visits["intake_dt"].dt.day_name()

    # ikili (NaN = bilinmiyor, pipeline içinde doldurulur)
    df["is_neutered"] = np.select(
        [sex.str.contains("Neutered|Spayed"), sex.str.contains("Intact")],
        [1.0, 0.0], default=np.nan)
    df["is_mixed_breed"] = visits["Breed"].str.contains("Mix|/", regex=True).astype(int)
    # "*" ile başlayan isimleri barınak sonradan veriyor -> leakage riski.
    # has_name = 1 sadece hayvan kendi ismiyle geldiyse.
    name = visits["Name"].fillna("")
    df["has_name"] = ((name != "") & ~name.str.startswith("*")).astype(int)

    # hedef + asla girdi olmayacak sütun (sadece EDA için)
    df["outcome_type"] = visits["Outcome Type"]
    df[TARGET] = visits["Outcome Type"].isin(POSITIVE_OUTCOMES).astype(int)
    return df


# ---------------------------------------------------------------------------
# 4. Hepsi bir arada
# ---------------------------------------------------------------------------
def build_dataset(verbose=True):
    """Return one row per shelter visit that has a known outcome."""
    intakes, outcomes = load_raw()
    visits = match_visits(intakes, outcomes)
    df = add_features(visits)
    n_all = len(df)
    df = df[df["outcome_type"].notna()].reset_index(drop=True)
    if verbose:
        share = df[TARGET].mean()
        print(f"Intake records: {n_all:,} | with known outcome: {len(df):,} | "
              f"adopted: {df[TARGET].sum():,} ({share:.1%}) | "
              f"not adopted: {(1 - df[TARGET]).sum():,} ({1 - share:.1%})")
    return df


if __name__ == "__main__":
    data = build_dataset()
    print(data[FEATURES].head())
    print(data[FEATURES].isna().sum())


# ---------------------------------------------------------------------------
# 5. Ortak train/test ayrımı (iki model de AYNI test setini kullanır)
# ---------------------------------------------------------------------------
def split_train_test(df):
    """
    Hold out ~20% of the visits as the final test set.
    StratifiedGroupKFold(5) -> first fold = test: every animal is entirely in
    train or in test (grouped by Animal ID) and the class shares stay equal.
    """
    from sklearn.model_selection import StratifiedGroupKFold
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    train_idx, test_idx = next(sgkf.split(df, df[TARGET], groups=df[GROUP]))  # ilk fold = test
    return df.iloc[train_idx].reset_index(drop=True), df.iloc[test_idx].reset_index(drop=True)
