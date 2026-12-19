"""Preprocessing phase — Loan Repayment Risk Assessment System.

Input : data/interim/dataset.csv
Output: data/processed/train_preprocessed.csv
        data/processed/test_preprocessed.csv

Leakage fix (learned in the modelling phase):
    Imputation statistics are no longer computed on the whole dataset.
    The data is split FIRST, every statistic (medians, dummy categories)
    is fitted on the TRAIN part only, and then applied unchanged to TEST.
"""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder

PROJECT_ROOT = Path(__file__).resolve().parents[2]
INTERIM_DIR = PROJECT_ROOT / "data" / "interim"
INPUT_CANDIDATES = [INTERIM_DIR / "dataset.csv", INTERIM_DIR / "output.csv"]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
TRAIN_PATH = PROCESSED_DIR / "train_preprocessed.csv"
TEST_PATH = PROCESSED_DIR / "test_preprocessed.csv"

TARGET = "loan_status"
FLAG_COL = "emp_length_was_missing"
GRADE_MAP = {"A": 1, "B": 2, "C": 3, "D": 4, "E": 5, "F": 6, "G": 7}
HISTORY_MAP = {"N": 0, "Y": 1}
CAT_COLS = ["person_home_ownership", "loan_intent"]


def find_input() -> Path:
    for path in INPUT_CANDIDATES:
        if path.is_file():
            return path
    raise FileNotFoundError(
        "Input file not found. Expected one of:\n"
        + "\n".join(str(p) for p in INPUT_CANDIDATES)
    )


def clean_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Step 1+2: drop exact duplicates, then physically impossible records.

    These two rules are fixed in advance (not learned from data), so they
    are applied to the whole dataset before the split. Missing values are
    preserved here on purpose -- they are handled in Step 3, after splitting.
    """
    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"Duplicates removed : {before - len(df)}")

    before = len(df)
    age_ok = df["person_age"].isna() | df["person_age"].between(18, 100)
    emp_ok = df["person_emp_length"].isna() | df["person_emp_length"].between(0, 50)
    df = df[age_ok & emp_ok].reset_index(drop=True)
    print(f"Impossible removed : {before - len(df)}")
    return df


def preprocess_part(part: pd.DataFrame, emp_median: float,
                    rate_medians: pd.Series, overall_rate_median: float,
                    encoder: OneHotEncoder) -> pd.DataFrame:
    """Apply the train-fitted statistics/encoding to one part (train or test)."""
    part = part.copy()

    # --- Step 3A: employment length -> train median + missingness flag ---
    part[FLAG_COL] = part["person_emp_length"].isna().astype(int)
    part["person_emp_length"] = part["person_emp_length"].fillna(emp_median)

    # --- Step 3B: interest rate -> train median of the same loan grade ---
    # Fallback: overall train median, for a grade unseen/all-missing in train.
    replacement = part["loan_grade"].map(rate_medians)
    part["loan_int_rate"] = (
        part["loan_int_rate"].fillna(replacement).fillna(overall_rate_median)
    )

    # --- Step 4A: fixed mappings for ordered / binary variables ---
    part["loan_grade"] = part["loan_grade"].map(GRADE_MAP)
    part["cb_person_default_on_file"] = part["cb_person_default_on_file"].map(HISTORY_MAP)
    mapped_cols = ["loan_grade", "cb_person_default_on_file"]
    if part[mapped_cols].isna().any().any():
        raise ValueError(f"Unmapped category produced NaN in: {mapped_cols}")
    part[mapped_cols] = part[mapped_cols].astype(int)

    # --- Step 4B: one-hot encoding, categories fitted on train only ---
    encoded = encoder.transform(part[CAT_COLS])
    values = encoded.toarray() if hasattr(encoded, "toarray") else encoded
    dummy_names = []
    for name in encoder.get_feature_names_out(CAT_COLS):
        if name.startswith("person_home_ownership_"):
            dummy_names.append("home_" + name.removeprefix("person_home_ownership_"))
        elif name.startswith("loan_intent_"):
            dummy_names.append("intent_" + name.removeprefix("loan_intent_"))
        else:
            dummy_names.append(name)
    dummies = pd.DataFrame(values, index=part.index, columns=dummy_names, dtype=int)
    return pd.concat([part.drop(columns=CAT_COLS), dummies], axis=1)


def health_check(name: str, part: pd.DataFrame) -> None:
    print(f"--- {name} ---")
    print("Shape               :", part.shape)
    print("Total missing values:", int(part.isna().sum().sum()))
    print("Duplicate rows      :", int(part.duplicated().sum()))
    print("Non-numeric columns :", sum(not pd.api.types.is_numeric_dtype(t) for t in part.dtypes))
    print(f"Default rate        : {100 * part[TARGET].mean():.2f}%")


def main() -> None:
    input_path = find_input()
    df = pd.read_csv(input_path, na_values="?")
    print(f"Input: {input_path}  shape={df.shape}")

    df = clean_rows(df)

    # Split BEFORE learning any statistic (the leakage fix).
    train_df, test_df = train_test_split(
        df, test_size=0.20, random_state=42, stratify=df[TARGET]
    )
    assert len(set(train_df.index) & set(test_df.index)) == 0, "Train/test overlap!"

    # Fit imputation + encoding on TRAIN only.
    emp_median = train_df["person_emp_length"].median()
    rate_medians = train_df.groupby("loan_grade")["loan_int_rate"].median()
    overall_rate_median = train_df["loan_int_rate"].median()
    encoder = OneHotEncoder(drop="first", dtype=int)
    encoder.fit(train_df[CAT_COLS])

    print(f"Train emp median    : {emp_median}")
    print("Train rate medians by grade:\n", rate_medians.round(2).to_string())

    train_pp = preprocess_part(train_df, emp_median, rate_medians,
                               overall_rate_median, encoder)
    test_pp = preprocess_part(test_df, emp_median, rate_medians,
                              overall_rate_median, encoder)

    assert train_pp.columns.equals(test_pp.columns), "Train/test columns differ!"

    health_check("Train", train_pp)
    health_check("Test", test_pp)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    train_pp.to_csv(TRAIN_PATH, index=False)
    test_pp.to_csv(TEST_PATH, index=False)
    print(f"Saved: {TRAIN_PATH}")
    print(f"Saved: {TEST_PATH}")


if __name__ == "__main__":
    main()
