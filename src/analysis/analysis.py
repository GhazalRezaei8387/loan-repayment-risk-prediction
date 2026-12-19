"""
Raw Data Analysis
Read-only analysis and summary output.
No data cleaning or modification.

Input:
    data/interim/dataset.csv

"""

from pathlib import Path
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

INTERIM_DIR = PROJECT_ROOT / "data" / "interim"

INPUT_CANDIDATES = [
    INTERIM_DIR / "dataset.csv",
    INTERIM_DIR / "output.csv",
]

TARGET = "loan_status"


def find_input() -> Path:
    """Find the input CSV file."""

    for path in INPUT_CANDIDATES:
        if path.is_file():
            return path

    raise FileNotFoundError(
        "Input dataset not found:\n"
        + "\n".join(str(path) for path in INPUT_CANDIDATES)
    )


def main():

    # Load dataset
    input_path = find_input()
    df = pd.read_csv(input_path, na_values="?")

    # Basic information
    n_rows, n_cols = df.shape

    print("\n" + "=" * 60)
    print("              RAW DATA ANALYSIS SUMMARY")
    print("=" * 60)

    print(f"\nDataset File : {input_path.name}")
    print(f"Dataset Size : {n_rows:,} rows x {n_cols} columns")

    # Column information
    print("\n" + "-" * 60)
    print("1. COLUMN INFORMATION")
    print("-" * 60)

    print(df.dtypes.to_string())

    # Missing values
    print("\n" + "-" * 60)
    print("2. MISSING VALUES")
    print("-" * 60)

    missing = df.isnull().sum()
    missing = missing[missing > 0]

    if missing.empty:
        print("No missing values found.")
    else:
        for column, count in missing.items():
            percentage = count / n_rows * 100
            print(
                f"{column:<30} "
                f"{count:>8,} "
                f"({percentage:.2f}%)"
            )

    print(f"\nTotal Missing Values: {df.isnull().sum().sum():,}")

    # Duplicate records
    print("\n" + "-" * 60)
    print("3. DUPLICATE RECORDS")
    print("-" * 60)

    duplicates = df.duplicated().sum()

    print(f"Duplicate Rows: {duplicates:,}")

    # Numerical descriptive statistics
    print("\n" + "-" * 60)
    print("4. NUMERICAL FEATURES SUMMARY")
    print("-" * 60)

    print(df.describe().round(2).to_string())

    # Target distribution
    print("\n" + "-" * 60)
    print("5. TARGET VARIABLE DISTRIBUTION")
    print("-" * 60)

    if TARGET in df.columns:

        counts = df[TARGET].value_counts().sort_index()

        for value, count in counts.items():

            label = (
                "Default"
                if value == 1
                else "Non-default"
                if value == 0
                else str(value)
            )

            percentage = count / n_rows * 100

            print(
                f"{label:<20} "
                f"{count:>8,} "
                f"({percentage:.2f}%)"
            )

    else:
        print(f"Target variable '{TARGET}' not found.")

    # Categorical features
    print("\n" + "-" * 60)
    print("6. CATEGORICAL FEATURES")
    print("-" * 60)

    categorical = df.select_dtypes(
        exclude="number"
    ).columns

    for column in categorical:

        print(
            f"{column:<30} "
            f"Unique Values: {df[column].nunique()}"
        )

    # Final summary
    print("\n" + "=" * 60)
    print("                 ANALYSIS COMPLETED")
    print("=" * 60)

    print(f"Total Rows       : {n_rows:,}")
    print(f"Total Columns    : {n_cols:,}")
    print(f"Duplicate Rows   : {duplicates:,}")
    print(f"Missing Values   : {df.isnull().sum().sum():,}")

    print("=" * 60)


if __name__ == "__main__":
    main()
