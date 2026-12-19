import pandas as pd
from pathlib import Path

project_root = Path(__file__).resolve().parents[2]

raw_file_name = "dataset_arff"
raw_path = project_root / "data" / "raw" / raw_file_name

interim_dir = project_root / "data" / "interim"
output_path = interim_dir / "dataset.csv"

attributes = []
skip_rows = None

with raw_path.open(encoding="utf-8") as file:
    for line_number, line in enumerate(file, start=1):
        stripped = line.strip()
        upper = stripped.upper()

        if upper.startswith("@ATTRIBUTE"):
            attributes.append(stripped.split()[1].strip("'\""))

        if upper == "@DATA":
            skip_rows = line_number
            break

if skip_rows is None:
    raise ValueError("Error, file not found!")

interim_dir.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(
    raw_path,
    skiprows=skip_rows,
    header=None,
    names=attributes,
    na_values="?",
)

df.to_csv(output_path, index=False)

print("Columns:", len(df.columns))
print("Shape:", df.shape)
print("Saved to:", output_path)
