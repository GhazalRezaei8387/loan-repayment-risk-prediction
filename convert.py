import pandas as pd

df = pd.read_csv('output.csv', na_values='?')   # ? ها اینجا NaN می‌شوند
df.to_csv('output.csv', index=False)

# صحت‌سنجی:
print(df.dtypes)                        # person_emp_length → float64 ، loan_int_rate → float64
print(df.isna().sum())                  # 895 و 3116