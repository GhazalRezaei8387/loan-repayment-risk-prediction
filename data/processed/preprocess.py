# preprocess.py — Preprocessing Phase: Loan Repayment Risk Assessment System

import pandas as pd

df = pd.read_csv('output.csv')

# ---- Step 1: Remove Duplicate Rows ----
df = df.drop_duplicates().reset_index(drop=True)

# ---- Step 2: Remove Impossible Records (Preserve Missing Values for the Next Step) ----
before = len(df)

age_ok = df.person_age.isna() | df.person_age.between(18, 100)
emp_ok = df.person_emp_length.isna() | df.person_emp_length.between(0, 50)

df = df[age_ok & emp_ok].reset_index(drop=True)

# ---- Step 3: Handle Missing Values ----

# A) Employment Length: Overall Median + Missingness Indicator
df['emp_length_was_missing'] = df.person_emp_length.isna().astype(int)
emp_median = df.person_emp_length.median()
df['person_emp_length'] = df.person_emp_length.fillna(emp_median)

# B) Interest Rate: Median Imputation by Loan Grade
grade_median = df.groupby('loan_grade')['loan_int_rate'].transform('median')
df['loan_int_rate'] = df.loan_int_rate.fillna(grade_median)

# ---- Step 4: Encode Categorical Variables ----

df['loan_grade'] = df.loan_grade.map({
    'A': 1, 'B': 2, 'C': 3, 'D': 4,
    'E': 5, 'F': 6, 'G': 7
})

df['cb_person_default_on_file'] = df.cb_person_default_on_file.map({
    'N': 0, 'Y': 1
})

print('Mapping validation:', 
      df.loan_grade.isna().sum(),
      df.cb_person_default_on_file.isna().sum())

df = pd.get_dummies(
    df,
    columns=['person_home_ownership', 'loan_intent'],
    prefix=['home', 'intent'],
    drop_first=True,
    dtype=int
)

# ---- Step 5: Save the Final Dataset + Health Checklist ----

print('Shape:', df.shape)
print('Total missing values:', df.isna().sum().sum())
print('Duplicate rows:', df.duplicated().sum())
print('Non-numeric columns:', sum(not pd.api.types.is_numeric_dtype(t) for t in df.dtypes))
print('Default rate: %.2f%%' % (100 * df.loan_status.mean()))

df.to_csv('credit_risk_preprocessed.csv', index=False)
print('Saved: credit_risk_preprocessed.csv')