import pandas as pd

df = pd.read_csv('output.csv', na_values='?')  # Convert '?' values to NaN
df.to_csv('output.csv', index=False)