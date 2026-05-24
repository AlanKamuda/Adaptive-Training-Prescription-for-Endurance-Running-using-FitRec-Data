# save as diagnostic.py and run it

import pandas as pd
import numpy as np
import ast
import os
#filepath = "data/raw/fitrec_"proper.json"
data = np.load(os.path.join("data/raw", "processed_endomondoHR_proper.npy"),allow_pickle=True)[0]
df = pd.DataFrame.from_records(data)
del data
# # Load
# try:
#     df = pd.read_json(filepath, lines=True)
# except:
#     df = pd.read_json(filepath)

print(f"Shape: {df.shape}")
print(f"Columns: {list(df.columns)}")
print()

# Check one running workout
df_run = df[df['sport'].str.lower().str.contains('run', na=False)]
print(f"Running workouts: {len(df_run)}")
row = df_run.iloc[0]

for col in df.columns:
    val = row[col]
    if isinstance(val, str) and val.startswith('['):
        parsed = ast.literal_eval(val)
        print(f"\n{col}:")
        print(f"  type: string->list, len={len(parsed)}")
        print(f"  first 5: {parsed[:5]}")
        arr = np.array(parsed, dtype=float)
        print(f"  min={arr.min():.3f}, max={arr.max():.3f}, mean={arr.mean():.3f}")
    elif isinstance(val, list):
        print(f"\n{col}:")
        print(f"  type: list, len={len(val)}")
        print(f"  first 5: {val[:5]}")
        arr = np.array(val, dtype=float)
        print(f"  min={arr.min():.3f}, max={arr.max():.3f}, mean={arr.mean():.3f}")
    elif isinstance(val, np.ndarray):
        print(f"\n{col}:")
        print(f"  type: ndarray, len={len(val)}")
        print(f"  first 5: {val[:5]}")
        print(f"  min={val.min():.3f}, max={val.max():.3f}, mean={val.mean():.3f}")
    else:
        print(f"\n{col}: {type(val).__name__} = {val}")