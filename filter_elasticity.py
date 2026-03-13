import json
import pandas as pd

INPUT_FILE  = "mp_elasticity_raw.json"
OUTPUT_FILE = "mp_elasticity_filtered.json"


with open(INPUT_FILE) as f:
    docs = json.load(f)

print(f"Total entries loaded: {len(docs):,}")


for doc in docs:
    if doc.get("k_vrh") is not None:
        print(f"\nSample entry keys: {list(doc.keys())}")
        print(f"Sample k_vrh value: {doc['k_vrh']} GPa")
        break

# Filter out entries with missing or unphysical k_vrh values
filtered = [
    doc for doc in docs
    if doc.get("k_vrh") is not None
    and 1.0 <= doc["k_vrh"] <= 1000.0
]

n_no_target = sum(1 for d in docs if d.get("k_vrh") is None)
n_unphysical = sum(1 for d in docs if d.get("k_vrh") is not None and not (1.0 <= d["k_vrh"] <= 1000.0))

print(f"\nEntries retained       : {len(filtered):,}")
print(f"Dropped (no k_vrh)     : {n_no_target:,}")
print(f"Dropped (unphysical)   : {n_unphysical:,}")
print(f"Retention rate         : {len(filtered) / len(docs) * 100:.1f}%")

# Flatten and summarize features
def flatten_doc(doc):
    """Flatten the nested 'symmetry' sub-dict into top-level symmetry_* columns."""
    flat = {k: v for k, v in doc.items() if k != "symmetry"}

    if isinstance(doc.get("symmetry"), dict):
        for k, v in doc["symmetry"].items():
            flat[f"symmetry_{k}"] = v

    return flat

df = pd.DataFrame([flatten_doc(doc) for doc in filtered])

print(f"\nDataFrame shape: {df.shape}")
print("\nAll columns (with null %):")
for col in df.columns:
    null_pct = df[col].isna().mean() * 100
    print(f"  {col:<45} null: {null_pct:.1f}%")

# Summarize target feature
print(f"\nTarget (k_vrh) summary:")
print(df["k_vrh"].describe().to_string())


with open(OUTPUT_FILE, "w") as f:
    json.dump(filtered, f)


print(f"\nFiltered data saved to: {OUTPUT_FILE}")
