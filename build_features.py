"""
This script takes the filtered elasticity documents (with k_vrh target)
and builds a feature matrix for ML.

OUTPUT:
  X.csv  — feature matrix  (n_samples × n_features)
  y.csv  — target vector   (n_samples,) of k_vrh values
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path

INPUT_FILE  = "mp_elasticity_filtered.json"
X_OUT       = "X.csv"
Y_OUT       = "y.csv"

# Periodic table lookup (atomic number, mass, electronegativity)
# Source: https://en.wikipedia.org/wiki/List_of_chemical_elements
ELEMENT_DATA = {
    "H":  (1,   1.008,  2.20), "He": (2,   4.003,  None),
    "Li": (3,   6.941,  0.98), "Be": (4,   9.012,  1.57),
    "B":  (5,  10.811,  2.04), "C":  (6,  12.011,  2.55),
    "N":  (7,  14.007,  3.04), "O":  (8,  15.999,  3.44),
    "F":  (9,  18.998,  3.98), "Ne": (10, 20.180,  None),
    "Na": (11, 22.990,  0.93), "Mg": (12, 24.305,  1.31),
    "Al": (13, 26.982,  1.61), "Si": (14, 28.086,  1.90),
    "P":  (15, 30.974,  2.19), "S":  (16, 32.065,  2.58),
    "Cl": (17, 35.453,  3.16), "Ar": (18, 39.948,  None),
    "K":  (19, 39.098,  0.82), "Ca": (20, 40.078,  1.00),
    "Sc": (21, 44.956,  1.36), "Ti": (22, 47.867,  1.54),
    "V":  (23, 50.942,  1.63), "Cr": (24, 51.996,  1.66),
    "Mn": (25, 54.938,  1.55), "Fe": (26, 55.845,  1.83),
    "Co": (27, 58.933,  1.88), "Ni": (28, 58.693,  1.91),
    "Cu": (29, 63.546,  1.90), "Zn": (30, 65.38,   1.65),
    "Ga": (31, 69.723,  1.81), "Ge": (32, 72.630,  2.01),
    "As": (33, 74.922,  2.18), "Se": (34, 78.971,  2.55),
    "Br": (35, 79.904,  2.96), "Kr": (36, 83.798,  None),
    "Rb": (37, 85.468,  0.82), "Sr": (38, 87.62,   0.95),
    "Y":  (39, 88.906,  1.22), "Zr": (40, 91.224,  1.33),
    "Nb": (41, 92.906,  1.60), "Mo": (42, 95.96,   2.16),
    "Tc": (43, 98.0,    1.90), "Ru": (44, 101.07,  2.20),
    "Rh": (45, 102.906, 2.28), "Pd": (46, 106.42,  2.20),
    "Ag": (47, 107.868, 1.93), "Cd": (48, 112.411, 1.69),
    "In": (49, 114.818, 1.78), "Sn": (50, 118.710, 1.96),
    "Sb": (51, 121.760, 2.05), "Te": (52, 127.60,  2.10),
    "I":  (53, 126.904, 2.66), "Xe": (54, 131.293, None),
    "Cs": (55, 132.905, 0.79), "Ba": (56, 137.327, 0.89),
    "La": (57, 138.905, 1.10), "Ce": (58, 140.116, 1.12),
    "Pr": (59, 140.908, 1.13), "Nd": (60, 144.242, 1.14),
    "Pm": (61, 145.0,   1.13), "Sm": (62, 150.36,  1.17),
    "Eu": (63, 151.964, 1.20), "Gd": (64, 157.25,  1.20),
    "Tb": (65, 158.925, 1.10), "Dy": (66, 162.500, 1.22),
    "Ho": (67, 164.930, 1.23), "Er": (68, 167.259, 1.24),
    "Tm": (69, 168.934, 1.25), "Yb": (70, 173.054, 1.10),
    "Lu": (71, 174.967, 1.27), "Hf": (72, 178.49,  1.30),
    "Ta": (73, 180.948, 1.50), "W":  (74, 183.84,  2.36),
    "Re": (75, 186.207, 1.90), "Os": (76, 190.23,  2.20),
    "Ir": (77, 192.217, 2.20), "Pt": (78, 195.084, 2.28),
    "Au": (79, 196.967, 2.54), "Hg": (80, 200.592, 2.00),
    "Tl": (81, 204.383, 1.62), "Pb": (82, 207.2,   2.33),
    "Bi": (83, 208.980, 2.02), "Po": (84, 209.0,   2.00),
    "At": (85, 210.0,   2.20), "Rn": (86, 222.0,   None),
    "Fr": (87, 223.0,   0.70), "Ra": (88, 226.0,   0.90),
    "Ac": (89, 227.0,   1.10), "Th": (90, 232.038, 1.30),
    "Pa": (91, 231.036, 1.50), "U":  (92, 238.029, 1.38),
    "Np": (93, 237.0,   1.36), "Pu": (94, 244.0,   1.28),
    "Am": (95, 243.0,   1.30), "Cm": (96, 247.0,   1.30),
    "Bk": (97, 247.0,   1.30), "Cf": (98, 251.0,   1.30),
    "Es": (99, 252.0,   1.30), "Fm": (100,257.0,   1.30),
}


def element_stats(elements) -> dict:
    """Compute mean/max/range of atomic number, mass, electronegativity."""
    znums, masses, eneg = [], [], []
    for el in elements:
        if el in ELEMENT_DATA:
            z, m, e = ELEMENT_DATA[el]
            znums.append(z)
            masses.append(m)
            if e is not None:
                eneg.append(e)
    stats = {
        "mean_atomic_number":     np.mean(znums)       if znums  else np.nan,
        "max_atomic_number":      np.max(znums)        if znums  else np.nan,
        "mean_atomic_mass":       np.mean(masses)      if masses else np.nan,
        "mean_electronegativity": np.mean(eneg)        if eneg   else np.nan,
        "max_electronegativity":  np.max(eneg)         if eneg   else np.nan,
        "electronegativity_range":np.ptp(eneg)         if len(eneg) > 1 else 0.0,
    }
    return stats


with open(INPUT_FILE) as f:
    docs = json.load(f)

df_raw = pd.DataFrame(docs)

# Flatten symmetry sub-dict
symmetry_df = df_raw["symmetry"].apply(
    lambda s: pd.Series(s) if isinstance(s, dict) else pd.Series()
).add_prefix("symmetry_")
df_raw = pd.concat([df_raw.drop(columns=["symmetry"]), symmetry_df], axis=1)

print(f"    Loaded {len(df_raw):,} entries, {df_raw.shape[1]} raw columns.")

# Drop unmatched rows with no summary features
df_raw = df_raw.dropna(subset=["nsites"])
print(f"    {len(df_raw):,} entries after dropping unmatched rows.")

# Drop columns
COLS_TO_DROP = [
    # too sparse
    "equilibrium_reaction_energy_per_atom",
    "cbm", "vbm",
    "e_total", "e_ionic", "e_electronic",
    # 100% null or pure metadata
    "symmetry_hall",
    "symmetry_symprec", "symmetry_angle_tolerance", "symmetry_version",
    # identifiers / non-numeric strings
    "material_id", "formula_pretty", "chemsys",
    "possible_species",
    "is_magnetic",
    "density_atomic",
]
df_raw = df_raw.drop(columns=[c for c in COLS_TO_DROP if c in df_raw.columns])

# 1) Elemental features
elem_stats = df_raw["elements"].apply(
    lambda e: pd.Series(element_stats(e)) if isinstance(e, list) else pd.Series()
)
df_raw = pd.concat([df_raw.drop(columns=["elements"]), elem_stats], axis=1)

# volume per site
df_raw["volume_per_site"] = df_raw["volume"] / df_raw["nsites"]

# 2) Encode categorical features
# Bool → int
for col in ["is_stable", "is_metal", "is_magnetic"]:
    if col in df_raw.columns:
        df_raw[col] = df_raw[col].astype("boolean").astype("Int64").astype(float)

# One-hot encode crystal system and magnetic ordering
df_raw = pd.get_dummies(
    df_raw,
    columns=["symmetry_crystal_system", "ordering"],
    prefix=["crystal", "ordering"],
    drop_first=True,
    dtype=float,
)

# Drop remaining non-numeric columns
non_numeric = df_raw.select_dtypes(exclude=[np.number, "bool"]).columns.tolist()
if non_numeric:
    print(f"    Dropping remaining non-numeric columns: {non_numeric}")
    df_raw = df_raw.drop(columns=non_numeric)

# Split into X and y datasets
y = df_raw["k_vrh"].copy()
X = df_raw.drop(columns=["k_vrh"])

# Drop any remaining rows with NaN
valid = X.notna().all(axis=1) & y.notna()
X = X[valid].reset_index(drop=True)
y = y[valid].reset_index(drop=True)

print(f"\n{'─'*55}")
print(f"Final dataset:  {X.shape[0]:,} samples  ×  {X.shape[1]} features")
print(f"Target (k_vrh): mean={y.mean():.1f}  std={y.std():.1f}  "
      f"min={y.min():.1f}  max={y.max():.1f} GPa")
print(f"{'─'*55}")
print("\nFeature columns:")
for i, col in enumerate(X.columns, 1):
    print(f"  {i:>3}. {col}")


X.to_csv(X_OUT, index=False)
y.to_csv(Y_OUT, index=False, header=["k_vrh"])
print(f"\nSaved feature matrix → {X_OUT}")
print(f"Saved target vector  → {Y_OUT}")
