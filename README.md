# Bulk Modulus Prediction — Materials Project

A machine learning pipeline for predicting bulk modulus (`k_vrh`) from Materials Project elasticity data. Sample data and outputs generated at each step are included in this repository for reference.

---

## Setup and Configuration

1. Install all required packages:
   ```bash
   pip install -r requirements.txt
   ```

2. Create a file named `api_key.txt` and paste your personal [Materials Project API key](https://materialsproject.org/api) into it (nothing else).

---

## Reproducing Results

### Step 1 — Fetch Data from Materials Project

```bash
python fetch_raw_data.py
```

Uses the provided API key to fetch all relevant elasticity docs and summary fields from the Materials Project database. Merges summary fields into the elasticity docs, extracts the target `k_vrh` feature, and saves the result.

**Output:** `data/mp_elasticity_raw.json`

---

### Step 2 — Filter Data

```bash
python filter_elasticity.py
```

Filters out entries with missing or unphysical `k_vrh` values.

**Output:** `data/mp_elasticity_filtered.json`

---

### Step 3 — Build Feature Set

```bash
python build_features.py
```

Computes all relevant features, including elemental features and one-hot encoded vectors. Drops columns that are too sparse, contain null data, or are identifiers/non-numerical. Splits into `X` and `y` datasets and drops any remaining rows with NaN values.

**Outputs:**
- `data/X.csv` — feature matrix
- `data/y.csv` — target bulk modulus values

---

### Step 4 — Train and Evaluate Models

```bash
python train_models.py
```

Trains and evaluates four regression models for bulk modulus prediction using 5-fold cross-validation across three metrics: R², MAE, and RMSE.

**Outputs:**
- `outputs/cv_results.csv` — per-fold metrics for all models
- `outputs/feature_importance.csv` — importance values per feature per model

---

### Step 5 — Generate Figures

```bash
python plot_feature_importance.py
```

Uses `feature_importance.csv` to generate feature importance figures for each model, displaying the top 10 most important features.

**Output:** `outputs/[model_name]_feature_importance.png`
