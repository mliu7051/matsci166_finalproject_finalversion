from __future__ import annotations

import sys
import json
import warnings
from pathlib import Path

from mp_api.client import MPRester

warnings.filterwarnings("ignore")


def load_api_key(config_path: str = "api_key.txt") -> str:
    """Read the API key from a plain-text config file."""
    path = Path(config_path)
    if not path.exists():
        sys.exit(
            f"[ERROR] Config file '{config_path}' not found.\n"
            "Please create it and paste your Materials Project API key as the only line."
        )
    key = path.read_text().strip()
    if not key:
        sys.exit(f"[ERROR] '{config_path}' is empty. Please add your API key.")
    return key


# Fields to fetch from the elasticity endpoint.
ELASTICITY_FIELDS = [
    "material_id",
    "bulk_modulus",
]

# Feature fields to fetch from the summary endpoint.
SUMMARY_FIELDS = [
    # --- identifiers ---
    "material_id",
    "formula_pretty",
    "elements",
    "chemsys",

    # --- structural ---
    "nsites",
    "nelements",
    "volume",
    "density",
    "density_atomic",
    "symmetry",

    # --- thermodynamic ---
    "formation_energy_per_atom",
    "energy_per_atom",
    "energy_above_hull",
    "equilibrium_reaction_energy_per_atom",
    "is_stable",

    # --- electronic ---
    "band_gap",
    "is_metal",
    "efermi",
    "cbm",
    "vbm",

    # --- magnetic ---
    "is_magnetic",
    "ordering",
    "total_magnetization",

    # --- extra ---
    "e_total",
    "e_ionic",
    "e_electronic",
    "possible_species",
]


def fetch_data(api_key: str) -> list[dict]:
    cache_path = Path("mp_elasticity_raw.json")

    with MPRester(api_key, monty_decode=False, use_document_model=False) as mpr:

        # Step 1: Elasticity endpoint
        print("1) Querying elasticity endpoint")
        elastic_docs = mpr.materials.elasticity.search(
            fields=ELASTICITY_FIELDS,
        )
        print(f"      Retrieved {len(elastic_docs):,} elasticity documents.")

        # Step 2: Summary endpoint
        print("2) Querying summary endpoint")
        summary_docs = mpr.materials.summary.search(
            all_fields=False,
            fields=SUMMARY_FIELDS,
        )
        print(f"      Retrieved {len(summary_docs):,} summary documents.")

    # Step 3: Merge summary features into elasticity docs
    print("3) Merging summary features into elasticity")
    summary_lookup = {d["material_id"]: d for d in summary_docs}

    merged = []
    n_matched = 0
    for doc in elastic_docs:
        mid = doc["material_id"]

        # Extract k_vrh from nested bulk_modulus dict
        bulk_mod = doc.get("bulk_modulus")
        k_vrh = bulk_mod.get("vrh") if isinstance(bulk_mod, dict) else None

        if mid in summary_lookup:
            combined = {**summary_lookup[mid], "k_vrh": k_vrh}
            merged.append(combined)
            n_matched += 1
        else:
            merged.append({"material_id": mid, "k_vrh": k_vrh})

    print(f"      Matched {n_matched:,} / {len(elastic_docs):,} docs with summary features.")

    # Sanity check on target
    n_with_target = sum(1 for d in merged if d.get("k_vrh") is not None)
    print(f"      Entries with k_vrh (target): {n_with_target:,} / {len(merged):,} "
          f"({n_with_target / len(merged) * 100:.1f}%)")

    # Save
    print(f"      Saving to {cache_path} …")
    with open(cache_path, "w") as f:
        json.dump(merged, f)
    print(f"      Saved → {cache_path.resolve()}")

    return merged


def main():
    api_key = load_api_key("api_key.txt")
    docs = fetch_data(api_key)


if __name__ == "__main__":
    main()
