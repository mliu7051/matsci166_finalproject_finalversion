"""
plot_feature_importance.py
--------------------------
Generates feature importance figure for each model, 
showing the top 10 most important features.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


IMP_FILE = "feature_importance.csv"
TOP_N    = 10

MODEL_COLORS = {
    "Linear_Regression": "#1f77b4",
    "Ridge_alpha10":     "#2ca02c",
    "Lasso_alpha0.1":    "#d62728",
    "Neural_Network":    "#9467bd",
}
NEG_COLOR = "#ff7f0e"   # orange for negative coefficients

IMPORTANCE_LABELS = {
    "scaled_coefficient":  "|coefficient| × feature std",
    "permutation_r2_drop": "permutation importance (R² drop)",
}


print(f"Loading {IMP_FILE} …")
df = pd.read_csv(IMP_FILE)
model_names = df["model"].unique()
print(f"  Found models: {list(model_names)}")


for model_name in model_names:
    df_model = df[df["model"] == model_name].copy()
    imp_type = df_model["importance_type"].iloc[0]

    # Select top N by absolute importance
    top = df_model.nlargest(TOP_N, "importance").reset_index(drop=True)

    # Bar colors: use NEG_COLOR for negative raw coefficients (linear models)
    has_coefs = imp_type == "scaled_coefficient"
    if has_coefs:
        bar_colors = [
            MODEL_COLORS.get(model_name, "#333333") if row["raw_coefficient"] >= 0 else NEG_COLOR
            for _, row in top.iterrows()
        ]
    else:
        bar_colors = [MODEL_COLORS.get(model_name, "#333333")] * len(top)

    # Figure
    fig, ax = plt.subplots(figsize=(9, 6))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    # Plot horizontal bars
    features_ordered = top["feature"].values[::-1]
    values_ordered   = top["importance"].values[::-1]
    colors_ordered   = bar_colors[::-1]

    y_pos = np.arange(len(features_ordered))
    bars  = ax.barh(
        y_pos, values_ordered,
        color=colors_ordered,
        alpha=0.85, height=0.65,
        edgecolor="white", linewidth=0.5,
    )

    # Annotate bars
    x_offset = values_ordered.max() * 0.01
    for bar, val in zip(bars, values_ordered):
        ax.text(
            val + x_offset,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.3f}",
            va="center", ha="left",
            color="#333333", fontsize=8,
        )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(features_ordered, fontsize=9.5, color="#222222")
    ax.set_xlabel(IMPORTANCE_LABELS.get(imp_type, imp_type), fontsize=10, color="#444444")
    ax.set_title(
        f"{model_name.replace('_', ' ')}\nTop {TOP_N} Most Important Features",
        fontsize=13, fontweight="bold", color="#111111", pad=12,
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#cccccc")
    ax.spines["bottom"].set_color("#cccccc")
    ax.tick_params(colors="#444444")
    ax.xaxis.set_tick_params(color="#cccccc")
    ax.grid(axis="x", color="#e5e5e5", linewidth=0.7, linestyle="--")
    ax.set_axisbelow(True)

    # Legend for negative coefficients
    if has_coefs and any(c == NEG_COLOR for c in bar_colors):
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor=MODEL_COLORS.get(model_name, "#333333"), alpha=0.85, label="Positive coefficient"),
            Patch(facecolor=NEG_COLOR, alpha=0.85, label="Negative coefficient"),
        ]
        ax.legend(handles=legend_elements, fontsize=8, loc="lower right",
                  framealpha=0.9, edgecolor="#cccccc")

    plt.tight_layout()

    out_path = f"{model_name}_feature_importance.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"Saved → {out_path}")

print("\nDone.")
