"""Architecture diagram for the churn predictor (generated with matplotlib)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


def draw_architecture_diagram(out_path: str | Path) -> Path:
    """Draw and save the pipeline architecture diagram as an SVG."""
    boxes = [
        ("Synthetic Data\nGenerator", "1,000 synthetic\ncustomers (seed 42)"),
        ("ETL / Cleaning", "clip ranges · fill\nmissing · drop ID"),
        ("Feature Pipeline", "StandardScaler +\nOne-Hot Encoding"),
        ("Models", "Logistic Regression\nRandom Forest (200 trees)"),
        ("Evaluation", "accuracy · precision\nrecall · F1 · ROC-AUC"),
    ]
    n = len(boxes)
    fig, ax = plt.subplots(figsize=(13, 3.2))
    ax.set_xlim(0, n)
    ax.set_ylim(0, 1.4)
    ax.axis("off")

    for i, (title, subtitle) in enumerate(boxes):
        x = i + 0.08
        box = FancyBboxPatch(
            (x, 0.35), 0.84, 0.75,
            boxstyle="round,pad=0.02,rounding_size=0.08",
            facecolor="#dbeafe", edgecolor="#2563eb", linewidth=1.5,
        )
        ax.add_patch(box)
        ax.text(x + 0.42, 0.88, title, ha="center", va="center",
                fontsize=10, fontweight="bold", color="#1e3a8a")
        ax.text(x + 0.42, 0.55, subtitle, ha="center", va="center",
                fontsize=8, color="#334155")
        if i < n - 1:
            arrow = FancyArrowPatch(
                (x + 0.84, 0.72), (x + 1.0, 0.72),
                arrowstyle="-|>", mutation_scale=18, color="#2563eb", linewidth=1.5,
            )
            ax.add_patch(arrow)

    ax.text(n / 2, 1.3, "Customer Churn Predictor — Pipeline Architecture",
            ha="center", va="center", fontsize=13, fontweight="bold")
    ax.text(n / 2, 0.12,
            "Synthetic data only  •  train/test split 80/20 (stratified)  •  best model saved to models/churn_model.joblib",
            ha="center", va="center", fontsize=8, color="#64748b")

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


if __name__ == "__main__":
    path = draw_architecture_diagram("docs/architecture.svg")
    print(f"Saved architecture diagram to {path}")
