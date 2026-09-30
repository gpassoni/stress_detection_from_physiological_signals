"""Render .github/cover.png from the final results table (results/thesis_results.csv):
weighted F1 per model, 4 classes, selected feature set."""

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib import font_manager

from stress_detection.paths import RESULTS_DIR, ROOT

HIGHLIGHT = "BiGRU"
BASELINE = "Random Forest"
DISPLAY_NAMES = {"Subjective Neural Network": "Subjective NN", "Neural Network": "Neural Network"}

SURFACE = "#fcfcfb"
TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
GRID = "#e4e3df"
ACCENT = "#2a78d6"
MUTED_BAR = "#c9c8c2"


def best_runs():
    results = pd.read_csv(RESULTS_DIR / "thesis_results.csv")
    selected = results[results["feature_set"] == "selected"].rename(columns={"model": "model_name"})
    return selected.sort_values("f1_mean")


def main():
    best = best_runs()
    names = [DISPLAY_NAMES.get(m, m) for m in best["model_name"]]
    f1 = best["f1_mean"].to_numpy()
    colors = [ACCENT if m == HIGHLIGHT else MUTED_BAR for m in best["model_name"]]

    available = {f.name for f in font_manager.fontManager.ttflist}
    family = next((f for f in ("Inter", "Segoe UI", "Helvetica", "Arial") if f in available), None)
    if family:
        plt.rcParams["font.family"] = family

    fig, ax = plt.subplots(figsize=(12.8, 6.4), dpi=100)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    fig.subplots_adjust(left=0.19, right=0.93, top=0.74, bottom=0.10)

    ax.barh(names, f1, height=0.55, color=colors, zorder=2)
    for y, (value, model) in enumerate(zip(f1, best["model_name"], strict=True)):
        label = f"{value:.1f}"
        if model == BASELINE:
            label += "   baseline"
        ax.text(
            value + 0.8,
            y,
            label,
            va="center",
            fontsize=14,
            color=TEXT_PRIMARY if model == HIGHLIGHT else TEXT_SECONDARY,
            fontweight="bold" if model == HIGHLIGHT else "normal",
        )

    ax.set_xlim(0, 100)
    ax.set_xticks(range(0, 101, 20))
    ax.xaxis.grid(True, color=GRID, linewidth=1, zorder=0)
    ax.tick_params(axis="x", colors=TEXT_SECONDARY, labelsize=12, length=0)
    ax.tick_params(axis="y", colors=TEXT_PRIMARY, labelsize=14, length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xlabel("Weighted F1 (%) on held-out subjects", color=TEXT_SECONDARY, fontsize=12)

    fig.text(
        0.035,
        0.90,
        "Stress detection from wearable physiological signals",
        fontsize=26,
        fontweight="bold",
        color=TEXT_PRIMARY,
    )
    fig.text(
        0.035,
        0.835,
        "WESAD, 4 affective states (baseline, stress, amusement, meditation), "
        "evaluated on unseen subjects.",
        fontsize=14,
        color=TEXT_SECONDARY,
    )

    out = ROOT / ".github" / "cover.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, facecolor=SURFACE)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
