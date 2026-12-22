"""Aggregate the roll-split (front_roll vs rear_roll) ablation into a table and figure."""

from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Nature-style palette (nature-figure skill) with user-requested Times serif.
PAL = {
    "blue_main": "#0F4D92",
    "red_strong": "#B64342",
    "teal": "#42949E",
    "neutral_mid": "#767676",
}

matplotlib.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "axes.linewidth": 0.8,
    "legend.frameon": False,
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
})


ROOT = Path(r"D:\IsaacLabRL\workspace\robocat")
FILES = [
    ROOT / "reports" / "roll_split_ablation_results.tsv",
    ROOT / "reports" / "roll_split_multiseed_results.tsv",
]
OUT_MD = ROOT / "reports" / "roll_split_report.md"
OUT_PNG = ROOT / "reports" / "roll_split_speed.png"

ORDER = ["lockfrontroll", "lockrearroll", "onlyfrontroll", "onlyrearroll"]
LABEL = {
    "lockfrontroll": "lock front (rear+p+y free)",
    "lockrearroll": "lock rear (front+p+y free)",
    "onlyfrontroll": "only front free",
    "onlyrearroll": "only rear free",
}
SHORT_LABEL = {
    "lockfrontroll": "lock front",
    "lockrearroll": "lock rear",
    "onlyfrontroll": "only front",
    "onlyrearroll": "only rear",
}


def main() -> None:
    speeds: dict[str, dict[str, float]] = defaultdict(dict)
    for f in FILES:
        if not f.exists():
            continue
        for line in f.read_text(encoding="utf-8").splitlines():
            parts = line.split("\t")
            if len(parts) < 3:
                continue
            m = re.search(r"achieved_vx=([0-9.]+)", parts[2])
            if m:
                speeds[parts[0]][parts[1]] = float(m.group(1))

    lines = ["# roll split ablation (front_roll vs rear_roll)", ""]
    lines.append("| config | seed 42 | seed 101 | seed 202 | seed 303 | mean ± std |")
    lines.append("|---|---|---|---|---|---|")
    fig, ax = plt.subplots(figsize=(2.9, 2.2))
    for i, key in enumerate(ORDER):
        vals = [speeds[key].get(s, float("nan")) for s in ("42", "101", "202", "303")]
        valid = [v for v in vals if v == v]
        mean = sum(valid) / len(valid)
        var = sum((v - mean) ** 2 for v in valid) / (len(valid) - 1) if len(valid) > 1 else 0.0
        cells = [f"{speeds[key].get(s, float('nan')):.2f}" if s in speeds[key] else "—" for s in ("42", "101", "202", "303")]
        lines.append(f"| {LABEL[key]} | {cells[0]} | {cells[1]} | {cells[2]} | {cells[3]} | {mean:.2f} ± {var**0.5:.2f} |")
        ax.plot([i + 1] * len(valid), valid, "o", ms=4, mec="white", mew=0.4,
                alpha=0.7, color=PAL["blue_main"],
                label=LABEL[key] if False else None)
        ax.errorbar(i + 1, mean, yerr=var**0.5, fmt="s", ms=5, color=PAL["red_strong"], capsize=3)
    lines.append("")
    lines.append("Conclusion: locking either roll joint keeps speed (~7.9); a single roll joint")
    lines.append("(front or rear) is fragile (~1/4 seeds succeed). No robust front/rear asymmetry.")
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")

    ax.set_xticks([1, 2, 3, 4])
    ax.set_xticklabels([SHORT_LABEL[k] for k in ORDER], rotation=20, ha="right")
    ax.set_ylabel("achieved forward speed (m/s)")
    ax.set_ylim(0, 9.2)
    ax.axhline(7.88, color=PAL["teal"], ls="--", lw=1, label="mainline eval 7.88")
    ax.axhline(3.4, color=PAL["neutral_mid"], ls="--", lw=1, label="fully locked 3.4")
    ax.legend(loc="lower right", fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=300)
    plt.close(fig)
    print(f"wrote {OUT_MD}")
    print(f"wrote {OUT_PNG}")


if __name__ == "__main__":
    main()
