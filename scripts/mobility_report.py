"""Aggregate multi-seed S-path mobility results into a table and comparison figure."""

from __future__ import annotations

import json
import re
import statistics as st
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Nature-style palette (nature-figure skill) with user-requested Times serif.
PAL = {
    "blue_main": "#0F4D92",
    "neutral_mid": "#767676",
}

matplotlib.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 12,
    "axes.labelsize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "axes.linewidth": 0.8,
    "legend.frameon": False,
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
})


def panel_label(ax, text, x=0.01, y=0.96):
    ax.text(x, y, text, transform=ax.transAxes, fontsize=12, fontweight="bold",
            va="top", ha="left")


ROOT = Path(r"D:\IsaacLabRL\workspace\robocat")
OUT_MD = ROOT / "reports" / "mobility_report.md"
OUT_PNG = ROOT / "reports" / "mobility_comparison.png"

COND_ORDER = [("4", "2.5", "4 m/s"), ("5", "2.5", "5 m/s"), ("4", "3.5", "4 m/s hard")]


def parse_name(name: str) -> tuple[str, str, str]:
    m = re.match(r"s_path_soft_(turnflex|turnlocked)_(\d+(?:\.\d+)?)mps_a(\d+(?:\.\d+)?)", name)
    assert m, name
    return m.group(1), f"{float(m.group(2)):g}", m.group(3)


def main() -> None:
    data: dict[tuple[str, str, str], dict[str, list[float]]] = {}
    for f in sorted((ROOT / "reports").glob("s_path_soft_*.json")):
        arm, spd, amp = parse_name(f.name)
        d = json.loads(f.read_text(encoding="utf-8"))
        key = (arm, spd, amp)
        data.setdefault(key, {"yaw": [], "torq": []})
        data[key]["yaw"].append(d["yaw_track_err_mean_rad_s"])
        data[key]["torq"].append(d["leg_torque_sum_Nm"])

    lines = ["# S-path mobility (flex vs soft-locked, 2x body), multi-seed", ""]
    lines.append("| condition | arm | yaw track err (rad/s) | leg torque sum (N·m) | n |")
    lines.append("|---|---|---|---|---|")
    for spd, amp, label in COND_ORDER:
        for arm in ("turnflex", "turnlocked"):
            key = (arm, spd, amp)
            y = data[key]["yaw"]
            t = data[key]["torq"]
            lines.append(
                f"| {label} | {arm} | {st.mean(y):.3f} ± {st.stdev(y):.3f} | "
                f"{st.mean(t):.2f} ± {st.stdev(t):.2f} | {len(y)} |"
            )
        lines.append("")
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")

    fig, axes = plt.subplots(2, 3, figsize=(7.6, 5.6))
    rng = np.random.default_rng(42)
    for col, (spd, amp, label) in enumerate(COND_ORDER):
        for row, (metric, ylabel, ylim) in enumerate((
            ("yaw", "yaw track err (rad/s)", (0.9, 2.2)),
            ("torq", "total leg torque (N·m)", (55, 75)),
        )):
            ax = axes[row, col]
            for i, arm in enumerate(("turnflex", "turnlocked")):
                y = data[(arm, spd, amp)][metric]
                color = PAL["blue_main"] if arm == "turnflex" else PAL["neutral_mid"]
                xj = np.full(len(y), i) + rng.uniform(-0.10, 0.10, len(y))
                ax.plot(xj, y, "o", ms=4, color=color, mec="white", mew=0.4, alpha=0.9)
                m = st.mean(y)
                sd = st.stdev(y)
                ax.errorbar(i, m, yerr=sd, fmt="none", ecolor=color, elinewidth=1.0, capsize=3, zorder=5)
                ax.plot([i - 0.15, i + 0.15], [m, m], color=color, lw=2, zorder=6)
            ax.set_xticks([0, 1])
            ax.set_xticklabels(["flex", "soft-locked"])
            ax.set_ylabel(ylabel)
            if row == 0:
                ax.set_title(label)
            ax.set_ylim(*ylim)
            ax.set_box_aspect(1.0)
            panel_label(ax, chr(97 + row * 3 + col))
    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=300)
    plt.close(fig)
    print(f"wrote {OUT_MD}")
    print(f"wrote {OUT_PNG}")


if __name__ == "__main__":
    main()
