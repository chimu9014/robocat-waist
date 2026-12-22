"""Aggregate gait phase / frequency data from the multi-seed eval into a mechanism figure."""

from __future__ import annotations

import math
import re
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Nature-style palette (nature-figure skill) with user-requested Times serif.
PAL = {
    "blue_main": "#0F4D92",
    "blue_secondary": "#3775BA",
    "teal": "#42949E",
    "violet": "#9A4D8E",
}
DOF_COLORS = [PAL["blue_main"], PAL["blue_secondary"], PAL["teal"], PAL["violet"]]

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
TSV = ROOT / "reports" / "multiseed_ablation_results.tsv"
OUT_MD = ROOT / "reports" / "phase_report.md"
OUT_PNG = ROOT / "reports" / "phase_mechanism.png"

ORDER = ["mainline", "lockpitch", "lockroll", "lockyaw", "onlypitch", "onlyroll", "onlyyaw", "locked"]
LABEL = {
    "mainline": "all free",
    "lockpitch": "lock pitch",
    "lockroll": "lock roll",
    "lockyaw": "lock yaw",
    "onlypitch": "only pitch",
    "onlyroll": "only roll",
    "onlyyaw": "only yaw",
    "locked": "locked",
}
JOINTS = ["waist_pitch_joint", "waist_yaw_joint", "front_roll_joint", "rear_roll_joint"]
JLABEL = {"waist_pitch_joint": "pitch", "waist_yaw_joint": "yaw", "front_roll_joint": "front_roll", "rear_roll_joint": "rear_roll"}
LOCKED_JOINTS = {
    "mainline": [],
    "lockpitch": ["waist_pitch_joint"],
    "onlypitch": ["waist_yaw_joint", "front_roll_joint", "rear_roll_joint"],
    "onlyroll": ["waist_pitch_joint", "waist_yaw_joint"],
    "locked": ["waist_pitch_joint", "waist_yaw_joint", "front_roll_joint", "rear_roll_joint"],
}


def circ_mean(deg: list[float]) -> float:
    rs = [math.radians(d) for d in deg]
    s = sum(math.sin(x) for x in rs)
    c = sum(math.cos(x) for x in rs)
    return math.degrees(math.atan2(s, c))


def main() -> None:
    freq: dict[str, list[float]] = defaultdict(list)
    amp: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    ph: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for line in TSV.read_text(encoding="utf-8").splitlines():
        parts = line.split("\t")
        if len(parts) < 4:
            continue
        phase, key, seed, msg = parts
        if phase != "eval":
            continue
        m = re.search(r"dominant_freq=([0-9.]+)", msg)
        if m:
            freq[key].append(float(m.group(1)))
        mj = re.match(r"\[PHASE\] (\w+): amp=([0-9.]+) rad", msg)
        if mj:
            joint = mj.group(1)
            amp[key][joint].append(float(mj.group(2)) * 57.2958)
            mp = re.search(r"phase_vs_RL=([+-]?[0-9.]+)", msg)
            if mp:
                ph[key][joint].append(float(mp.group(1)))

    lines = ["# gait frequency / phase mechanism (eval seeds)", ""]
    lines.append("| config | freq (Hz) | pitch amp/phase | yaw amp/phase | front_roll amp/phase | rear_roll amp/phase |")
    lines.append("|---|---|---|---|---|---|")
    for key in ORDER:
        f = f"{sum(freq[key])/len(freq[key]):.2f}" if freq[key] else "—"
        cells = []
        for j in JOINTS:
            if amp[key][j]:
                a = sum(amp[key][j]) / len(amp[key][j])
                p = circ_mean(ph[key][j])
                cells.append(f"{a:.1f}° / {p:+.0f}°")
            else:
                cells.append("—")
        lines.append(f"| {LABEL[key]} | {f} | {cells[0]} | {cells[1]} | {cells[2]} | {cells[3]} |")
    lines.append("")
    lines.append("Phase is relative to the RL (hind) thigh swing. Roll is anti-phase across front/rear")
    lines.append("in the mainline gallop; pitch is small and roughly in-phase with the hind leg.")
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Figure: amplitude + phase of each waist DOF for the key configs.
    keys = ["mainline", "lockpitch", "onlypitch", "onlyroll", "locked"]
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.6))
    for ax, metric, letter in zip(axes, ("amp", "ph"), ("a", "b")):
        data = amp if metric == "amp" else ph
        width = 0.18
        for i, key in enumerate(keys):
            for j, joint in enumerate(JOINTS):
                if metric == "ph" and joint in LOCKED_JOINTS.get(key, []):
                    continue
                vals = data[key].get(joint, [])
                if not vals:
                    continue
                if metric == "amp":
                    m = sum(vals) / len(vals)
                    ax.bar(i + (j - 1.5) * width, m, width=width, color=DOF_COLORS[j], alpha=0.85)
                else:
                    m = circ_mean(vals)
                    ax.bar(i + (j - 1.5) * width, m, width=width, color=DOF_COLORS[j], alpha=0.85)
        ax.set_xticks(range(len(keys)))
        ax.set_xticklabels([LABEL[k] for k in keys], rotation=20, ha="right")
        ax.set_ylabel("amplitude (deg)" if metric == "amp" else "phase vs hind leg (deg)")
        panel_label(ax, letter)
    handles = [plt.Rectangle((0, 0), 1, 1, color=DOF_COLORS[j]) for j in range(4)]
    fig.legend(handles, [JLABEL[j] for j in JOINTS], ncol=4, loc="upper center",
               bbox_to_anchor=(0.5, 1.02), frameon=False, fontsize=10,
               columnspacing=1.5, handlelength=1.0, handleheight=0.7)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    fig.savefig(OUT_PNG, dpi=300)
    plt.close(fig)
    print(f"wrote {OUT_MD}")
    print(f"wrote {OUT_PNG}")


if __name__ == "__main__":
    main()
