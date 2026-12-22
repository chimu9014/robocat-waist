"""Aggregate the multi-seed waist ablation TSV into tables and figures.

Reads ``reports/multiseed_ablation_results.tsv`` and writes:
  * ``reports/multiseed_ablation_report.md``  (mean +/- std tables)
  * ``reports/multiseed_ablation_speed.png``  (box plot, achieved_vx by config)
  * ``reports/multiseed_ablation_freq.png``   (box plot, dominant gait frequency)
  * ``reports/multiseed_ablation_redundancy.png`` (speed vs free-DOF count)
"""

from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

# Nature-style palette (nature-figure skill) with user-requested Times serif.
PAL = {
    "blue_main": "#0F4D92",
    "blue_secondary": "#3775BA",
    "red_strong": "#B64342",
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
TSV = ROOT / "reports" / "multiseed_ablation_results.tsv"
OUT_MD = ROOT / "reports" / "multiseed_ablation_report.md"

CONFIG_LABEL = {
    "mainline": ("mainline (4 free)", 4),
    "lockpitch": ("lock pitch (3 free)", 3),
    "lockroll": ("lock both rolls (2 free)", 2),
    "lockyaw": ("lock yaw (3 free)", 3),
    "onlypitch": ("only pitch (1 free)", 1),
    "onlyroll": ("only both rolls (2 free)", 2),
    "onlyyaw": ("only yaw (1 free)", 1),
    "locked": ("fully locked", 0),
}
CONFIG_ORDER = [
    "mainline",
    "lockpitch",
    "lockroll",
    "lockyaw",
    "onlypitch",
    "onlyroll",
    "onlyyaw",
    "locked",
]

# Short x-axis labels for print-scale figures (free-DOF count lives in Fig. 6).
SHORT_LABEL = {
    "mainline": "mainline",
    "lockpitch": "lock pitch",
    "lockroll": "lock roll",
    "lockyaw": "lock yaw",
    "onlypitch": "only pitch",
    "onlyroll": "only roll",
    "onlyyaw": "only yaw",
    "locked": "locked",
}

# Channel-level free count for the redundancy figure (roll counts as one channel).
CHANNEL_FREE = {
    "mainline": 3,   # pitch, yaw, roll
    "lockpitch": 2,  # yaw, roll
    "lockroll": 2,   # pitch, yaw
    "lockyaw": 2,    # pitch, roll
    "onlypitch": 1,  # pitch
    "onlyroll": 1,   # roll
    "onlyyaw": 1,    # yaw
    "locked": 0,
}

# Foot-contact cadence (touchdown events) from the unified spatiotemporal probe
# (review5 F1). Per-seed values where available; single means otherwise.
FOOT_CONTACT_FREQ = {
    "mainline": [3.09],
    "lockpitch": [2.96],
    "lockroll": [2.97],
    "lockyaw": [3.02],
    "onlypitch": [3.11, 3.01, 3.08],
    "onlyroll": [3.20, 3.21, 2.96, 3.25, 3.20],
    "onlyyaw": [2.91, 3.21, 3.07, 3.06],
    "locked": [3.31],
}

CONFIG_COLOR = {
    "mainline": "#0F4D92",
    "lockpitch": "#3775BA",
    "lockroll": "#6CA6D9",
    "lockyaw": "#9CC3E5",
    "onlypitch": "#B64342",
    "onlyroll": "#D97746",
    "onlyyaw": "#E6A23C",
    "locked": "#767676",
}


def parse_tsv() -> list[dict]:
    rows: list[dict] = []
    for line in TSV.read_text(encoding="utf-8").splitlines():
        parts = line.split("\t")
        if len(parts) < 4:
            continue
        phase, key, seed, msg = parts[0], parts[1], parts[2], parts[3]
        m_vx = re.search(r"achieved_vx=([0-9.]+)", msg)
        m_f = re.search(r"dominant_freq=([0-9.]+)", msg)
        if m_vx:
            rows.append({"phase": phase, "key": key, "seed": seed, "metric": "vx", "value": float(m_vx.group(1))})
        if m_f:
            rows.append({"phase": phase, "key": key, "seed": seed, "metric": "freq", "value": float(m_f.group(1))})
    return rows


def mean_std(vals: list[float]) -> tuple[float, float, int]:
    n = len(vals)
    if n == 0:
        return float("nan"), float("nan"), 0
    mean = sum(vals) / n
    var = sum((v - mean) ** 2 for v in vals) / (n - 1) if n > 1 else 0.0
    return mean, var**0.5, n


def build_tables(rows: list[dict]) -> dict:
    out: dict[str, dict[str, dict[str, list[float]]]] = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for r in rows:
        out[r["metric"]][r["key"]][r["phase"]].append(r["value"])
    return out


def main() -> None:
    rows = parse_tsv()
    tables = build_tables(rows)

    lines: list[str] = []
    lines.append("# Multi-seed waist ablation summary")
    lines.append("")
    lines.append("Speed command: 8.4 m/s. Eval = 4 env seeds on the seed-42 checkpoints;")
    lines.append("retrain = 3 fresh seeds warm-started from mainline `model_3945` (+600 iters).")
    lines.append("The waist has 4 joints: pitch, yaw, front_roll, rear_roll. 'Roll' therefore counts")
    lines.append("as two joints; 'lock roll' / 'only roll' lock / free both front and rear roll.")
    lines.append("")

    for metric, unit in (("vx", "m/s"), ("freq", "Hz")):
        title = "achieved forward speed" if metric == "vx" else "dominant gait frequency"
        lines.append(f"## {title} (mean ± std)")
        lines.append("")
        lines.append("| config | eval (n=4) | retrain (n=3) | pooled |")
        lines.append("|---|---|---|---|")
        for key in CONFIG_ORDER:
            label, _ = CONFIG_LABEL[key]
            ev = tables[metric][key].get("eval", [])
            rt = tables[metric][key].get("retrain", [])
            pooled = ev + rt
            em, es, en = mean_std(ev)
            rm, rs, rn = mean_std(rt)
            pm, ps, pn = mean_std(pooled)
            cells = []
            for m, s, n in ((em, es, en), (rm, rs, rn), (pm, ps, pn)):
                cells.append(f"{m:.2f} ± {s:.2f} (n={n})" if n else "—")
            lines.append(f"| {label} | {cells[0]} | {cells[1]} | {cells[2]} |")
        lines.append("")

    # Per-seed retrain speed table (exposes the single-free fragility).
    lines.append("## Retrain phase: per-seed achieved speed (m/s)")
    lines.append("")
    lines.append("| config | seed 101 | seed 202 | seed 303 |")
    lines.append("|---|---|---|---|")
    retrain_vx = defaultdict(dict)
    for r in rows:
        if r["phase"] == "retrain" and r["metric"] == "vx":
            retrain_vx[r["key"]][r["seed"]] = r["value"]
    for key in CONFIG_ORDER:
        label, _ = CONFIG_LABEL[key]
        vals = retrain_vx.get(key, {})
        cells = [f"{vals.get(s, float('nan')):.2f}" if s in vals else "—" for s in ("101", "202", "303")]
        lines.append(f"| {label} | {cells[0]} | {cells[1]} | {cells[2]} |")
    lines.append("")

    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # ---- figures ----
    speed_ev = {k: tables["vx"][k].get("eval", []) for k in CONFIG_ORDER}
    speed_rt = {k: tables["vx"][k].get("retrain", []) for k in CONFIG_ORDER}
    freq_ev = {k: tables["freq"][k].get("eval", []) for k in CONFIG_ORDER}
    freq_rt = {k: tables["freq"][k].get("retrain", []) for k in CONFIG_ORDER}

    fig, ax = plt.subplots(figsize=(4.8, 3.4))
    pos = range(len(CONFIG_ORDER))
    rng = np.random.default_rng(42)
    for p, k in zip(pos, CONFIG_ORDER):
        for vals, dx, color, hollow in ((speed_ev[k], -0.15, PAL["blue_main"], True),
                                        (speed_rt[k], +0.15, PAL["blue_secondary"], False)):
            if not vals:
                continue
            xj = np.full(len(vals), p + dx) + rng.uniform(-0.05, 0.05, len(vals))
            ax.plot(xj, vals, "o", ms=4, color=color, mfc=("white" if hollow else color),
                    mec=color, mew=0.8, alpha=0.9)
            m, s, _ = mean_std(vals)
            ax.errorbar(p + dx, m, yerr=s, fmt="none", ecolor=color, elinewidth=1.0, capsize=3, zorder=5)
            ax.plot([p + dx - 0.11, p + dx + 0.11], [m, m], color=color, lw=2, zorder=6)
    ax.axhline(8.4, color=PAL["neutral_mid"], ls="--", lw=1)
    ax.set_xticks(list(pos))
    ax.set_xticklabels([SHORT_LABEL[k] for k in CONFIG_ORDER], rotation=45, ha="right")
    ax.set_ylabel("achieved forward speed (m/s)")
    ax.set_ylim(0, 9.2)
    ax.legend(handles=[
        Line2D([], [], color=PAL["blue_main"], marker="o", mfc="white", mec=PAL["blue_main"], ls="none", ms=5, label="evaluation"),
        Line2D([], [], color=PAL["blue_secondary"], marker="o", mfc=PAL["blue_secondary"], ls="none", ms=5, label="retraining (n varies, see Table 3)"),
        Line2D([], [], color=PAL["neutral_mid"], ls="--", lw=1, label="command 8.4 m/s"),
    ], loc="lower right", frameon=False)
    fig.tight_layout()
    fig.savefig(ROOT / "reports" / "multiseed_ablation_speed.png", dpi=300)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.8, 3.4))
    for p, k in zip(pos, CONFIG_ORDER):
        vals = FOOT_CONTACT_FREQ.get(k, [])
        if not vals:
            continue
        xj = np.full(len(vals), p) + rng.uniform(-0.08, 0.08, len(vals))
        ax.plot(xj, vals, "o", ms=4, color=PAL["blue_main"], mec="white", mew=0.4, alpha=0.9)
        m, s, _ = mean_std(vals)
        ax.plot([p - 0.12, p + 0.12], [m, m], color=PAL["blue_main"], lw=2, zorder=6)
    ax.set_xticks(list(pos))
    ax.set_xticklabels([f"{SHORT_LABEL[k]} (n={len(FOOT_CONTACT_FREQ.get(k, []))})" for k in CONFIG_ORDER],
                       rotation=45, ha="right", fontsize=7)
    ax.set_ylabel("foot-contact cadence (Hz)")
    ax.set_ylim(2.4, 3.8)
    fig.tight_layout()
    fig.savefig(ROOT / "reports" / "multiseed_ablation_freq.png", dpi=300)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(3.6, 2.6))
    for k in CONFIG_ORDER:
        nfree = CHANNEL_FREE[k]
        vals = speed_ev[k] + speed_rt[k]
        if not vals:
            continue
        xj = np.full(len(vals), nfree) + rng.uniform(-0.12, 0.12, len(vals))
        ax.plot(xj, vals, "o", ms=5, color=CONFIG_COLOR[k], mec="white", mew=0.4, alpha=0.9)
    ax.set_xlabel("number of free waist channels")
    ax.set_ylabel("achieved forward speed (m/s)")
    ax.set_xticks([0, 1, 2, 3])
    ax.set_ylim(0, 9.2)
    handles = [Line2D([], [], color=CONFIG_COLOR[k], marker="o", ls="none", ms=5, label=SHORT_LABEL[k]) for k in CONFIG_ORDER]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=4, frameon=False, fontsize=6)
    fig.tight_layout()
    fig.savefig(ROOT / "reports" / "multiseed_ablation_redundancy.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"wrote {OUT_MD}")
    print("wrote multiseed_ablation_speed.png, _freq.png, _redundancy.png")


if __name__ == "__main__":
    main()
