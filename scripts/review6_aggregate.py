# -*- coding: utf-8 -*-
"""Aggregate existing review5 spatiotemporal + S-path JSONs for review6 items 3 and 4."""
import json
from pathlib import Path

import numpy as np

REPORTS = Path(r"D:\IsaacLabRL\workspace\robocat\reports")

CONFIGS = {
    "mainline": ["flex_ws"],
    "lockpitch": ["lockpitch_s101", "lockpitch_s202", "lockpitch_s303"],
    "lockroll": ["lockroll_s101", "lockroll_s202", "lockroll_s303"],
    "lockyaw": ["lockyaw_s101", "lockyaw_s202", "lockyaw_s303"],
    "onlypitch": ["onlypitch_s101", "onlypitch_s202", "onlypitch_s303"],
    "onlyroll": ["onlyroll_s101", "onlyroll_s202", "onlyroll_s303", "onlyroll_s404", "onlyroll_s505"],
    "onlyyaw": ["onlyyaw_s101", "onlyyaw_s202", "onlyyaw_s303", "onlyyaw_s404", "onlyyaw_s505"],
    "locked": ["locked_s101", "locked_s202", "locked_s303"],
}


def load(name):
    p = REPORTS / f"review5_spatio_{name}.json"
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def item3():
    print("=== ITEM 3: gait stability per configuration (spatiotemporal probe, 8.4 m/s) ===")
    rows = []
    for cfg, names in CONFIGS.items():
        sp = [load(n) for n in names]
        sp = [d for d in sp if d is not None]
        n = len(sp)
        v = [d["achieved_speed"] for d in sp]
        flight = [d["flight_fraction"] for d in sp]
        fall = [d["fall_rate"] for d in sp]
        stride = [d["stride_length_m"] for d in sp]
        duty = {k: [d["duty_factor"][k] for d in sp] for k in ("FL_foot", "FR_foot", "RL_foot", "RR_foot")}
        fore_sym = [abs(d["duty_factor"]["FL_foot"] - d["duty_factor"]["FR_foot"]) for d in sp]
        hind_sym = [abs(d["duty_factor"]["RL_foot"] - d["duty_factor"]["RR_foot"]) for d in sp]
        standstill = sum(1 for x in v if x < 0.5)
        runs = sum(1 for x in v if x >= 6.0)
        print(f"{cfg}: n={n} v={np.mean(v):.2f}±{np.std(v):.2f} fall={max(fall):.1%} "
              f"flight={np.mean(flight):.2f} stride={np.mean(stride):.2f} "
              f"dutyFL={np.mean(duty['FL_foot']):.2f} fore|FL-FR|={np.mean(fore_sym):.3f} hind|RL-RR|={np.mean(hind_sym):.3f} "
              f"runs={runs}/{n} standstill={standstill}/{n}")
        rows.append((cfg, n, v, fall, flight, stride, duty, fore_sym, hind_sym, standstill, runs))
    return rows


def paired(data_pairs):
    """data_pairs: list of (flex, locked) floats."""
    d = [f - l for f, l in data_pairs]
    d = np.array(d)
    mean = d.mean()
    # bootstrap CI (10k resamples)
    rng = np.random.default_rng(0)
    bs = [rng.choice(d, size=len(d), replace=True).mean() for _ in range(10000)]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return mean, lo, hi, d


def item4():
    print("\n=== ITEM 4: turning paired per-seed stats ===")
    conditions = {
        "4m_a2.5": ("4mps_a2.5",),
        "5m_a2.5": ("5mps_a2.5",),
        "4m_a3.5_hard": ("4.0mps_a3.5", "4mps_a3.5"),
    }
    seeds = ["", "_s101", "_s202", "_s303"]
    for cond, bases in conditions.items():
        yaw_pairs, tor_pairs = [], []
        for sd in seeds:
            base = bases[0] if sd == "" else bases[-1]
            fp = REPORTS / f"s_path_soft_turnflex_{base}{sd}.json"
            lp = REPORTS / f"s_path_soft_turnlocked_{base}{sd}.json"
            if fp.exists() and lp.exists():
                fd = json.loads(fp.read_text(encoding="utf-8"))
                ld = json.loads(lp.read_text(encoding="utf-8"))
                yaw_pairs.append((fd["yaw_track_err_mean_rad_s"], ld["yaw_track_err_mean_rad_s"]))
                tor_pairs.append((fd["leg_torque_sum_Nm"], ld["leg_torque_sum_Nm"]))
        for metric, pairs in (("yaw_err", yaw_pairs), ("leg_torque", tor_pairs)):
            mean, lo, hi, d = paired(pairs)
            print(f"{cond} {metric}: n={len(pairs)} paired diff (flex-locked)={mean:+.3f} "
                  f"95% CI [{lo:+.3f}, {hi:+.3f}]")
        print()


if __name__ == "__main__":
    item3()
    item4()
