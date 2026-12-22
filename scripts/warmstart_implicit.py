"""Pad the implicit-locked (12-DOF legs, 56-dim obs) policy into the 16-DOF flexible policy.

The spine joints are already present in the locked model's observation (joint_pos / joint_vel
blocks are 16-wide), so only the 12-wide action block and the 12-wide output layer need the
four spine dimensions zero-padded.
"""

from __future__ import annotations

import glob
import os
from pathlib import Path

import torch

SRC_GLOB = r"D:\IsaacLabRL\workspace\logs\rsl_rl\robocat_implicit_locked\*\model_299.pt"
OUT = Path(r"D:\IsaacLabRL\workspace\robocat\checkpoints\robocat_implicit_warmstart.pt")

LEG_POS_TO_K = {1: 0, 2: 1, 4: 2, 5: 3, 7: 4, 8: 5, 10: 6, 11: 7, 12: 8, 13: 9, 14: 10, 15: 11}
WAIST_STD = 0.3


def obs_column_map() -> list[int | None]:
    """Map flexible obs (60) columns to locked-model obs (56) columns."""
    mapping: list[int | None] = list(range(44))  # base(12) + joint_pos(16) + joint_vel(16)
    for p in range(16):  # actions block: locked has 12, flexible has 16
        mapping.append(44 + LEG_POS_TO_K[p] if p in LEG_POS_TO_K else None)
    return mapping


def main() -> None:
    matches = sorted(glob.glob(SRC_GLOB))
    if not matches:
        raise FileNotFoundError(f"no implicit-locked checkpoint matching: {SRC_GLOB}")
    src = matches[-1]
    print(f"[INFO] warm-starting from: {src}")
    ckpt = torch.load(src, map_location="cpu", weights_only=False)
    actor = ckpt["actor_state_dict"]
    critic = ckpt["critic_state_dict"]
    col_map = obs_column_map()

    new_actor = {}
    for key in ("mlp.2.weight", "mlp.2.bias", "mlp.4.weight", "mlp.4.bias"):
        new_actor[key] = actor[key].clone()
    new_actor["mlp.0.bias"] = actor["mlp.0.bias"].clone()
    new_actor["mlp.0.weight"] = torch.zeros(128, 60)
    for fc, rc in enumerate(col_map):
        if rc is not None:
            new_actor["mlp.0.weight"][:, fc] = actor["mlp.0.weight"][:, rc]

    out_w = torch.zeros(16, 128)
    out_b = torch.zeros(16)
    out_s = torch.full((16,), WAIST_STD)
    for p, k in LEG_POS_TO_K.items():
        out_w[p] = actor["mlp.6.weight"][k]
        out_b[p] = actor["mlp.6.bias"][k]
        out_s[p] = actor["distribution.std_param"][k]
    new_actor["mlp.6.weight"] = out_w
    new_actor["mlp.6.bias"] = out_b
    new_actor["distribution.std_param"] = out_s

    new_critic = {}
    for key in ("mlp.2.weight", "mlp.2.bias", "mlp.4.weight", "mlp.4.bias", "mlp.6.weight", "mlp.6.bias"):
        new_critic[key] = critic[key].clone()
    new_critic["mlp.0.bias"] = critic["mlp.0.bias"].clone()
    new_critic["mlp.0.weight"] = torch.zeros(128, 60)
    for fc, rc in enumerate(col_map):
        if rc is not None:
            new_critic["mlp.0.weight"][:, fc] = critic["mlp.0.weight"][:, rc]

    OUT.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "actor_state_dict": new_actor,
            "critic_state_dict": new_critic,
            "optimizer_state_dict": None,
            "iter": 0,
            "infos": {"warm_started_from": os.path.basename(src)},
        },
        OUT,
    )
    print(f"[OK] wrote implicit warm-start checkpoint: {OUT}")


if __name__ == "__main__":
    main()
