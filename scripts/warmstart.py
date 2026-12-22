"""Pad the rigid-trunk (12-DOF) policy into a flexible (16-DOF) warm-start checkpoint.

The rigid policy's leg observation/action dimensions are copied into the flexible model
(whose spine joints are interleaved in the articulation ordering); the four spine
dimensions are zero-initialized so the policy starts by holding the waist at neutral
while keeping the already-learned walking legs.
"""

from __future__ import annotations

import glob
import os
from pathlib import Path

import torch

RIGID_GLOB = r"D:\IsaacLabRL\workspace\logs\rsl_rl\robocat_rigid\*\model_299.pt"
OUT = Path(r"D:\IsaacLabRL\workspace\robocat\checkpoints\robocat_warmstart.pt")

# Flexible articulation joint index -> rigid leg joint index. The four spine joints
# (indices 0, 3, 6, 9) have no rigid counterpart.
LEG_POS_TO_K = {1: 0, 2: 1, 4: 2, 5: 3, 7: 4, 8: 5, 10: 6, 11: 7, 12: 8, 13: 9, 14: 10, 15: 11}
WAIST_POS = (0, 3, 6, 9)
WAIST_STD = 0.3


def obs_column_map() -> list[int | None]:
    """Map each flexible obs column (60) to its rigid obs column (48), or None for zero."""
    mapping: list[int | None] = list(range(12))  # base_lin_vel/ang_vel, gravity, commands
    for block_base in (12, 24, 36):  # joint_pos, joint_vel, actions blocks in the rigid obs
        for p in range(16):
            mapping.append(block_base + LEG_POS_TO_K[p] if p in LEG_POS_TO_K else None)
    return mapping


def pad_first_layer(weight: torch.Tensor, col_map: list[int | None]) -> torch.Tensor:
    """(out, 48) -> (out, 60)."""
    out_features = weight.shape[0]
    out = torch.zeros(out_features, 60)
    for fc, rc in enumerate(col_map):
        if rc is not None:
            out[:, fc] = weight[:, rc]
    return out


def pad_outputs(weight: torch.Tensor, bias: torch.Tensor, std: torch.Tensor):
    """(12, h), (12,), (12,) -> (16, h), (16,), (16,)."""
    hidden = weight.shape[1]
    out_w = torch.zeros(16, hidden)
    out_b = torch.zeros(16)
    out_s = torch.full((16,), WAIST_STD)
    for p, k in LEG_POS_TO_K.items():
        out_w[p] = weight[k]
        out_b[p] = bias[k]
        out_s[p] = std[k]
    return out_w, out_b, out_s


def main() -> None:
    matches = sorted(glob.glob(RIGID_GLOB))
    if not matches:
        raise FileNotFoundError(f"no rigid checkpoint matching: {RIGID_GLOB}")
    src = matches[-1]
    print(f"[INFO] warm-starting from: {src}")
    ckpt = torch.load(src, map_location="cpu", weights_only=False)
    actor = ckpt["actor_state_dict"]
    critic = ckpt["critic_state_dict"]
    col_map = obs_column_map()

    new_actor = {}
    for key in ("mlp.2.weight", "mlp.2.bias", "mlp.4.weight", "mlp.4.bias"):
        new_actor[key] = actor[key].clone()
    new_actor["mlp.0.weight"] = pad_first_layer(actor["mlp.0.weight"], col_map)
    new_actor["mlp.0.bias"] = actor["mlp.0.bias"].clone()
    aw, ab, asd = pad_outputs(actor["mlp.6.weight"], actor["mlp.6.bias"], actor["distribution.std_param"])
    new_actor["mlp.6.weight"] = aw
    new_actor["mlp.6.bias"] = ab
    new_actor["distribution.std_param"] = asd

    new_critic = {}
    for key in ("mlp.2.weight", "mlp.2.bias", "mlp.4.weight", "mlp.4.bias", "mlp.6.weight", "mlp.6.bias"):
        new_critic[key] = critic[key].clone()
    new_critic["mlp.0.weight"] = pad_first_layer(critic["mlp.0.weight"], col_map)
    new_critic["mlp.0.bias"] = critic["mlp.0.bias"].clone()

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
    print(f"[OK] wrote warm-start checkpoint: {OUT}")


if __name__ == "__main__":
    main()
