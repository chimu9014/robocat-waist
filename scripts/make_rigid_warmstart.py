"""Convert a 16-DOF flexible policy into a 12-DOF locked-waist warm-start.

Drops the four waist dimensions from the observation (60 -> 56) and from the actor output
(16 -> 12) so the locked-waist (rigid) turn task can warm-start from the flexible turning
policy while keeping the exact same leg behavior.
"""

from __future__ import annotations

from pathlib import Path

import torch

SRC = Path(r"D:\IsaacLabRL\env\isaaclab\logs\rsl_rl\robocat_cheetah_body2x_fullextend\2026-10-27_16-26-04\model_3945.pt")
OUT = Path(r"D:\IsaacLabRL\workspace\robocat\checkpoints\turn_rigid_warmstart_fair.pt")

# rigid action index -> flexible joint index (waist joints 0,3,6,9 are dropped)
RIGID_TO_FLEX = {0: 1, 1: 2, 2: 4, 3: 5, 4: 7, 5: 8, 6: 10, 7: 11, 8: 12, 9: 13, 10: 14, 11: 15}


def obs_column_map() -> list[int]:
    """Map rigid obs (56) columns to flexible obs (60) columns."""
    mapping = list(range(44))  # base(12) + joint_pos(16) + joint_vel(16)
    for k in range(12):  # actions block: rigid 12 -> flexible 16
        mapping.append(44 + RIGID_TO_FLEX[k])
    return mapping


def main() -> None:
    ckpt = torch.load(SRC, map_location="cpu", weights_only=False)
    actor = ckpt["actor_state_dict"]
    critic = ckpt["critic_state_dict"]
    col_map = obs_column_map()

    new_actor = {}
    for key in list(actor):
        if key == "mlp.0.weight":
            new_actor[key] = actor[key][:, col_map].clone()  # (128, 56)
        elif key == "mlp.6.weight":
            new_actor[key] = actor[key][list(RIGID_TO_FLEX.values())].clone()  # (12, 128)
        elif key == "mlp.6.bias":
            new_actor[key] = actor[key][list(RIGID_TO_FLEX.values())].clone()  # (12,)
        elif key == "distribution.std_param":
            new_actor[key] = actor[key][list(RIGID_TO_FLEX.values())].clone()  # (12,)
        else:
            new_actor[key] = actor[key].clone()

    new_critic = {}
    for key in list(critic):
        if key == "mlp.0.weight":
            new_critic[key] = critic[key][:, col_map].clone()
        else:
            new_critic[key] = critic[key].clone()

    OUT.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "actor_state_dict": new_actor,
            "critic_state_dict": new_critic,
            "optimizer_state_dict": None,
            "iter": 0,
            "infos": {"warm_started_from": SRC.name},
        },
        OUT,
    )
    print(f"[OK] wrote {OUT}")


if __name__ == "__main__":
    main()
