"""Gait-shaping reward terms for RoboCat."""

import torch

from isaaclab.managers import SceneEntityCfg


_K = 4.0
"""Sharpness of the phase-synchrony kernels. Higher values make small misalignments cost more."""


def _thigh_deviations(env, asset_cfg: SceneEntityCfg) -> tuple[torch.Tensor, ...]:
    """Return the four thigh-joint deviations from their default pose (FL, FR, RL, RR)."""
    asset = env.scene[asset_cfg.name]
    names = asset.data.joint_names
    idx = [names.index(n) for n in ("FL_thigh_joint", "FR_thigh_joint", "RL_thigh_joint", "RR_thigh_joint")]
    d = asset.data.joint_pos.torch[:, idx] - asset.data.default_joint_pos.torch[:, idx]
    return d[:, 0], d[:, 1], d[:, 2], d[:, 3]


def bound_gait_components(env, asset_cfg: SceneEntityCfg) -> dict[str, torch.Tensor]:
    """Diagnostic decomposition of the bound-gait score.

    A pure bound requires all three of: front pair in phase, rear pair in phase, and
    the front pair anti-phase with the rear pair. The three terms are multiplied (not
    averaged) so that a gait missing any one condition scores near zero, while a
    diagonal trot is explicitly suppressed.
    """
    dfl, dfr, drl, drr = _thigh_deviations(env, asset_cfg)

    front_sync = 1.0 - torch.tanh(_K * torch.abs(dfl - dfr))
    rear_sync = 1.0 - torch.tanh(_K * torch.abs(drl - drr))
    # Front-pair mean vs rear-pair mean should be anti-phase.
    anti = 1.0 - torch.tanh(_K * 0.5 * torch.abs((dfl + dfr) + (drl + drr)))
    # Diagonal pairs in phase is the signature of a trot.
    diag_trot = 0.5 * (1.0 - torch.tanh(_K * torch.abs(dfl - drr))) + 0.5 * (
        1.0 - torch.tanh(_K * torch.abs(dfr - drl))
    )
    amplitude = torch.tanh(torch.abs(dfl) + torch.abs(dfr) + torch.abs(drl) + torch.abs(drr))

    bound = front_sync * rear_sync * anti
    return {
        "front_sync": front_sync,
        "rear_sync": rear_sync,
        "anti": anti,
        "diag_trot": diag_trot,
        "amplitude": amplitude,
        "bound": bound,
    }


def bound_gait_reward(env, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Reward a real cat-like bound using thigh swing phases (not foot contact).

    Front thighs swing in phase, rear thighs swing in phase, front/rear anti-phase,
    gated by swing amplitude so tiptoeing (tiny, contact-only motion) scores zero.
    """
    c = bound_gait_components(env, asset_cfg)
    # Suppress the trot by up to half; a pure bound has diag_trot ~ 0 so it is unaffected.
    return c["amplitude"] * c["bound"] * (1.0 - 0.5 * c["diag_trot"])


def rotary_gallop_reward(env, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Reward a cat-like rotary gallop (footfall order LH, RH, RF, LF).

    Unlike a bound, each pair carries a lead: the two hind legs and the two fore
    legs land nearly together but with a small stagger, and the lead is *diagonal*
    (right hind + left fore, or its mirror). That diagonal-lead sign is the
    rotary-gallop signature; a unilateral lead is a transverse gallop and scores
    zero, while a bound (no lead) scores half. Gated by swing amplitude and
    suppressed for the diagonal trot.
    """
    dfl, dfr, drl, drr = _thigh_deviations(env, asset_cfg)

    # Softer kernels than the bound reward: a gallop pair is *nearly* in phase,
    # so a small lead must not collapse the pair-synchrony term to zero.
    k_pair = 2.0
    front_sync = 1.0 - torch.tanh(k_pair * torch.abs(dfl - dfr))
    rear_sync = 1.0 - torch.tanh(k_pair * torch.abs(drl - drr))
    anti = 1.0 - torch.tanh(k_pair * 0.5 * torch.abs((dfl + dfr) + (drl + drr)))
    diag_trot = 0.5 * (1.0 - torch.tanh(_K * torch.abs(dfl - drr))) + 0.5 * (
        1.0 - torch.tanh(_K * torch.abs(dfr - drl))
    )

    # Lead signs. Rotary gallop: diagonal lead -> lead_hind * lead_fore > 0.
    # Transverse gallop: unilateral lead -> product < 0. Bound: ~0.
    lead_hind = drr - drl
    lead_fore = dfl - dfr
    rotary = torch.tanh(2.0 * lead_hind) * torch.tanh(2.0 * lead_fore)

    amplitude = torch.tanh(torch.abs(dfl) + torch.abs(dfr) + torch.abs(drl) + torch.abs(drr))
    pair_shape = front_sync * rear_sync * anti
    shape = amplitude * pair_shape * (1.0 - 0.5 * diag_trot) * (0.5 + 0.5 * rotary)
    # Gate by forward speed: the gait shape is only rewarded while actually running,
    # so the policy learns speed first and the rotary-gallop shape second (mirroring
    # the flight term). Without this, a slow in-place gallop satisfies the shape term
    # and stalls forward-speed learning.
    fwd_speed = torch.clamp(env.scene[asset_cfg.name].data.root_lin_vel_b.torch[:, 0], min=0.0)
    return shape * fwd_speed
