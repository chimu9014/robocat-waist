# RoboCat: a four-DOF flexible-waist quadruped for high-speed bounding

This repository accompanies the manuscript

> **A four-degree-of-freedom flexible waist enables high-speed quadrupedal bounding through
> redundant compliance channels, not propulsive power**

submitted to *Bioinspiration & Biomimetics*.

RoboCat is a Unitree Go2 quadruped whose rigid trunk is replaced by a four-degree-of-freedom
waist (pitch, yaw, and independent front and rear roll). All experiments are simulation-only and
use NVIDIA Isaac Lab with RSL-RL. This repository provides the task code, robot model, motion
reference, training/evaluation/analysis scripts, random seeds, and the result tables reported in
the paper. Trained policy checkpoints and raw rollout logs are available from the corresponding
author upon reasonable request.

## Environment

- Python 3.12.15
- Isaac Sim 6.2.0
- Isaac Lab 28.0.0 (`isaaclab`, `isaaclab_assets 2.0.1`, `isaaclab_tasks 25.2.0`, `isaaclab_rl 1.5.1`)
- PyTorch 2.11.0+cu130
- RSL-RL (installed from source; no version metadata is available in this environment)

## Repository layout

```text
robocat_tasks/              Isaac Lab task code (environment, agents, gait/reward definitions)
model/source/robots/
  robocat_description/      URDF robot definitions (urdf/, config/); leg meshes are fetched from Unitree
mocap/                      Processed cheetah motion reference (.npz/.npy) used for reward shaping
scripts/                    Training, evaluation, analysis, and report-generation scripts
reports/                    Result tables (.tsv) backing the paper's tables and figures
```

The raw AcinoSet cheetah dataset is not redistributed here; obtain it from the original AcinoSet
source and regenerate the reference with `scripts/build_cheetah_reference.py` and
`scripts/triangulate_cheetah.py`.

The Unitree Go2 leg meshes are likewise not redistributed; see
`model/source/robots/robocat_description/meshes/README.md` for where to obtain them.

## Random seeds

- Mainline bounding policy: seed 42 (checkpoint `model_3945`).
- Warm-started single-channel and soft-lock retraining: seeds 101, 202, 303.
- Additional only-roll / only-yaw retraining seeds: 404, 505.
- Evaluations use four environment seeds per policy (see the paper's Methods).

All seed values used for the reported result tables are embedded in the corresponding `.tsv` rows.

## Reproducing the main results

1. Install Isaac Sim 6.2.0 and Isaac Lab 28.0.0, then install RSL-RL.
2. Make `robocat_tasks` importable (for example, add this repository root to `PYTHONPATH` or
   install it as a package).
3. Build the robot USD from the URDF with the `scripts/convert*.ps1` helpers, or use the provided
   `model/source` URDF directly.
4. Run the mainline two-stage curriculum:
   - stage 1 (doubled body, 4x leg limits, 6-9 m/s): see `scripts/train.ps1` and
     `scripts/run_mainline_multiseed.ps1`.
   - stage 2 (full knee extension, 8-11 m/s, warm-started): see the same scripts.
5. Run the ablation and evaluation batteries:
   - `scripts/run_multiseed_ablation.ps1`
   - `scripts/run_roll_split_multiseed.ps1`
   - `scripts/run_mobility_multiseed.ps1`
   - `scripts/run_mainline_multiseed.ps1`
6. Regenerate the reported tables with the `*_report.py` scripts (for example
   `scripts/multiseed_ablation_report.py`, `scripts/phase_report.py`,
   `scripts/roll_split_report.py`, `scripts/mobility_report.py`).

## Result tables

The `.tsv` files in `reports/` contain the per-seed measurements behind the paper's tables and
figures, including speed ceilings, soft-lock ablation, roll-split ablation, cadence/phase,
mobility (S-path), and matched-speed cost-of-transport measurements.

## Known limitations

- A few scripts contain absolute paths rooted at the original local checkout
  (`D:\IsaacLabRL\workspace\robocat`). Adjust these to your checkout location before running.
- Trained checkpoints and raw rollout logs are intentionally excluded from this repository
  because of size; request them from the corresponding author.
- Unitree Go2 leg meshes are excluded for license safety and must be fetched from Unitree's
  official repository.

## License

See `LICENSE`.
