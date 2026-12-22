# Meshes

The leg meshes (`calf.dae`, `calf_mirror.dae`, `foot.dae`, `hip.dae`, `thigh.dae`,
`thigh_mirror.dae`) are copied from the Unitree Go2 robot model and are intentionally **not**
redistributed in this repository to keep licensing risk low.

To reproduce the full robot, download the Unitree Go2 meshes from the official Unitree repository
(for example `unitree_ros` or `unitree_rl_gym`) and place the six `.dae` files listed above into
this directory. The URDF references them as
`package://robocat_description/meshes/<name>.dae`.
