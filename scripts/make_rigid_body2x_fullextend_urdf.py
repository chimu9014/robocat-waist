"""Generate a rigid-trunk variant of robocat_body2x_fullextend.urdf.

Converts the four waist revolute joints to fixed joints so the front trunk, waist
links and rear trunk form one rigid body. Legs, masses, body proportions and the
fully-extendable calf limits are unchanged. Used for the straight-line running
ablation on the current 2x-body mainline.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

SRC = Path(r"D:\IsaacLabRL\workspace\robocat\model\source\robots\robocat_description\urdf\robocat_body2x_fullextend.urdf")
DST = Path(r"D:\IsaacLabRL\workspace\robocat\model\source\robots\robocat_description\urdf\robocat_body2x_fullextend_rigid.urdf")

WAIST_JOINTS = {"front_roll_joint", "waist_pitch_joint", "waist_yaw_joint", "rear_roll_joint"}


def main() -> None:
    tree = ET.parse(SRC)
    root = tree.getroot()
    changed = 0
    for joint in root.findall("joint"):
        if joint.get("name") not in WAIST_JOINTS:
            continue
        joint.set("type", "fixed")
        for limit in joint.findall("limit"):
            joint.remove(limit)
        axis = joint.find("axis")
        if axis is not None:
            axis.set("xyz", "0 0 0")
        changed += 1
    if changed != 4:
        raise RuntimeError(f"expected 4 waist joints, changed {changed}")
    ET.indent(tree, space="  ")
    tree.write(DST, xml_declaration=True, encoding="utf-8")
    print(f"[OK] wrote rigid URDF: {DST} ({changed} waist joints fixed)")


if __name__ == "__main__":
    main()
