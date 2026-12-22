"""Generate a 2x-body-length RoboCat URDF from the loose-limits variant.

Only the body is scaled: hip positions, hip rotors and the head move 2x further out,
and the front/rear trunk boxes + inertials are stretched 2x. Leg links (thigh, calf, foot)
and the waist are unchanged.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

SRC = Path(r"D:\IsaacLabRL\workspace\robocat\model\source\robots\robocat_description\urdf\robocat_looselimits.urdf")
DST = Path(r"D:\IsaacLabRL\workspace\robocat\model\source\robots\robocat_description\urdf\robocat_body2x_looselimits.urdf")

BODY_PARENTS = {"front_trunk", "rear_trunk"}


def scale_xyz(xyz: str, factor: float) -> str:
    parts = [float(v) for v in xyz.split()]
    parts[0] *= factor
    return " ".join(f"{v:.8g}" for v in parts)


def main() -> None:
    tree = ET.parse(SRC)
    root = tree.getroot()

    # 1) Move hip / rotor / head joints that hang off the two trunks 2x in X.
    for joint in root.findall("joint"):
        parent = joint.find("parent")
        if parent is None or parent.get("link") not in BODY_PARENTS:
            continue
        origin = joint.find("origin")
        if origin is not None and origin.get("xyz"):
            origin.set("xyz", scale_xyz(origin.get("xyz"), 2.0))

    # 2) Stretch the trunk visual/collision boxes and inertials 2x in X.
    for link in root.findall("link"):
        if link.get("name") not in BODY_PARENTS:
            continue
        for child in link:
            if child.tag == "inertial":
                origin = child.find("origin")
                if origin is not None and origin.get("xyz"):
                    origin.set("xyz", scale_xyz(origin.get("xyz"), 2.0))
            elif child.tag in ("visual", "collision"):
                origin = child.find("origin")
                if origin is not None and origin.get("xyz"):
                    origin.set("xyz", scale_xyz(origin.get("xyz"), 2.0))
                geo = child.find("geometry")
                if geo is not None:
                    box = geo.find("box")
                    if box is not None and box.get("size"):
                        w, h, d = (float(v) for v in box.get("size").split())
                        box.set("size", f"{w * 2:.8g} {h:.8g} {d:.8g}")

    ET.indent(tree, space="  ")
    tree.write(DST, xml_declaration=True, encoding="utf-8")
    print(f"[OK] wrote {DST}")


if __name__ == "__main__":
    main()
