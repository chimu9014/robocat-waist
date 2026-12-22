"""Open the calf (knee) limits on the 2x-body robot so the legs can fully extend.

The loose-limit calf upper bound is -0.4 rad (-23 deg): the knee can never straighten.
Opening it to 0.0 rad lets the leg fully extend during propulsion, matching the cheetah.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

SRC = Path(r"D:\IsaacLabRL\workspace\robocat\model\source\robots\robocat_description\urdf\robocat_body2x_looselimits.urdf")
DST = Path(r"D:\IsaacLabRL\workspace\robocat\model\source\robots\robocat_description\urdf\robocat_body2x_fullextend.urdf")


def main() -> None:
    tree = ET.parse(SRC)
    root = tree.getroot()
    changed = 0
    for joint in root.findall("joint"):
        name = joint.get("name") or ""
        if "_calf_joint" not in name:
            continue
        limit = joint.find("limit")
        if limit is None:
            continue
        # Keep the deep tuck, open the extension side so the knee can straighten.
        limit.set("lower", "-3.5")
        limit.set("upper", "0.0")
        changed += 1
    if changed != 4:
        raise RuntimeError(f"expected 4 calf joints, changed {changed}")
    ET.indent(tree, space="  ")
    tree.write(DST, xml_declaration=True, encoding="utf-8")
    print(f"[OK] wrote {DST}")


if __name__ == "__main__":
    main()
