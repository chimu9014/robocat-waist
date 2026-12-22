# -*- coding: utf-8 -*-
"""Compare flexible vs rigid URDF: total mass, CoM, and pitch inertia about the waist axis."""
import xml.etree.ElementTree as ET
from collections import defaultdict

import numpy as np

FLEX = r"D:\IsaacLabRL\workspace\robocat\model\source\robots\robocat_description\urdf\robocat_body2x_fullextend.urdf"
RIGID = r"D:\IsaacLabRL\workspace\robocat\model\source\robots\robocat_description\urdf\robocat_body2x_fullextend_rigid.urdf"


def parse_vec(s):
    return np.array([float(x) for x in s.split()], dtype=float)


def parse(urdf_path):
    tree = ET.parse(urdf_path)
    root = tree.getroot()
    links = {}
    for link in root.findall("link"):
        name = link.get("name")
        inertial = link.find("inertial")
        if inertial is None:
            links[name] = {"mass": 0.0, "com": np.zeros(3), "I": np.zeros((3, 3))}
            continue
        mass = float(inertial.find("mass").get("value"))
        origin = parse_vec(inertial.find("origin").get("xyz", "0 0 0"))
        inertia = inertial.find("inertia")
        ixx = float(inertia.get("ixx"))
        iyy = float(inertia.get("iyy"))
        izz = float(inertia.get("izz"))
        ixy = float(inertia.get("ixy", "0"))
        ixz = float(inertia.get("ixz", "0"))
        iyz = float(inertia.get("iyz", "0"))
        links[name] = {
            "mass": mass,
            "com": origin,  # link-frame CoM position
            "I": np.array([[ixx, ixy, ixz], [ixy, iyy, iyz], [ixz, iyz, izz]]),
        }
    # build parent map and joint origin (link child -> parent link)
    parent = {}
    jorigin = {}
    for joint in root.findall("joint"):
        child = joint.find("child").get("link")
        par = joint.find("parent").get("link")
        parent[child] = par
        jorigin[child] = parse_vec(joint.find("origin").get("xyz", "0 0 0"))
    # base link: first link without a parent
    base = next(n for n in links if n not in parent)
    return links, parent, jorigin, base


def world_pos(links, parent, jorigin, base):
    """Zero-pose world-frame CoM position for each link."""
    pos = {}
    def rec(link, p):
        if link == base:
            pos[link] = links[link]["com"]
        else:
            par_pos = rec(parent[link], p)
            pos[link] = par_pos + jorigin[link] + links[link]["com"]
        return pos[link]
    for n in links:
        rec(n, pos)
    return pos


def analyze(path):
    links, parent, jorigin, base = parse(path)
    wpos = world_pos(links, parent, jorigin, base)
    total_mass = sum(l["mass"] for l in links.values())
    com = sum(l["mass"] * wpos[n] for n, l in links.items()) / total_mass
    # pitch (y) inertia about the origin (0,0,0), parallel-axis theorem
    iyy_origin = 0.0
    ixx_origin = 0.0
    izz_origin = 0.0
    for n, l in links.items():
        c = wpos[n]
        m = l["mass"]
        I = l["I"]
        # translate link inertia (about its CoM) to origin
        dx, dy, dz = c
        r2 = dx * dx + dy * dy + dz * dz
        I_org = I + m * (r2 * np.eye(3) - np.outer(c, c))
        ixx_origin += I_org[0, 0]
        iyy_origin += I_org[1, 1]
        izz_origin += I_org[2, 2]
    # front / rear subsystem pitch inertia about origin (split at waist)
    front = [n for n in links if n.startswith(("front_trunk", "Head", "FL_", "FR_"))]
    rear = [n for n in links if n.startswith(("rear_trunk", "RL_", "RR_"))]
    waist = [n for n in links if n.startswith("waist_")]
    def sub_iyy(names):
        tot = 0.0
        for n in names:
            c = wpos[n]
            m = links[n]["mass"]
            I = links[n]["I"]
            dx, dy, dz = c
            r2 = dx * dx + dy * dy + dz * dz
            I_org = I + m * (r2 * np.eye(3) - np.outer(c, c))
            tot += I_org[1, 1]
        return tot
    return {
        "total_mass": total_mass,
        "com": com,
        "ixx_origin": ixx_origin,
        "iyy_origin": iyy_origin,
        "izz_origin": izz_origin,
        "front_mass": sum(links[n]["mass"] for n in front),
        "rear_mass": sum(links[n]["mass"] for n in rear),
        "waist_mass": sum(links[n]["mass"] for n in waist),
        "front_iyy": sub_iyy(front),
        "rear_iyy": sub_iyy(rear),
        "waist_iyy": sub_iyy(waist),
    }


flex = analyze(FLEX)
rigid = analyze(RIGID)
for label, d in (("FLEX", flex), ("RIGID", rigid)):
    print(f"[{label}] mass={d['total_mass']:.4f} kg  com={np.round(d['com'],4)}")
    print(f"  Ixx={d['ixx_origin']:.4f}  Iyy={d['iyy_origin']:.4f}  Izz={d['izz_origin']:.4f} (about origin, kg m^2)")
    print(f"  front_mass={d['front_mass']:.4f} rear_mass={d['rear_mass']:.4f} waist_mass={d['waist_mass']:.4f}")
    print(f"  front_Iyy={d['front_iyy']:.4f} rear_Iyy={d['rear_iyy']:.4f} waist_Iyy={d['waist_iyy']:.4f}")
print("--- comparison ---")
print(f"total mass diff = {rigid['total_mass']-flex['total_mass']:+.4f} kg")
print(f"pitch Iyy (origin) diff = {rigid['iyy_origin']-flex['iyy_origin']:+.4f} kg m^2")
print(f"front Iyy diff = {rigid['front_iyy']-flex['front_iyy']:+.4f} kg m^2")
print(f"rear Iyy diff = {rigid['rear_iyy']-flex['rear_iyy']:+.4f} kg m^2")
