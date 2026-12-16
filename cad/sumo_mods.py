# -*- coding: utf-8 -*-
"""Sumo front mods for the JetBot - parametric, run with FreeCAD:

    freecadcmd cad/sumo_mods.py        # writes cad/sumo_mods.FCStd and cad/stl/*.stl

Coordinates and mount like the team's Manta (jetbot-ag/addons/manta, sheet "Parameter"):
mm, Z = 0 ground, FRONT = -X, wheel axle at X = -22.
Mount = vertical web plate ("Steg") in front of the chassis + foot plate under the
chassis bottom plate, screwed into the bottom plate holes (X = -60, Y = +-24, M3).
The web has the same M3 holes (Z = 46, Y = +-24) as the Manta, so a Panzer still fits.

Mods (all print in BLACK PLA - the camera must not mistake the mod for the white ring edge):
  keil          low wedge, 1 mm above ground: slides under the opponent and lifts it
  keil_ballast  wedge + 2 ballast pockets in front of the axle (fill 150-250 g steel balls/nuts,
                close with tape): more weight on the drive wheels = more pushing force
  pflug         V-plow: turns the opponent sideways
  rammbock      flat bumper (reference)
Sim versions: gazebo/make_variants.py (jetbot_mod_*), tournament results in README_SUMO.md.
"""
import os

import FreeCAD as App
import Mesh
import MeshPart
import Part

P = dict(                       # all in mm
    bohrung=3.4,                # M3 clearance
    steg_x=72.0, steg_d=3.0,    # web inner face distance from centre, thickness
    steg_b=80.0, steg_z=52.0,   # web width, top edge
    schr_z=46.0, schr_y=24.0,   # web screw holes (same as Manta)
    fuss_z=15.95, fuss_d=2.4,   # underside of chassis bottom plate, foot plate thickness
    fuss_x=52.0, fuss_b=70.0,   # foot plate reaches back to X = -52, width
    chassis_schr_x=60.0,        # bottom plate screw X
    senk_d=6.5,                 # counterbore for the screw head from below
    kugel_d=16.0,               # U-notch in the foot plate for the front caster ball (X = -60, Y = 0, ~13 mm)
    boden=1.0,                  # ground clearance of wedge / plow
    spitze=1.2,                 # wedge tip thickness
    keil_x=153.0,               # wedge tip X (= -153)
    keil_z=39.0,                # wedge height at the web
    breite=140.0,               # wedge / plow / bumper width (wheels end at +-72)
    pflug_h=35.0, pflug_d=3.0,  # plow wall height, thickness
    bal_x1=78.0, bal_x2=102.0,  # ballast pockets X range (from centre, front)
    bal_y1=8.0, bal_y2=58.0,    # ballast pockets Y range (each side)
    bal_h=20.0,                 # pocket height from the bottom
)
OUT = os.path.dirname(os.path.abspath(__file__))
V = App.Vector


def box(x0, x1, y0, y1, z0, z1):
    return Part.makeBox(x1 - x0, y1 - y0, z1 - z0, V(x0, y0, z0))


def hole_z(x, y, z0, z1, d):
    return Part.makeCylinder(d / 2, z1 - z0, V(x, y, z0), V(0, 0, 1))


def hole_x(x0, x1, y, z, d):
    return Part.makeCylinder(d / 2, x1 - x0, V(x0, y, z), V(1, 0, 0))


def mount():
    """Web plate + foot plate with the M3 holes."""
    sx0, sx1 = -P['steg_x'] - P['steg_d'], -P['steg_x']
    fz0 = P['fuss_z'] - P['fuss_d']
    web = box(sx0, sx1, -P['steg_b'] / 2, P['steg_b'] / 2, fz0, P['steg_z'])
    foot = box(sx0, -P['fuss_x'], -P['fuss_b'] / 2, P['fuss_b'] / 2, fz0, P['fuss_z'])
    m = web.fuse(foot)
    for y in (-P['schr_y'], P['schr_y']):
        m = m.cut(hole_x(sx0 - 1, sx1 + 1, y, P['schr_z'], P['bohrung']))
        m = m.cut(hole_z(-P['chassis_schr_x'], y, fz0 - 1, P['fuss_z'] + 1, P['bohrung']))
        m = m.cut(hole_z(-P['chassis_schr_x'], y, fz0 - 1, fz0 + 1.2, P['senk_d']))   # screw head from below
    r = P['kugel_d'] / 2                                              # U-notch open to the back: caster ball
    m = m.cut(hole_z(-P['chassis_schr_x'], 0, fz0 - 1, P['fuss_z'] + 1, P['kugel_d']))
    return m.cut(box(-P['chassis_schr_x'], -P['fuss_x'] + 1, -r, r, fz0 - 1, P['fuss_z'] + 1))


def wedge():
    """Side profile in XZ, extruded over the width."""
    x0, x1 = -P['keil_x'], -P['steg_x'] - P['steg_d']
    z0 = P['boden']
    pts = [V(x0, 0, z0), V(x1, 0, z0), V(x1, 0, P['keil_z']), V(x0, 0, z0 + P['spitze']), V(x0, 0, z0)]
    face = Part.Face(Part.makePolygon(pts))
    w = face.extrude(V(0, P['breite'], 0))
    w.translate(V(0, -P['breite'] / 2, 0))
    return w


def keil():
    return mount().fuse(wedge()).removeSplitter()


def keil_ballast():
    k = keil()
    for s in (-1, 1):
        y0, y1 = sorted((s * P['bal_y1'], s * P['bal_y2']))
        k = k.cut(box(-P['bal_x2'], -P['bal_x1'], y0, y1, P['boden'] - 1, P['boden'] + P['bal_h']))
    return k


def pflug():
    """Two vertical walls forming a V, tip in the middle."""
    tip = V(-P['keil_x'], 0, P['boden'])
    m = mount()
    for s in (-1, 1):
        back = V(-P['steg_x'] - P['steg_d'], s * P['breite'] / 2, P['boden'])
        d = back.sub(tip)
        n = V(-d.y, d.x, 0).normalize().multiply(P['pflug_d'] / 2)
        pts = [tip.add(n), back.add(n), back.sub(n), tip.sub(n), tip.add(n)]
        wall = Part.Face(Part.makePolygon(pts)).extrude(V(0, 0, P['pflug_h']))
        m = m.fuse(wall)
    x1 = -P['steg_x'] - P['steg_d']                                   # back bar joins the walls to the web
    m = m.fuse(box(x1 - P['pflug_d'], x1, -P['breite'] / 2, P['breite'] / 2, P['boden'], P['boden'] + P['pflug_h']))
    return m.removeSplitter()


def rammbock():
    x1 = -P['steg_x'] - P['steg_d']
    return mount().fuse(box(x1 - 5, x1, -P['breite'] / 2, P['breite'] / 2, 3, 38)).removeSplitter()


def main():
    doc = App.newDocument('sumo_mods')
    os.makedirs(os.path.join(OUT, 'stl'), exist_ok=True)
    for name, fn in (('keil', keil), ('keil_ballast', keil_ballast), ('pflug', pflug), ('rammbock', rammbock)):
        shape = fn()
        assert shape.isValid() and len(shape.Solids) == 1, name
        obj = doc.addObject('Part::Feature', name)
        obj.Shape = shape
        mesh = MeshPart.meshFromShape(Shape=shape, LinearDeflection=0.05, AngularDeflection=0.2)
        mesh.write(os.path.join(OUT, 'stl', name + '.stl'))
        print('%-13s %6.1f cm3  bbox X %.0f..%.0f  Y %.0f..%.0f  Z %.1f..%.0f' % (
            name, shape.Volume / 1000, shape.BoundBox.XMin, shape.BoundBox.XMax,
            shape.BoundBox.YMin, shape.BoundBox.YMax, shape.BoundBox.ZMin, shape.BoundBox.ZMax))
    doc.recompute()
    doc.saveAs(os.path.join(OUT, 'sumo_mods.FCStd'))


if not globals().get('_SUMO_MODS_DONE'):   # freecadcmd may run the file twice
    _SUMO_MODS_DONE = True
    main()
