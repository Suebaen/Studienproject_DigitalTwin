#!/usr/bin/env python3
"""Generate JetBot variants from models/jetbot:

  jetbot_<name>      armored opponents (what other teams might build), no camera.
                     Random opponents for src/sumo_dataset_collector.py: 4 hand-made
                     + N_RANDOM procedural ones (random shells/blades/masts/colours), so the
                     net learns "a robot" and not 4 specific looks.
  jetbot_mod_<name>  our own CAD mods (cad/sumo_mods.py), WITH camera, for the
                     mod tournament (sumo.launch.py bot1:=jetbot_mod_keil_ballast).

    python3 gazebo/make_variants.py      # rewrites gazebo/models/jetbot_*/

Boxes are in the base_link frame: +x forward, z = 0 is 4.5 cm above ground
(ground = -0.045), chassis front face at x = 0.067.
"""
import math
import os
import random
import re

HERE = os.path.dirname(os.path.abspath(__file__))
G = -0.045            # ground in base_link frame
FRONT = 0.067         # chassis front face
PLA_MU = 0.3          # PLA on PLA / on the ring mat, roughly

# wedge like cad/sumo_mods.py: tip 78 mm ahead of the mount plate, 1 mm above ground,
# 38 mm high at the plate (same numbers as the team's Manta shovel)
KEIL = ('%.4f 0 %.4f 0 0.458 0' % (FRONT + 0.003 + 0.0375, G + 0.0025 + 0.0185), '0.0836 0.130 0.003')  # +1.5 mm: half plate

VARIANTS = {
    # ---- opponents (other teams) ----
    'wedge': dict(rgb='1.0 0.45 0.0', boxes=[                           # manta-like front blade
        ('0.085 0 -0.022 0 0.55 0', '0.004 0.16 0.06'),
        ('0.03 0.078 -0.01 0 0 0', '0.13 0.004 0.05'),
        ('0.03 -0.078 -0.01 0 0 0', '0.13 0.004 0.05')]),
    'armor': dict(rgb='0.8 0.05 0.05', boxes=[                          # samurai-like shell
        ('0 0 0.065 0 0 0', '0.17 0.16 0.004'),
        ('0 0.078 0.02 0 0 0', '0.17 0.004 0.09'),
        ('0 -0.078 0.02 0 0 0', '0.17 0.004 0.09'),
        ('0.085 0 0.03 0 0 0', '0.004 0.16 0.07')]),
    'skirt': dict(rgb='0.1 0.3 0.9', boxes=[                            # low plates all around
        ('0.085 0 -0.02 0 0 0', '0.004 0.16 0.04'),
        ('-0.085 0 -0.02 0 0 0', '0.004 0.16 0.04'),
        ('0 0.08 -0.02 0 0 0', '0.17 0.004 0.04'),
        ('0 -0.08 -0.02 0 0 0', '0.17 0.004 0.04')]),
    'mast': dict(rgb='0.1 0.7 0.2', boxes=[                             # flat top + flag
        ('0 0 0.055 0 0 0', '0.15 0.12 0.004'),
        ('-0.04 0 0.15 0 0 0', '0.008 0.008 0.19'),
        ('-0.01 0 0.22 0 0 0', '0.06 0.002 0.04')]),

    # ---- our mods (see cad/sumo_mods.py), with camera ----
    'mod_rammbock': dict(rgb='0.05 0.05 0.05', camera=True, mu=PLA_MU,     # flat bumper (team's Rammbock idea)
                         boxes=[('%.4f 0 %.4f 0 0 0' % (FRONT + 0.005, G + 0.003 + 0.0175), '0.004 0.14 0.035')],
                         mass=('%.4f 0 %.4f' % (FRONT + 0.005, G + 0.02), 0.03)),
    'mod_keil': dict(rgb='0.05 0.05 0.05', camera=True, mu=PLA_MU,         # low wedge, slides under
                     boxes=[KEIL], mass=('%.4f 0 %.4f' % (FRONT + 0.03, G + 0.012), 0.06)),
    'mod_pflug': dict(rgb='0.05 0.05 0.05', camera=True, mu=PLA_MU,        # V-plow, turns the opponent away
                      boxes=[('%.4f 0.0325 %.4f 0 0 -0.714' % (FRONT + 0.04, G + 0.001 + 0.0175), '0.099 0.003 0.035'),
                             ('%.4f -0.0325 %.4f 0 0 0.714' % (FRONT + 0.04, G + 0.001 + 0.0175), '0.099 0.003 0.035')],
                      mass=('%.4f 0 %.4f' % (FRONT + 0.03, G + 0.018), 0.05)),
    'mod_ballast': dict(rgb='0.05 0.05 0.05', camera=True, boxes=[],      # control: 150 g, no wedge
                        mass=('%.4f 0 %.4f' % (FRONT + 0.02, G + 0.010), 0.15)),
    'mod_keil_ballast': dict(rgb='0.05 0.05 0.05', camera=True, mu=PLA_MU,  # wedge + 150 g steel in front of the axle
                             boxes=[KEIL], mass=('%.4f 0 %.4f' % (FRONT + 0.02, G + 0.010), 0.06 + 0.15)),
}
for _g in (250, 320):     # more ballast in the same pockets (48 cm3: steel nuts ~220 g, lead shot ~320 g)
    VARIANTS['mod_keil_ballast%d' % _g] = dict(VARIANTS['mod_keil_ballast'], mass=('%.4f 0 %.4f' % (FRONT + 0.02, G + 0.010), 0.06 + _g / 1000.0))


# ---- the team's Manta (jetbot-ag/addons/manta), the opponent to beat ----
# Look: the original STLs (gazebo/models/manta_meshes). Physics: boxes along the contours
# (mesh-on-mesh contacts are unstable in Gazebo). CAD frame: mm, front = -X, Z = 0 ground;
# sim: x = -X/1000 - 0.005 (mount web X = -72 sits on the chassis front), z = Z/1000 + G.
MANTA_KG = 0.25        # 400 cm3 of PLA; ~250 g printed with walls + infill (solid would be ~500 g)
MANTA_PARTS = ('Schaufel', 'Panzer', 'Radhaus_Links', 'Radhaus_Rechts', 'Heckkeil')


def _cad(X, Z):
    return -X / 1000.0 - 0.005, Z / 1000.0 + G


def _plate(X1, Z1, X2, Z2, width):
    """Thin plate from CAD point (X1, Z1) to (X2, Z2), 3 mm thick."""
    (x1, z1), (x2, z2) = _cad(X1, Z1), _cad(X2, Z2)
    pitch = math.atan2(z2 - z1, x1 - x2)                  # +pitch = front end lower
    return ('%.4f 0 %.4f 0 %.4f 0' % ((x1 + x2) / 2, (z1 + z2) / 2 + 0.0015, pitch),
            '%.4f %.4f 0.003' % (math.hypot(x2 - x1, z2 - z1), width))


MANTA_BOXES = [
    _plate(-150, 1, -110, 12, 0.176),                       # shovel, flat lower part (concave blade)
    _plate(-110, 12, -75, 52, 0.170),                       # shovel, steep upper part
    ('%.4f 0.0865 %.4f 0 0 0' % (0.105, G + 0.024), '0.075 0.003 0.044'),    # shovel side cheeks
    ('%.4f -0.0865 %.4f 0 0 0' % (0.105, G + 0.024), '0.075 0.003 0.044'),
    _plate(100, 1, 75, 52, 0.126),                          # rear wedge
    ('%.4f 0.0705 %.4f 0 0 0' % (0.010, G + 0.0415), '0.114 0.003 0.077'),   # wheel arches
    ('%.4f -0.0705 %.4f 0 0 0' % (0.010, G + 0.0415), '0.114 0.003 0.077'),
    ('%.4f 0 %.4f 0 0 0' % (-0.005, G + 0.0835), '0.154 0.100 0.087'),      # armour roof
]
MANTA_MASS = ('%.4f 0 %.4f' % (0.040, G + 0.036), MANTA_KG)  # volume-weighted centroid of the parts
for _n, _rgb, _cam in (('manta_b', '0.05 0.05 0.05', False), ('manta_w', '0.92 0.92 0.92', False),
                       ('mod_manta', '0.92 0.92 0.92', True)):
    VARIANTS[_n] = dict(rgb=_rgb, camera=_cam, mu=PLA_MU, boxes=MANTA_BOXES, hide_boxes=True,
                        meshes=MANTA_PARTS, mass=MANTA_MASS)

N_RANDOM = 16


def random_variant(seed):
    """Random armour: a few plates/shells/blades/masts in one or two random colours."""
    r = random.Random(seed)

    def colour():                                                # PLA on the competition bots is mostly black or white
        k = r.random()
        if k < 0.45:
            g = r.uniform(0.02, 0.12)
            return '%.2f %.2f %.2f' % (g, g, g)
        if k < 0.75:
            g = r.uniform(0.8, 1.0)
            return '%.2f %.2f %.2f' % (g, g, g)
        if k < 0.85:
            g = r.uniform(0.3, 0.6)
            return '%.2f %.2f %.2f' % (g, g, g)
        h, sat, val = r.random(), r.uniform(0.5, 1), r.uniform(0.4, 1)
        rgb = [val * (1 - sat * max(0, min(1, abs((h * 6 + k) % 6 - 3) - 1))) for k in (0, 4, 2)]
        return '%.2f %.2f %.2f' % tuple(rgb)
    boxes = []
    parts = r.sample(['top', 'sides', 'blade', 'front', 'rear', 'mast', 'box', 'skirt'], r.randint(2, 4))
    for part in parts:
        if part == 'top':
            boxes.append(('%.3f 0 %.3f 0 0 0' % (r.uniform(-0.02, 0.02), r.uniform(0.05, 0.08)),
                          '%.3f %.3f 0.004' % (r.uniform(0.12, 0.19), r.uniform(0.10, 0.17))))
        elif part == 'sides':
            y, h = r.uniform(0.06, 0.085), r.uniform(0.03, 0.09)
            for sy in (-1, 1):
                boxes.append(('0 %.3f %.3f 0 0 0' % (sy * y, -0.04 + h / 2 + 0.005), '%.3f 0.004 %.3f' % (r.uniform(0.12, 0.18), h)))
        elif part == 'blade':
            boxes.append(('%.3f 0 -0.022 0 %.2f 0' % (r.uniform(0.08, 0.1), r.uniform(0.3, 0.9)),
                          '0.004 %.3f %.3f' % (r.uniform(0.12, 0.18), r.uniform(0.04, 0.07))))
        elif part in ('front', 'rear'):
            sx = 1 if part == 'front' else -1
            boxes.append(('%.3f 0 %.3f 0 0 0' % (sx * r.uniform(0.075, 0.09), r.uniform(-0.02, 0.03)),
                          '0.004 %.3f %.3f' % (r.uniform(0.1, 0.17), r.uniform(0.03, 0.08))))
        elif part == 'mast':
            h = r.uniform(0.08, 0.2)
            boxes.append(('%.3f %.3f %.3f 0 0 0' % (r.uniform(-0.05, 0.03), r.uniform(-0.04, 0.04), 0.04 + h / 2),
                          '0.008 0.008 %.3f' % h))
        elif part == 'box':
            sz = r.uniform(0.05, 0.09)
            boxes.append(('%.3f 0 %.3f 0 0 %.2f' % (r.uniform(-0.03, 0.02), 0.03 + sz / 2, r.uniform(0, math.pi)),
                          '%.3f %.3f %.3f' % (r.uniform(0.06, 0.12), r.uniform(0.06, 0.12), sz)))
        else:                                                    # skirt
            boxes.append(('0 0 -0.02 0 0 0', '%.3f %.3f 0.04' % (r.uniform(0.15, 0.19), r.uniform(0.14, 0.17))))
    return dict(rgb=colour(), boxes=boxes)


for _i in range(N_RANDOM):
    VARIANTS['rand%d' % _i] = random_variant(_i)

# our own mods as opponents too (other teams will build wedges), in black and in white
for _m in ('rammbock', 'keil', 'pflug'):
    for _c, _rgb in (('b', '0.05 0.05 0.05'), ('w', '0.92 0.92 0.92')):
        VARIANTS['%s_%s' % (_m, _c)] = dict(VARIANTS['mod_' + _m], rgb=_rgb, camera=False)


def update_world_garage():
    """Write one <include> per opponent variant into the garage block of the world file."""
    path = os.path.join(HERE, 'worlds', 'jetbot_labor.sdf')
    text = open(path).read()
    names = [n for n, v in VARIANTS.items() if not v.get('camera')]
    inc = ''.join('    <include>\n      <uri>model://jetbot_%s</uri>\n      <name>opp_%s</name>\n'
                  '      <pose>%.2f %.2f -1.99 0 0 0</pose>\n    </include>\n'
                  % (n, n, -5.0 + 0.45 * (i % 9), -3.6 + 0.4 * (i // 9)) for i, n in enumerate(names))
    new = re.sub(r'(    <!-- garage begin -->\n).*?(    <!-- garage end -->)', lambda m: m.group(1) + inc + m.group(2),
                 text, flags=re.S)
    assert new != text or inc in text, 'garage markers missing in world file'
    open(path, 'w').write(new)


def boxes_xml(v):
    rgb = v['rgb']
    surf = ('<surface><friction><ode><mu>%s</mu><mu2>%s</mu2></ode></friction></surface>' % (v['mu'], v['mu'])
            if v.get('mu') else '')
    out = []
    for i, (pose, size) in enumerate(v['boxes']):
        geo = '<geometry><box><size>%s</size></box></geometry>' % size
        out.append('      <collision name="addon_%d_collision"><pose>%s</pose>%s%s</collision>\n' % (i, pose, geo, surf))
        if not v.get('hide_boxes'):
            out.append('      <visual name="addon_%d"><pose>%s</pose>%s\n'
                       '        <material><ambient>%s 1</ambient><diffuse>%s 1</diffuse></material>\n'
                       '      </visual>\n' % (i, pose, geo, rgb, rgb))
    for part in v.get('meshes', ()):                    # CAD meshes: mm, front = -X -> scale + turn 180 deg
        out.append('      <visual name="mesh_%s"><pose>-0.005 0 %.3f 0 0 3.14159265</pose>\n'
                   '        <geometry><mesh><uri>model://manta_meshes/manta_%s.stl</uri><scale>0.001 0.001 0.001</scale></mesh></geometry>\n'
                   '        <material><ambient>%s 1</ambient><diffuse>%s 1</diffuse></material>\n'
                   '      </visual>\n' % (part, G, part, rgb, rgb))
    return ''.join(out)


def mass_xml(v):
    """Extra mass (printed part + ballast) as a fixed link, so the centre of mass moves."""
    if not v.get('mass'):
        return ''
    xyz, m = v['mass']
    x, y, z = (float(q) for q in xyz.split())
    return ('    <link name="mod_mass">\n'
            '      <pose>%.4f %.4f %.4f 0 0 0</pose>\n'                 # model frame: base_link is 4.5 cm up
            '      <inertial><mass>%s</mass><inertia><ixx>1e-5</ixx><iyy>1e-5</iyy><izz>1e-5</izz>'
            '<ixy>0</ixy><ixz>0</ixz><iyz>0</iyz></inertia></inertial>\n'
            '    </link>\n'
            '    <joint name="mod_mass_joint" type="fixed"><parent>base_link</parent><child>mod_mass</child></joint>\n'
            % (x, y, z + 0.045, m))


def main():
    full = open(os.path.join(HERE, 'models', 'jetbot', 'model.sdf')).read()
    a, b = full.index('      <sensor name="camera"'), full.index('</sensor>') + len('</sensor>\n')
    nocam = full[:a] + full[b:]                      # opponents need no camera
    for name, v in VARIANTS.items():
        base = full if v.get('camera') else nocam
        end = base.index('    </link>')              # first </link> = base_link
        sdf = base[:end] + boxes_xml(v) + base[end:]
        last = sdf.rindex('  </model>')
        sdf = sdf[:last] + mass_xml(v) + sdf[last:]
        sdf = sdf.replace('<model name="jetbot">', '<model name="jetbot_%s">' % name, 1)
        d = os.path.join(HERE, 'models', 'jetbot_' + name)
        os.makedirs(d, exist_ok=True)
        open(os.path.join(d, 'model.sdf'), 'w').write(sdf)
        open(os.path.join(d, 'model.config'), 'w').write(
            '<?xml version="1.0"?>\n<model>\n  <name>JetBot %s</name>\n  <version>1.0</version>\n'
            '  <sdf version="1.8">model.sdf</sdf>\n  <description>Generated by make_variants.py'
            '</description>\n</model>\n' % name)
        print('wrote', d)
    update_world_garage()


if __name__ == '__main__':
    main()
