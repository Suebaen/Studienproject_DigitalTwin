#!/usr/bin/env python3
"""Generate JetBot variants from models/jetbot:

  jetbot_<name>      armored opponents (what other teams might build), no camera.
                     Random opponents for src/sumo_dataset_collector.py.
  jetbot_mod_<name>  our own CAD mods (cad/sumo_mods.py), WITH camera, for the
                     mod tournament (sumo.launch.py bot1:=jetbot_mod_keil_ballast).

    python3 gazebo/make_variants.py      # rewrites gazebo/models/jetbot_*/

Boxes are in the base_link frame: +x forward, z = 0 is 4.5 cm above ground
(ground = -0.045), chassis front face at x = 0.067.
"""
import os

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
    'mod_keil_ballast': dict(rgb='0.05 0.05 0.05', camera=True, mu=PLA_MU,  # wedge + 150 g steel in front of the axle
                             boxes=[KEIL], mass=('%.4f 0 %.4f' % (FRONT + 0.02, G + 0.010), 0.06 + 0.15)),
}


def boxes_xml(v):
    rgb = v['rgb']
    surf = ('<surface><friction><ode><mu>%s</mu><mu2>%s</mu2></ode></friction></surface>' % (v['mu'], v['mu'])
            if v.get('mu') else '')
    out = []
    for i, (pose, size) in enumerate(v['boxes']):
        geo = '<geometry><box><size>%s</size></box></geometry>' % size
        out.append(
            '      <collision name="addon_%d_collision"><pose>%s</pose>%s%s</collision>\n'
            '      <visual name="addon_%d"><pose>%s</pose>%s\n'
            '        <material><ambient>%s 1</ambient><diffuse>%s 1</diffuse></material>\n'
            '      </visual>\n' % (i, pose, geo, surf, i, pose, geo, rgb, rgb))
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


if __name__ == '__main__':
    main()
