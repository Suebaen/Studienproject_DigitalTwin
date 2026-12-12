#!/usr/bin/env python3
"""sumo_tournament.py - round robin between robot mods, matches in parallel headless sims.

Everybody fights everybody twice, once on each side (jetbot_1 / jetbot_2 start
positions are not perfectly equal in practice, so one leg alone is biased). A match is won by the first bot with --first-to round
wins (max --max-rounds rounds, then the one with more wins; equal = draw). Both bots drive
with the same net (models/sumo_net.onnx), so only the mechanics differ.

    python3 src/sumo_tournament.py                       # all mods, 5 matches at a time
    python3 src/sumo_tournament.py --jobs 3 --bots jetbot jetbot_mod_keil jetbot_mod_keil_ballast

Needs a sourced workspace (ros2 launch jetbot_digitaltwin ...). Each parallel match gets
its own ROS_DOMAIN_ID and IGN_PARTITION, so it can run next to a normal sim.
"""
import argparse
import itertools
import os
import re
import signal
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

BOTS = ['jetbot', 'jetbot_mod_rammbock', 'jetbot_mod_keil', 'jetbot_mod_pflug',
        'jetbot_mod_keil_ballast', 'jetbot_mod_ballast']


def stop(p):
    for sig, wait in ((signal.SIGINT, 15), (signal.SIGKILL, 5)):
        try:
            os.killpg(p.pid, sig)
            p.wait(wait)
            return
        except ProcessLookupError:
            return
        except subprocess.TimeoutExpired:
            pass


def play(slot, b1, b2, a, logdir):
    env = dict(os.environ, ROS_DOMAIN_ID=str(80 + slot), IGN_PARTITION='tour%d' % slot,
               GZ_PARTITION='tour%d' % slot)
    log = os.path.join(logdir, '%s__%s' % (b1, b2))
    for attempt in range(4):                     # a sim can come up broken under load (referee start check)
        sim = subprocess.Popen(['ros2', 'launch', 'jetbot_digitaltwin', 'sumo.launch.py', 'gui:=false',
                                'drivers:=true', 'bot1:=' + b1, 'bot2:=' + b2],
                               env=env, stdout=open(log + '.sim', 'w'), stderr=subprocess.STDOUT,
                               start_new_session=True)
        try:
            time.sleep(20)                       # Gazebo + bridge + nets loaded
            out = subprocess.run(['ros2', 'run', 'jetbot_digitaltwin', 'sumo_referee.py', '--ros-args',
                                  '-p', 'rounds:=%d' % a.max_rounds, '-p', 'first_to:=%d' % a.first_to,
                                  '-p', 'seed:=%d' % (slot * 100 + attempt), '-p', 'use_sim_time:=true'],
                                 env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                 universal_newlines=True, timeout=a.max_rounds * 120).stdout
        except subprocess.TimeoutExpired:
            out = ''
        finally:
            stop(sim)
        open(log + '.ref', 'w').write(out)
        m = re.search(r"^FINAL \{'jetbot_1': (\d+), 'jetbot_2': (\d+), 'draw': (\d+)\}", out, re.M)
        if m:
            return b1, b2, [int(v) for v in m.groups()]
        print('  %s vs %s: no result (attempt %d), see %s.ref' % (b1, b2, attempt + 1, log), flush=True)
    return b1, b2, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bots', nargs='+', default=BOTS)
    ap.add_argument('--jobs', type=int, default=5)
    ap.add_argument('--first-to', type=int, default=3)
    ap.add_argument('--max-rounds', type=int, default=9)
    ap.add_argument('--one-leg', action='store_true', help='each pair only once (half the time, side bias)')
    a = ap.parse_args()
    logdir = tempfile.mkdtemp(prefix='sumo_tournament_')
    pairs = list(itertools.combinations(a.bots, 2) if a.one_leg else itertools.permutations(a.bots, 2))
    print('%d bots, %d matches, %d in parallel, logs in %s' % (len(a.bots), len(pairs), a.jobs, logdir), flush=True)

    free = list(range(a.jobs))
    table = {b: dict(pts=0, w=0, d=0, l=0, rw=0, rl=0) for b in a.bots}
    results = []

    def job(pair):
        slot = free.pop()
        try:
            return play(slot, pair[0], pair[1], a, logdir)
        finally:
            free.append(slot)

    with ThreadPoolExecutor(a.jobs) as ex:
        for b1, b2, res in ex.map(job, pairs):
            if res is None:
                continue
            w1, w2, dr = res
            results.append((b1, b2, w1, w2, dr))
            for me, other, mine, theirs in ((b1, b2, w1, w2), (b2, b1, w2, w1)):
                t = table[me]
                t['rw'] += mine
                t['rl'] += theirs
                k = 'w' if mine > theirs else 'l' if mine < theirs else 'd'
                t[k] += 1
                t['pts'] += {'w': 3, 'd': 1, 'l': 0}[k]
            print('  %-24s %d : %d  %-24s (draws %d)' % (b1, w1, w2, b2, dr), flush=True)

    print('\nStandings (3 points per match won, 1 per draw):')
    side = [sum(r[2] for r in results), sum(r[3] for r in results)]
    print('side check: rounds won as jetbot_1 %d, as jetbot_2 %d' % tuple(side))
    print('%-26s %4s %3s %3s %3s  %s' % ('bot', 'pts', 'W', 'D', 'L', 'rounds won:lost'))
    for b, t in sorted(table.items(), key=lambda kv: (-kv[1]['pts'], kv[1]['rl'] - kv[1]['rw'])):
        print('%-26s %4d %3d %3d %3d  %d:%d' % (b, t['pts'], t['w'], t['d'], t['l'], t['rw'], t['rl']))


if __name__ == '__main__':
    main()
