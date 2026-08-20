#!/usr/bin/env python3
"""Milestone 1: solve where every background plane of a shot is, in every frame, and prove it.

    ./py tools/motion.py <shot-dir> [--out work/motion]

Produces, per shot:
    motion.json    plane velocities, per pair readings, solved positions, gate C rows
    labels.mp4     which plane owns each pixel over time, in false colour, with unexplained
                   pixels left black: that black region is the moving character evidence and the
                   first thing worth looking at
    offsets.png    the solved cumulative position of every plane across the shot

And prints gate C: the disagreement between the solved chain and INDEPENDENT direct measurements
taken 8, 16 and 32 frames apart. Passing is under 0.25 px. This gate exists because a registration
that is quietly wrong reports healthy per pair residuals the whole way, and the only thing that
contradicts it is a measurement that never saw the chain.
"""
import argparse
import json
import os
import subprocess
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cadence.shot import Shot                                    # noqa: E402
from cadence.planes import discover                              # noqa: E402
from cadence.velocity import track                               # noqa: E402
from cadence.solve import solve_positions, direct_offset, gate_chain_vs_direct  # noqa: E402

PLANE_COLOURS = [(80, 200, 90), (240, 160, 60), (90, 120, 250), (200, 90, 220),
                 (60, 220, 230), (170, 170, 170)]


def draw_offsets(positions, path, tag):
    n = len(positions[0])
    w, h = max(900, n * 6), 460
    img = np.full((h, w, 3), 24, np.uint8)
    allv = np.concatenate([p[:, 0] for p in positions] + [p[:, 1] for p in positions])
    lo, hi = float(allv.min()), float(allv.max())
    span = max(hi - lo, 1.0)

    def yy(v):
        return int(h - 40 - (v - lo) / span * (h - 80))
    cv2.line(img, (40, yy(0)), (w - 10, yy(0)), (70, 70, 70), 1)
    for k, pos in enumerate(positions):
        col = PLANE_COLOURS[k % len(PLANE_COLOURS)]
        for axis, style in ((0, 2), (1, 1)):
            pts = [(int(40 + i * (w - 60) / max(n - 1, 1)), yy(pos[i, axis])) for i in range(n)]
            for a, b in zip(pts[:-1], pts[1:]):
                cv2.line(img, a, b, col, style, cv2.LINE_AA)
    cv2.putText(img, '%s: cumulative plane offset, px (thick x, thin y)' % tag, (40, 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230), 1, cv2.LINE_AA)
    cv2.putText(img, '%.0f' % hi, (4, yy(hi) + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                (180, 180, 180), 1)
    cv2.putText(img, '%.0f' % lo, (4, yy(lo) + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                (180, 180, 180), 1)
    cv2.imwrite(path, img)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('shot')
    ap.add_argument('--out', default='work/motion')
    ap.add_argument('--no-video', action='store_true')
    args = ap.parse_args()

    t_start = time.time()
    shot = Shot(args.shot)
    out = os.path.join(args.out, shot.tag)
    os.makedirs(out, exist_ok=True)

    disc = discover(shot)
    seed = disc['per_time'][len(disc['per_time']) // 2]['modes']
    if not seed:
        seed = next((p['modes'] for p in disc['per_time'] if p['modes']), [])
    k = max(1, min(disc['k'], len(seed))) if seed else 0

    # Admission. A shot this method cannot model has to be refused by name, not registered badly:
    # a wrong plate is worse than no plate, and the whole project rests on the plate.
    refuse = None
    if k == 0 or disc['usable_tiles'] < 6:
        refuse = ('no matchable background structure (%d usable tiles of 32). A defocused or '
                  'near featureless background carries no evidence to register against.'
                  % disc['usable_tiles'])
    elif disc['zoom_px'] > 1.0:
        refuse = ('the camera changes scale (%.2f px per frame of corner motion, scale %.5f). '
                  'Every plane here is modelled as pure translation, which was measured to be '
                  'exact for pans, and a zoom is outside that model.'
                  % (disc['zoom_px'], disc['scale']))
    if refuse:
        print('%s: REFUSED. %s' % (shot.tag, refuse))
        print('  coarse speed %.1f px/frame, usable tiles %d, zoom %.2f px/frame'
              % (disc['speed'], disc['usable_tiles'], disc['zoom_px']))
        json.dump(dict(tag=shot.tag, planes=[], refused=refuse,
                       discovery=dict(k=disc['k'], speed=disc['speed'], zoom_px=disc['zoom_px'],
                                      scale=disc['scale'], usable_tiles=disc['usable_tiles'])),
                  open(os.path.join(out, 'motion.json'), 'w'), indent=1)
        return
    seed = seed[:k]

    anchor_t = set()
    for lag in (8, 16, 32, 64):
        if shot.n > lag + 1:
            anchor_t.update(int(t) for t in np.linspace(0, shot.n - 1 - lag, 6).round())
    # gate C restricts its wide check to one plane's own pixels, so it needs a label map at the
    # frames it checks. Those are chosen independently of the anchor frames above, and when the
    # two sets did not line up the gate silently ran unmasked and scored a moving cart against a
    # static camera's chain, reporting 68 px on a shot whose registration was correct.
    for lag in (8, 16, 32):
        if shot.n > lag + 1:
            anchor_t.update(int(t) for t in np.linspace(0, shot.n - 1 - lag, 5).round())

    frames_dir = os.path.join(out, '_labels')
    if not args.no_video:
        os.makedirs(frames_dir, exist_ok=True)
        for f in os.listdir(frames_dir):
            os.remove(os.path.join(frames_dir, f))

    lab_path = os.path.join(out, 'labels.i8')
    lab_mm = np.memmap(lab_path, np.int8, 'w+', shape=(shot.n - 1, shot.h, shot.w))

    def progress(t, label, vals):
        # Persist the plane label for every pair. Where the label is -1 no background plane
        # explains that pixel, which is precisely the moving object evidence the plate needs:
        # in a pan, anything not travelling with the painting is not the painting.
        lab_mm[t] = label
        if not args.no_video:
            vis = np.zeros((shot.h, shot.w, 3), np.uint8)
            for i in range(k):
                vis[label == i] = PLANE_COLOURS[i % len(PLANE_COLOURS)]
            vis = cv2.resize(vis, (960, 540), interpolation=cv2.INTER_NEAREST)
            txt = '  '.join('p%d %.2f%s' % (i, v['vx'], '!' if v['gap'] else '')
                            for i, v in enumerate(vals))
            cv2.putText(vis, 'f%04d  %s' % (t, txt), (10, 24), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.imwrite(os.path.join(frames_dir, 'l%05d.png' % t), vis)
        if t % 20 == 0:
            print('\r  pair %d/%d' % (t, shot.n - 1), end='', file=sys.stderr, flush=True)

    per_pair, labels = track(shot, seed, keep=anchor_t, progress=progress)
    lab_mm.flush()
    del lab_mm
    print(file=sys.stderr)

    positions, gates, plane_info = [], [], []
    for pi in range(k):
        steps = np.array([[p[pi]['vx'], p[pi]['vy']] for p in per_pair], np.float64)
        weights = np.array([0.0 if p[pi]['gap'] else p[pi]['support'] for p in per_pair])
        rough = solve_positions(steps, np.where(weights > 0, weights, 0.0), n=shot.n)

        anchors = []
        for lag in (8, 16, 32, 64):
            if shot.n <= lag + 1:
                continue
            for t in np.linspace(0, shot.n - 1 - lag, 6).round().astype(int):
                t = int(t)
                m = labels.get(t)
                mask = (m == pi) if m is not None else None
                if mask is not None and mask.mean() < 0.02:
                    continue
                hint = rough[t + lag] - rough[t]
                d = direct_offset(shot, t, t + lag, hint, mask=mask)
                if d is None or d[2] < 0.30:
                    continue
                anchors.append((t, t + lag, d[0], d[1], float(d[2])))
        positions.append(solve_positions(steps, weights, anchors=anchors, n=shot.n))
        masks = {t: (m == pi) for t, m in labels.items()}
        verdict, worst, rows = gate_chain_vs_direct(shot, positions[-1], mask_at=masks)
        gates.append(verdict)
        plane_info.append(dict(
            index=pi, seed_vx=seed[pi]['vx'], seed_vy=seed[pi]['vy'],
            mean_support=float(np.mean([p[pi]['support'] for p in per_pair])),
            gaps=int(sum(1 for p in per_pair if p[pi]['gap'])),
            anchors=len(anchors), gate_c=float(worst), verdict=verdict,
            usable_rows=int(sum(1 for r in rows if r.get('verdict') == 'ok')),
            total_travel=float(np.hypot(*(positions[-1][-1] - positions[-1][0]))),
            gate_rows=rows))

    json.dump(dict(tag=shot.tag, frames=shot.n, k=k, labels='labels.i8',
                   height=shot.h, width=shot.w,
                   discovery=dict(k=disc['k'], baseline=disc['baseline'], speed=disc['speed'],
                                  zoom_px=disc['zoom_px'], usable_tiles=disc['usable_tiles']),
                   planes=plane_info,
                   positions=[p.tolist() for p in positions],
                   per_pair=[[dict(v) for v in p] for p in per_pair]),
              open(os.path.join(out, 'motion.json'), 'w'), indent=1)
    draw_offsets(positions, os.path.join(out, 'offsets.png'), shot.tag)

    if not args.no_video:
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-framerate', '24',
                        '-i', os.path.join(frames_dir, 'l%05d.png'),
                        '-c:v', 'libx264', '-crf', '18', '-pix_fmt', 'yuv420p',
                        os.path.join(out, 'labels.mp4')], check=True)
        for f in os.listdir(frames_dir):
            os.remove(os.path.join(frames_dir, f))
        os.rmdir(frames_dir)

    print('%s: %d frames, %d plane(s), %.0fs' % (shot.tag, shot.n, k, time.time() - t_start))
    for p in plane_info:
        print('  plane %d  v0 (%7.3f,%6.3f)  support %5.1f%%  gaps %3d  anchors %2d  '
              'travel %8.1f px  gate C %6.3f px on %2d checks  %s'
              % (p['index'], p['seed_vx'], p['seed_vy'], 100 * p['mean_support'], p['gaps'],
                 p['anchors'], p['total_travel'], p['gate_c'], p['usable_rows'], p['verdict']))
    print('  wrote %s' % out)


if __name__ == '__main__':
    main()
