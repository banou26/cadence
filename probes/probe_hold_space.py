#!/usr/bin/env python3
"""Which space does the SOURCE hold a drawing in between redraws: world or screen?

    ./py probes/probe_hold_space.py

convert.py carries every held drawing with the camera (world-hold). That is one of two holds the
source itself uses, and the wrong one jitters: for a drawing the source keeps screen-fixed, a
world-hold makes it drift with the background for up to a whole camera step and snap back at the
next source frame, a sawtooth at 24 Hz with the camera's per-frame travel as its amplitude.

The test, per foreground component per adjacent pair: masked highpass MAE of frame t against
frame t+1 under the two hypotheses, shift zero (screen) against shift by the solved camera step
(world), winner only when decisively lower (0.7x). A pair where both fail is a redraw; a pair
where the camera moved under half a pixel cannot distinguish and is skipped. Components chain
into tracks by screen overlap.

Measured 2026-08-27, and the two shots split exactly opposite ways:

  market-pan   every decisive track verdict WORLD (65+18+6+6+6 pairs, zero screen), in the
               cadence redraw x1 world x2: drawings on threes, carried by the camera between
               redraws. Small tracks' centroids move at the camera step exactly (-7.5 vs -7.5).
               convert.py's world-hold is CORRECT here.
  street-busy  the big foreground track (352k px, 17 percent of frame) SCREEN 113 decisive
               pairs against 4 world, while the camera pans -11.5 px per frame throughout.
               convert.py's world-hold would saw this region by 11.5 px at 24 Hz.

The control that makes the verdict trustworthy: the same test on the mask COMPLEMENT, which is
world-held by definition. market-pan background: world 93, nocam 23 (camera stopped), screen 0.
street-busy background: world 78, tied 21, screen 0. So on the very pairs where street-busy's
foreground reads screen, its background reads world: the rig separates the hypotheses within one
shot and the sign convention is confirmed twice over.

The many 'tied' pairs on street-busy are flat cel interiors: after highpass there is no texture
under the eroded mask, both hypotheses fit equally, and the verdict correctly comes from the
textured pairs. 'nocam' concentrates where the camera stands still, where the two holds render
identically and no verdict is needed.

Consequence for convert.py: hold space is a per-track property to measure, not a constant.
Displace a held drawing by the camera for world tracks and by nothing for screen tracks; refuse
the shot when a big track is ambiguous.
"""
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cadence.shot import Shot, highpass, warp        # noqa: E402

MIN_AREA = 1500      # px, component floor
ERODE = 7            # px kernel, keeps the measurement off the mixed cel edge
MIN_ERODED = 400
DECISIVE = 0.7       # winner must be below this share of the loser
MIN_CAM = 0.5        # px, below this the hypotheses are the same measurement
REDRAW_X = 3.0       # min MAE above this multiple of shot noise means a new drawing

SHOTS = [('market-pan', 'work/out/market-s', 0.83), ('street-busy', 'work/out/street-u', 1.51)]


def load_masks(mosaic_dir):
    z = np.load(os.path.join(mosaic_dir, 'mosaic.npz'))
    sh = tuple(z['mask_shape'])
    return np.unpackbits(z['masks'], axis=-1)[..., :sh[2]].astype(bool)


def components(mask):
    n, lab, stats, cent = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    return [(lab == i, cent[i], stats[i, cv2.CC_STAT_AREA])
            for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= MIN_AREA]


def verdict(hp0, hp1, hp1w, m, d, noise):
    mae_s = float(np.abs(hp0[m] - hp1[m]).mean())
    mae_w = float(np.abs(hp0[m] - hp1w[m]).mean())
    if min(mae_s, mae_w) > REDRAW_X * noise:
        return 'redraw'
    if np.hypot(*d) < MIN_CAM:
        return 'nocam'
    if mae_s < DECISIVE * mae_w:
        return 'screen'
    if mae_w < DECISIVE * mae_s:
        return 'world'
    return 'tied'


def run(tag, mosaic_dir, noise):
    shot = Shot(f'work/shots/{tag}')
    pos = np.array(json.load(open(f'work/motion/{tag}/motion.json'))['positions'][0])
    masks = load_masks(mosaic_dir)
    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ERODE, ERODE))
    bgkern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))

    tracks, prev, next_id = {}, [], 0
    bg_counts = {}
    hp1 = highpass(shot.y(0))
    for t in range(shot.n - 1):
        hp0, hp1 = hp1, highpass(shot.y(t + 1))
        d = pos[t + 1] - pos[t]
        hp1w = warp(hp1, -d[0], -d[1])

        # control: the mask complement is world-held by definition
        bg = ~cv2.dilate(masks[t].astype(np.uint8), bgkern).astype(bool)
        bg[:60] = bg[-60:] = False
        bg[:, :80] = bg[:, -80:] = False
        if bg.sum() >= 10000:
            v = verdict(hp0, hp1, hp1w, bg, d, noise)
            bg_counts[v] = bg_counts.get(v, 0) + 1

        comps1 = components(masks[t + 1])
        cur = []
        for m, cen, area in components(masks[t]):
            tid = next((pid for pm, pid in prev
                        if (m & pm).sum() > 0.3 * min(m.sum(), pm.sum())), None)
            if tid is None:
                tid, next_id = next_id, next_id + 1
                tracks[tid] = dict(verdicts=[], drift=[], area=[], t0=t, t1=t)
            tracks[tid]['t1'] = t + 1
            tracks[tid]['area'].append(area)
            cur.append((m, tid))

            em = cv2.erode(m.astype(np.uint8), kern).astype(bool)
            if em.sum() < MIN_ERODED:
                tracks[tid]['verdicts'].append('small')
                continue
            tracks[tid]['verdicts'].append(verdict(hp0, hp1, hp1w, em, d, noise))
            best = max(((int((m & m1).sum()), cen1) for m1, cen1, _ in comps1
                        if (m & m1).sum() > 0.3 * min(m.sum(), m1.sum())),
                       default=None, key=lambda x: x[0] if x else -1)
            if best:
                tracks[tid]['drift'].append((best[1][0] - cen[0], best[1][1] - cen[1],
                                             d[0], d[1]))
        prev = cur

    print(f'\n=== {tag} (masks: {mosaic_dir}, noise {noise} levels) ===')
    print('background control (must be world on every decisive panning pair):', bg_counts)
    for tid, tr in sorted(tracks.items(), key=lambda kv: -np.mean(kv[1]['area'])):
        v = tr['verdicts']
        if len(v) < 6:
            continue
        c = {k: n for k in ['screen', 'world', 'redraw', 'tied', 'nocam', 'small']
             if (n := v.count(k))}
        dr = np.array(tr['drift']) if tr['drift'] else None
        drift = ''
        if dr is not None and len(dr) > 3:
            drift = (f'  drift/pair px: drawing ({np.median(dr[:, 0]):+.1f},'
                     f'{np.median(dr[:, 1]):+.1f}) vs camera ({np.median(dr[:, 2]):+.1f},'
                     f'{np.median(dr[:, 3]):+.1f})')
        print(f'track {tid}: frames {tr["t0"]}-{tr["t1"]}, '
              f'area~{int(np.mean(tr["area"]))}px  {c}{drift}')


if __name__ == '__main__':
    for tag_, mdir_, noise_ in SHOTS:
        run(tag_, mdir_, noise_)
