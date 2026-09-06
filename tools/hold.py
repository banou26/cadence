#!/usr/bin/env python3
"""Measure each foreground track's hold space and write hold.npz next to the mosaic.

    ./py tools/hold.py <shot-dir> <mosaic-dir>

For every foreground track: does the source carry its held drawings with the camera (world) or
leave them fixed on screen while the background slides under them (screen)? The measurement and
the numbers behind it live in cadence/hold.py. The output is a per-frame packed mask of the
screen-held pixels; convert.py pastes those at their source position and everything else
displaced by the camera, which is what the source itself does.

A track reported AMBIGUOUS (its minority side above a third of decisive votes) is a reason to
look before converting: the tool prints it loudly and still writes the majority verdict, so the
caller decides whether to refuse the shot rather than this tool guessing silently.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cadence.hold import measure, tighten        # noqa: E402
from cadence.shot import Shot                    # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('shot')
    ap.add_argument('mosaic')
    ap.add_argument('--motion', default='work/motion')
    args = ap.parse_args()

    shot = Shot(args.shot)
    z = np.load(os.path.join(args.mosaic, 'mosaic.npz'))
    sh = tuple(z['mask_shape'])
    masks = np.unpackbits(z['masks'], axis=-1)[..., :sh[2]].astype(bool)
    motion = json.load(open(os.path.join(args.motion, shot.tag, 'motion.json')))
    positions = np.array(motion['positions'][0])
    maes = [p[0]['mae'] for p in motion['per_pair'] if p[0]['mae'] == p[0]['mae']]
    noise = float(np.median(maes)) * 1.2533   # sigma_pair, as mosaic.py computes it

    def progress(t):
        if t % 20 == 0:
            print('\r  %d/%d' % (t, shot.n - 1), end='', file=sys.stderr, flush=True)

    screen, tracks = measure(shot, positions, masks, noise, progress)
    print(file=sys.stderr)

    for tr in tracks:
        if tr['pairs'] < 6:
            continue
        flag = '  AMBIGUOUS' if tr['ambiguous'] else ''
        print('track %d: frames %d-%d, area %dpx, screen %d world %d of %d pairs -> %s%s'
              % (tr['id'], tr['t0'], tr['t1'], tr['area'], tr['screen'], tr['world'],
                 tr['pairs'], tr['hold'].upper(), flag))

    # the paste mask: the drawing itself plus 2 px, without the mosaic mask's blur-and-GROW
    # overhang, which pasted as foreground is an aura of wrong-phase background (cadence/hold.py)
    paste = screen
    if screen.any():
        paste = tighten(shot, positions, tuple(int(v) for v in z['bounds']), z['donor'],
                        screen, noise, progress)
        print(file=sys.stderr)
        print('paste mask keeps %.1f %% of the screen-held area; the rest was overhang'
              % (100.0 * paste.sum() / max(int(screen.sum()), 1)))

    out = os.path.join(args.mosaic, 'hold.npz')
    np.savez_compressed(out, screen=np.packbits(screen, axis=-1),
                        paste=np.packbits(paste, axis=-1),
                        mask_shape=np.array(screen.shape),
                        report=np.array(json.dumps(tracks)))
    share = 100.0 * screen.any(axis=0).sum() / (screen.shape[1] * screen.shape[2])
    print('%s: screen-held pixels touch %.1f %% of the frame -> %s' % (shot.tag, share, out))


if __name__ == '__main__':
    main()
