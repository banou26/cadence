#!/usr/bin/env python3
"""Extract the whole background of a shot as one image.

    ./py tools/mosaic.py <shot-dir> <out-dir> [--motion work/motion] [--iters 3]

Writes:
    mosaic.png       the scene's background, the full extent the camera ever saw
    mosaic_flag.png  what each pixel is: recovered, thin evidence, or never revealed
    coverage.png     how many frames contributed an unobstructed view of each place
    marked.png       the mosaic with never revealed pixels called out in magenta

The flag image is the honest part. Recovered means real pixels from a frame where nothing was in
front. Never revealed means every frame that saw this place had something in front of it, which
happens whenever an object does not move relative to the painting, and no temporal method can do
better than say so.
"""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cadence.shot import Shot                      # noqa: E402
from cadence import mosaic as M                    # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('shot')
    ap.add_argument('out')
    ap.add_argument('--motion', default='work/motion')
    ap.add_argument('--iters', type=int, default=3)
    ap.add_argument('--force', action='store_true')
    args = ap.parse_args()

    t0 = time.time()
    shot = Shot(args.shot)
    mp = os.path.join(args.motion, shot.tag, 'motion.json')
    m = json.load(open(mp))
    if m.get('refused'):
        sys.exit('registration refused this shot: %s' % m['refused'])
    if len(m['planes']) != 1:
        sys.exit('%d background planes; one mosaic cannot hold paintings that move at different '
                 'rates' % len(m['planes']))
    pl = m['planes'][0]
    if pl['verdict'] != 'PASS' and not args.force:
        sys.exit('registration gate says %s at %.3f px; pass --force to look anyway'
                 % (pl['verdict'], pl['gate_c']))

    positions = np.array(m['positions'][0], np.float64)
    maes = [p[0]['mae'] for p in m['per_pair'] if p[0]['mae'] == p[0]['mae']]
    sigma_pair = float(np.median(maes)) * 1.2533

    def progress(what, i, total):
        print('  pass %d/%d: %s' % (i, total, what), flush=True)

    print('%s: %d frames, %.0f px of travel, noise %.2f luma levels'
          % (shot.tag, shot.n, pl['total_travel'], sigma_pair))
    r = M.build(shot, positions, sigma_pair, iters=args.iters, progress=progress)
    mx0, my0, mw, mh = r['bounds']
    img = M.render_mosaic(shot, positions, r['bounds'], r['donor'])

    os.makedirs(args.out, exist_ok=True)
    cv2.imwrite(os.path.join(args.out, 'mosaic.png'), img, [cv2.IMWRITE_PNG_COMPRESSION, 1])

    flag = r['flags']
    colour = np.zeros((mh, mw, 3), np.uint8)
    colour[flag == M.KNOWN] = (90, 190, 90)
    colour[flag == M.LOW_EVIDENCE] = (60, 190, 240)
    colour[flag == M.STATIC] = (200, 60, 200)
    cv2.imwrite(os.path.join(args.out, 'mosaic_flag.png'), colour,
                [cv2.IMWRITE_PNG_COMPRESSION, 1])

    cov = np.clip(r['count'], 0, 255).astype(np.uint8)
    cv2.imwrite(os.path.join(args.out, 'coverage.png'),
                cv2.applyColorMap(cov, cv2.COLORMAP_VIRIDIS))

    marked = img.copy()
    marked[flag != M.KNOWN] = (65535, 0, 65535)
    cv2.imwrite(os.path.join(args.out, 'marked.png'), marked,
                [cv2.IMWRITE_PNG_COMPRESSION, 1])

    np.savez_compressed(os.path.join(args.out, 'mosaic.npz'), donor=r['donor'], flags=flag,
                        bounds=np.array(r['bounds']), positions=positions,
                        masks=np.packbits(r['masks'], axis=-1), mask_shape=np.array(r['masks'].shape))
    tot = flag.size
    print('  mosaic %d x %d px (%.1f frames worth of painting)'
          % (mw, mh, mw * mh / (shot.w * shot.h)))
    print('  recovered %.2f%%   thin evidence %.2f%%   never revealed %.2f%%   outside %.2f%%'
          % (100 * (flag == M.KNOWN).mean(), 100 * (flag == M.LOW_EVIDENCE).mean(),
             100 * (flag == M.STATIC).mean(), 100 * (flag == M.UNKNOWN).mean()))
    print('  foreground found: %.2f%% of frame area on average' % (100 * r['masks'].mean()))
    print('  %.0fs -> %s' % (time.time() - t0, args.out))


if __name__ == '__main__':
    main()
