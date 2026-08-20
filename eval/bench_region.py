#!/usr/bin/env python3
"""The majority occlusion benchmark: a place the plate must recover, with real ground truth.

    ./py eval/bench_region.py <mosaic-out-dir> [--shot work/shots/street-busy]

WHY THIS EXISTS. In the battle shot there is a patch of snowy forest that bears cover in most of
the 93 frames that see it. A median over those observations IS the bears, so the reference the
foreground test judges against is a smear of bear, and frame 64, the one frame that shows the
real trees, is then the pixel that disagrees with the reference and gets masked as foreground.
The background is thereby thrown away and the region reported as never revealed. The owner spotted
it by scrubbing the video and finding the trees plainly visible.

Frame 64 shows that region unoccluded, so frame 64 IS the ground truth for it. Verified by eye on
a gridded crop: clean snowy forest from the top of the crop down to y 330, with only the bottom
left corner carrying a shoulder, which is why the region stops at 330.

WHAT PASSES. The mosaic must contain those trees. Coverage near 100 percent of the region, and
the recovered pixels within a couple of dB of frame 64. Reporting the region as never revealed
FAILS, and so does filling it with a bear, which scores far worse in PSNR while claiming full
coverage. Both failure modes have actually happened here, in that order.
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cadence.shot import Shot                    # noqa: E402
from cadence import mosaic as M                  # noqa: E402

TRUTH_FRAME = 64
FRAME_X, FRAME_Y, FRAME_W, FRAME_H = 208, 554, 254, 330      # verified clean by eye
BEAR = dict(x0=2450, x1=3000, y0=500, y1=900)                 # a genuinely covered region


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('out')
    ap.add_argument('--shot', default='work/shots/street-busy')
    args = ap.parse_args()

    z = np.load(os.path.join(args.out, 'mosaic.npz'))
    flags = z['flags']
    mx0, my0, mw, mh = z['bounds']
    pos = z['positions']
    mosaic = cv2.imread(os.path.join(args.out, 'mosaic.png'), cv2.IMREAD_UNCHANGED)
    shot = Shot(args.shot)

    X0 = int(round(FRAME_X - pos[TRUTH_FRAME, 0] - mx0))
    Y0 = int(round(FRAME_Y - pos[TRUTH_FRAME, 1] - my0))
    sec_flag = flags[Y0:Y0 + FRAME_H, X0:X0 + FRAME_W]
    sec_img = mosaic[Y0:Y0 + FRAME_H, X0:X0 + FRAME_W].astype(np.float32) / 65535.0
    truth = shot.bgr(TRUTH_FRAME)[FRAME_Y:FRAME_Y + FRAME_H,
                                  FRAME_X:FRAME_X + FRAME_W].astype(np.float32) / 65535.0

    known = sec_flag == M.KNOWN
    cover = 100.0 * known.mean()
    if known.any():
        mse = float(np.mean((sec_img[known] - truth[known]) ** 2))
        psnr = 99.0 if mse <= 1e-12 else float(10 * np.log10(1.0 / mse))
    else:
        psnr = float('nan')

    bear = flags[BEAR['y0']:BEAR['y1'], BEAR['x0']:BEAR['x1']]
    print('%s' % args.out)
    print('  MAJORITY OCCLUSION REGION (truth is frame %d)' % TRUTH_FRAME)
    print('    recovered      %6.2f %%   (must approach 100, was 55.9 when this was written)'
          % cover)
    print('    PSNR vs truth  %6.2f dB   (must be high AND coverage high; a bear scores low)'
          % psnr)
    verdict = 'PASS' if cover >= 90.0 and psnr >= 24.0 else 'FAIL'
    print('    verdict        %s' % verdict)
    print('  reference region that IS genuinely covered in every frame')
    print('    recovered      %6.2f %%   never revealed %6.2f %%'
          % (100.0 * (bear == M.KNOWN).mean(), 100.0 * (bear == M.STATIC).mean()))
    print('  whole mosaic')
    print('    recovered      %6.2f %%   thin %6.2f %%   never revealed %6.2f %%'
          % (100.0 * (flags == M.KNOWN).mean(), 100.0 * (flags == M.LOW_EVIDENCE).mean(),
             100.0 * (flags == M.STATIC).mean()))

    side = np.hstack([(mosaic[Y0:Y0 + FRAME_H, X0:X0 + FRAME_W] >> 8).astype(np.uint8),
                      (shot.bgr(TRUTH_FRAME)[FRAME_Y:FRAME_Y + FRAME_H,
                                             FRAME_X:FRAME_X + FRAME_W] >> 8).astype(np.uint8)])
    cv2.imwrite(os.path.join(args.out, 'bench_region.png'),
                cv2.resize(side, None, fx=1.6, fy=1.6, interpolation=cv2.INTER_NEAREST))
    print('  wrote %s (recovered | truth)' % os.path.join(args.out, 'bench_region.png'))
    json.dump(dict(cover=cover, psnr=psnr, verdict=verdict),
              open(os.path.join(args.out, 'bench_region.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
