#!/usr/bin/env python3
"""Convert a shot from 24 to 60, smoothing the camera and holding the drawings.

    ./py tools/convert.py <shot-dir> <mosaic-dir> <out-dir> [--fps 60]

THE WHOLE POINT OF THE PROJECT, and it is two lines of idea:

  * the camera is continuous, so the background is resampled at the real output time;
  * the drawings are not, so each output frame carries the drawing from the input frame whose
    turn it is, moved only by the camera.

For output time tau the input frame is n = floor(tau * 24). The camera position at tau comes from
the solved path, interpolated between position[n] and position[n+1]. The background is drawn from
the plate at that position, and the characters of frame n are pasted on top, displaced by the
camera's movement since frame n and by nothing else. A character therefore travels smoothly across
the screen, because the camera moved, while its drawing changes only when the animator drew a new
one. That is exactly the thing anime does that ordinary frame interpolation destroys.

NO BLEND, ENFORCED THE SAME WAY AS EVERYWHERE ELSE. The background is not sampled out of a
rendered plate image, because two neighbouring plate pixels can come from different frames and
bilinear sampling would mix them. Instead each output pixel's own donor frame is resampled
directly at the offset that output time needs. Every output pixel is one source frame's pixel,
spatially resampled, and never a mixture of two.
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
from cadence.shot import Shot                    # noqa: E402
from cadence import mosaic as M                  # noqa: E402
from cadence.plate import sample_at              # noqa: E402

IN_FPS = 24000.0 / 1001.0


def render_at(shot, positions, bounds, donor, px, py, w, h, interp=cv2.INTER_CUBIC):
    """The plate as seen by a camera sitting at (px, py), one donor frame per pixel."""
    mx0, my0, mw, mh = bounds
    # Which mosaic pixel each output pixel wants. Output pixel p sits at painting coordinate
    # p - cam, and the donor array is indexed from (mx0, my0), so the index is p - cam - m0.
    # Getting the camera's sign backwards here left 53 percent of the output with no plate under
    # it, which looks exactly like a plate with no coverage rather than like a bug.
    ix0 = int(np.floor(-px - mx0))
    iy0 = int(np.floor(-py - my0))
    sub = np.full((h, w), -1, np.int32)
    sy0, sx0 = max(0, iy0), max(0, ix0)
    sy1, sx1 = min(mh, iy0 + h), min(mw, ix0 + w)
    if sy1 > sy0 and sx1 > sx0:
        sub[sy0 - iy0:sy1 - iy0, sx0 - ix0:sx1 - ix0] = donor[sy0:sy1, sx0:sx1]
    out = np.zeros((h, w, 3), np.uint16)
    known = np.zeros((h, w), bool)
    for g in np.unique(sub[sub >= 0]):
        sel = sub == g
        ys, xs = np.nonzero(sel)
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        ox = x0 - px + positions[g, 0]
        oy = y0 - py + positions[g, 1]
        patch = sample_at(shot.bgr(int(g)).astype(np.float32), ox, oy, x1 - x0, y1 - y0,
                          interp=interp, border=cv2.BORDER_REPLICATE)
        s = sel[y0:y1, x0:x1]
        out[y0:y1, x0:x1][s] = np.clip(patch[s] + 0.5, 0, 65535).astype(np.uint16)
        known[y0:y1, x0:x1] |= s
    return out, known


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('shot')
    ap.add_argument('mosaic')
    ap.add_argument('out')
    ap.add_argument('--fps', type=float, default=60.0)
    ap.add_argument('--limit', type=int, default=0, help='stop after this many output frames')
    ap.add_argument('--hold-only', action='store_true',
                    help='no camera smoothing, for an A/B against the source')
    args = ap.parse_args()

    t0 = time.time()
    shot = Shot(args.shot)
    z = np.load(os.path.join(args.mosaic, 'mosaic.npz'))
    donor = z['donor']
    bounds = tuple(int(v) for v in z['bounds'])
    positions = z['positions']
    sh = tuple(z['mask_shape'])
    masks = np.unpackbits(z['masks'], axis=-1)[..., :sh[2]].astype(bool)

    os.makedirs(args.out, exist_ok=True)
    for f in os.listdir(args.out):
        if f.endswith('.png'):
            os.remove(os.path.join(args.out, f))

    n_out = int(np.floor((shot.n - 1) * args.fps / IN_FPS))
    if args.limit:
        n_out = min(n_out, args.limit)
    hole_total = 0
    for k in range(n_out):
        tau = k / args.fps
        pos_t = tau * IN_FPS
        n = int(np.floor(pos_t))
        t = 0.0 if args.hold_only else pos_t - n
        n = min(n, shot.n - 2)
        cam = positions[n] + t * (positions[n + 1] - positions[n])

        bg, known = render_at(shot, positions, bounds, donor, cam[0], cam[1], shot.w, shot.h)

        # the drawings of frame n, carried by the camera and by nothing else
        d = cam - positions[n]
        fg = masks[n]
        src = shot.bgr(n).astype(np.float32)
        moved = sample_at(src, -d[0], -d[1], shot.w, shot.h, interp=cv2.INTER_CUBIC,
                          border=cv2.BORDER_REPLICATE)
        fgm = sample_at(fg.astype(np.float32), -d[0], -d[1], shot.w, shot.h,
                        interp=cv2.INTER_NEAREST) > 0.5
        out = bg.copy()
        out[fgm] = np.clip(moved[fgm] + 0.5, 0, 65535).astype(np.uint16)

        hole = ~known & ~fgm
        hole_total += int(hole.sum())
        cv2.imwrite(os.path.join(args.out, 'o%05d.png' % k), out,
                    [cv2.IMWRITE_PNG_COMPRESSION, 1])
        if k % 20 == 0:
            print('\r  %d/%d' % (k, n_out), end='', file=sys.stderr, flush=True)
    print(file=sys.stderr)

    mp4 = os.path.join(args.out, 'converted.mp4')
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-framerate', '%.4f' % args.fps,
                    '-i', os.path.join(args.out, 'o%05d.png'),
                    '-c:v', 'libx264', '-crf', '16', '-pix_fmt', 'yuv420p', mp4], check=True)
    print('%s: %d input frames -> %d output at %.0f fps' % (shot.tag, shot.n, n_out, args.fps))
    print('  uncovered background: %.3f %% of output pixels (plate holes not hidden by a drawing)'
          % (100.0 * hole_total / max(n_out * shot.w * shot.h, 1)))
    print('  %.0fs -> %s' % (time.time() - t0, mp4))


if __name__ == '__main__':
    main()
