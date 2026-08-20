#!/usr/bin/env python3
"""Score a background plate against pixels it was never shown.

    ./py eval/score_plate.py <occluded-dataset> <plates-dir> [--json out.json]

<occluded-dataset> is a directory made by eval/make_occluded.py: frames/ (what the builder was
fed), truth_mask/ (where we covered the picture) and occlusion.json naming the untouched source.

<plates-dir> is the builder's output, which must follow this contract:
    <plates-dir>/f%05d.png          16 bit background plate for that frame, full frame, in that
                                    frame's camera coordinates, same size as the input
    <plates-dir>/unknown/f%05d.png  8 bit, 255 where the builder claims NO real observation of
                                    that pixel exists anywhere in the shot
The unknown mask is not optional. A builder with no honest way to say "nothing ever saw this" is
a builder that will invent pixels, which this project forbids.

WHAT IS REPORTED, and why each number is here:
  recovered %      of the pixels we hid, how many the builder claims to have recovered from real
                   observations. In sweep mode this should approach 100. In static-bg mode the
                   truth is that nothing ever saw them, so the correct answer is near 0 and a
                   HIGH number is a failure: it means pixels were invented.
  PSNR             on recovered pixels only, against the original picture. The headline.
  edge PSNR        on the most detailed fifth of those pixels, by gradient. Misregistration by a
                   fraction of a pixel barely moves flat areas and lands entirely here.
  detail ratio     local standard deviation of the recovery divided by that of the truth. Blends
                   of slightly misaligned observations lose detail, so a value below about 0.9
                   means blur even when the PSNR looks acceptable.
  passthrough      PSNR of the builder's output against the OCCLUDED INPUT inside the hidden
                   region. This is the loud one. A builder that passes its input through, or
                   fails to notice the occluder, scores HIGH here and is broken no matter what
                   else it prints. Passing means passthrough is far below the truth PSNR.
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cadence.io import load16   # noqa: E402


def psnr(a, b):
    """a, b float arrays in [0,1] over the selected pixels."""
    if a.size == 0:
        return float('nan')
    mse = float(np.mean((a - b) ** 2))
    if mse <= 1e-12:
        return 99.0
    return float(10.0 * np.log10(1.0 / mse))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('dataset')
    ap.add_argument('plates')
    ap.add_argument('--json', default=None)
    args = ap.parse_args()

    meta = json.load(open(os.path.join(args.dataset, 'occlusion.json')))
    src = meta['source']
    names = sorted(f for f in os.listdir(os.path.join(args.dataset, 'truth_mask'))
                   if f.endswith('.png'))

    rows = []
    for nm in names:
        pp = os.path.join(args.plates, nm)
        if not os.path.exists(pp):
            continue
        um = os.path.join(args.plates, 'unknown', nm)
        if not os.path.exists(um):
            sys.exit('missing unknown mask %s: the contract requires one per frame' % um)

        truth = load16(os.path.join(src, nm)).astype(np.float32) / 65535.0
        fed = load16(os.path.join(args.dataset, 'frames', nm)).astype(np.float32) / 65535.0
        got = load16(pp).astype(np.float32) / 65535.0
        if got.shape != truth.shape:
            sys.exit('plate %s is %s, expected %s' % (pp, got.shape, truth.shape))
        hidden = cv2.imread(os.path.join(args.dataset, 'truth_mask', nm),
                            cv2.IMREAD_GRAYSCALE) > 127
        unknown = cv2.imread(um, cv2.IMREAD_GRAYSCALE) > 127

        claimed = hidden & ~unknown
        n_hidden = int(hidden.sum())
        n_claim = int(claimed.sum())
        if n_hidden == 0:
            continue
        row = dict(frame=nm, hidden=n_hidden, recovered=n_claim,
                   recovered_pct=100.0 * n_claim / n_hidden)
        if n_claim > 0:
            g = cv2.cvtColor(truth, cv2.COLOR_BGR2GRAY)
            gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
            grad = np.hypot(gx, gy)
            thr = np.percentile(grad[claimed], 80)
            edge = claimed & (grad >= thr)

            row['psnr'] = psnr(got[claimed], truth[claimed])
            row['psnr_edge'] = psnr(got[edge], truth[edge]) if edge.any() else float('nan')
            row['passthrough'] = psnr(got[claimed], fed[claimed])

            k = np.ones((7, 7), np.float32) / 49.0
            def local_sd(x):
                m = cv2.filter2D(x, -1, k)
                return np.sqrt(np.maximum(cv2.filter2D(x * x, -1, k) - m * m, 0))
            sd_got = local_sd(cv2.cvtColor(got, cv2.COLOR_BGR2GRAY))
            sd_tru = local_sd(g)
            denom = float(sd_tru[claimed].mean())
            row['detail_ratio'] = float(sd_got[claimed].mean() / denom) if denom > 1e-6 else 1.0
        rows.append(row)

    if not rows:
        sys.exit('nothing scored: no plate frames matched the dataset')

    def col(k):
        return np.array([r[k] for r in rows if k in r and not np.isnan(r[k])], np.float64)

    rec = col('recovered_pct')
    ps, pe, pt, dr = col('psnr'), col('psnr_edge'), col('passthrough'), col('detail_ratio')
    scored = [r for r in rows if 'psnr' in r]
    worst = min(scored, key=lambda r: r['psnr']) if scored else None

    print('dataset %s  mode %s  frames scored %d' % (args.dataset, meta['mode'], len(rows)))
    print('  recovered      %6.2f %% of hidden pixels (worst frame %.2f %%)'
          % (rec.mean(), rec.min()) if rec.size else '  recovered      n/a')
    if ps.size:
        print('  PSNR           %6.2f dB mean, %6.2f dB worst frame (%s)'
              % (ps.mean(), worst['psnr'], worst['frame']))
        print('  edge PSNR      %6.2f dB mean' % pe.mean())
        print('  detail ratio   %6.3f  (1.0 is truth, below 0.90 is blur)' % dr.mean())
        print('  passthrough    %6.2f dB  (must be far BELOW the PSNR above)' % pt.mean())
        margin = ps.mean() - pt.mean()
        verdict = 'OK' if margin > 6.0 else 'FAIL: output resembles the occluded input'
        print('  margin         %6.2f dB   %s' % (margin, verdict))
    if meta['mode'] == 'static-bg' and rec.size and rec.mean() > 5.0:
        print('  WARNING: %.1f %% of permanently hidden pixels were claimed as recovered. '
              'Nothing in this shot ever observed them, so those pixels were invented.'
              % rec.mean())

    if args.json:
        with open(args.json, 'w') as fh:
            json.dump(dict(dataset=args.dataset, mode=meta['mode'], rows=rows), fh, indent=1)
        print('wrote', args.json)


if __name__ == '__main__':
    main()
