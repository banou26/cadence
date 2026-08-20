#!/usr/bin/env python3
"""Turn a scan into shots, and rank the shots by how much plate evidence they carry.

    ./py tools/cuts.py <scan.npz> [--top 25]

THE CUT RULE, and why it is a histogram rule. A cut is a change of which painting is on screen,
so it moves the luma distribution. A fast pan slides the same painting past the frame: it changes
nearly every pixel, scoring higher on frame difference than many real cuts, while barely moving
the distribution. Measured on Mushoku Tensei S2 episode 1: within-shot pairs sit at 0.011 median
and 0.046 at the 90th percentile of histogram distance, the 99th percentile is 0.53, and two
ranges that frame difference flagged as cuts scored 0.029 and 0.092, both verified by eye to be
one continuous shot. So the rule keys on histogram distance, with frame difference only as a
weak second condition to reject slow dissolves being cut at every frame.

RANKING. A shot is useful for plate recovery when the background is revealed: either the camera
travels, so the mosaic is larger than one frame, or things move within it, uncovering what they
hid. net_px is the straight line camera travel, reveal is the share of pixels a single global
translation fails to explain, which is the moving-subject evidence.
"""
import argparse

import numpy as np

SCALE = 1920 / 320
FPS = 24000 / 1001
HIST_CUT = 0.30
MAD_CUT = 0.02


def shots_from(scan, hist_cut=HIST_CUT, mad_cut=MAD_CUT):
    hist, mad = scan['hist'], scan['mad']
    cuts = np.nonzero((hist > hist_cut) & (mad > mad_cut))[0].tolist()
    bounds = [0] + cuts + [len(hist)]
    out = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        if b - a < 12:
            continue
        sl = slice(a + 1, b)
        dx, dy = scan['dx'][sl], scan['dy'][sl]
        if len(dx) == 0:
            continue
        travel = float(np.hypot(dx, dy).sum() * SCALE)
        net = float(np.hypot(dx.sum(), dy.sum()) * SCALE)
        out.append(dict(
            start=int(a), frames=int(b - a), sec=round(a / FPS, 1),
            net_px=round(net, 1), travel_px=round(travel, 1),
            straight=round(net / travel, 2) if travel > 1 else 0.0,
            reveal=round(float(scan['resid'][sl].mean()), 4),
            still=int((scan['mad'][sl] < 0.0015).sum()),
            luma=round(float(scan['luma'][sl].mean()), 3),
        ))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('scan')
    ap.add_argument('--top', type=int, default=25)
    args = ap.parse_args()

    scan = np.load(args.scan, allow_pickle=True)
    shots = shots_from(scan)
    good = [s for s in shots if s['frames'] >= 40 and s['net_px'] >= 80 and s['reveal'] >= 0.004]
    good.sort(key=lambda s: -(s['net_px'] * min(s['reveal'], 0.15)))
    print('%d frames, %d shots, %d usable' % (len(scan['mad']), len(shots), len(good)))
    print('%-7s %-5s %7s %8s %8s %7s %7s %6s %6s' %
          ('start', 'len', 'sec', 'net_px', 'travel', 'straight', 'reveal', 'still', 'luma'))
    for s in good[:args.top]:
        print('%-7d %-5d %7.1f %8.1f %8.1f %7.2f %7.4f %6d %6.3f' %
              (s['start'], s['frames'], s['sec'], s['net_px'], s['travel_px'],
               s['straight'], s['reveal'], s['still'], s['luma']))


if __name__ == '__main__':
    main()
