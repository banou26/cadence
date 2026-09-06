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
from cadence.plate import render_at, sample_at   # noqa: E402

IN_FPS = 24000.0 / 1001.0


def fill_holes(out, hole, n, shot, positions, eroded, masks, cam, tol, bg, known, bounds, cache,
               scr=None):
    """A plate hole must never render black, because black is an invented pixel.

    The plate refuses a donor it cannot positively confirm, which is right for the plate, but at
    render time SOME real pixel has to go on screen. Two failed versions taught what the fill
    must actually satisfy. Nearest-clean-frame painted light lines into dark background, because
    the mask can miss whatever stood on the position (the worst donors were 81 luma levels
    bright, 45 frames away). Requiring two spaced agreeing observations changed almost nothing,
    because the offending object PARKS: for the bright slivers even the best clean observation
    measured 25+ levels from the surrounding plate, so those positions were never once seen
    dark. The eye's actual complaint is a fill that disagrees with its neighbourhood, so that is
    the criterion, in order:

    1. REF: the clean observation closest to the local known plate (a 41 px median), accepted
       within 4x tol. Picks the right frame when any frame ever showed the true background.
    2. STRETCH: nothing temporal resembles the plate, so continue the plate itself: the nearest
       KNOWN plate pixel, a real source pixel a few px from where it belongs, capped at 16 px so
       a deep hole never smears.
    3. AGREED / SINGLE: no usable reference nearby (deep unknown regions): a corroborated
       observation (8-frame spacing first), else any clean one, nearest in time.
    4. PHASE: the nearest frame whose pixel at the OUTPUT's screen position is outside the full
       mask: what the 24 fps viewer saw there, misaligned by at most a few camera steps.
    5. RAW: frame n at the output position, unconditionally, so nothing stays black.

    All are single source pixels, nearest-neighbour, no temporal blends. Returns per-tier
    counts as [edge, ref, stretch, agreed, single, phase, raw, cached]; the EDGE tier is the
    drawing-adjacent strip described inline below, which outranks everything including the
    cache.

    EVERY DECISION IS MADE ONCE PER PAINTING COORDINATE AND FROZEN, in `cache`, keyed by the
    mosaic index. Deciding per output frame looked fine in stills and crawled in motion: the
    hole set shifts with the interpolated camera, the chosen donor shifts with it, and a sliver
    re-decided 60 times a second shimmers between its candidates. Frozen in painting space it
    rides the background like the paint around it, and the whole search runs only the first
    time a coordinate is seen.
    """
    ys, xs = np.nonzero(hole)
    if len(ys) == 0:
        return np.zeros(8, int)

    # EDGE, before everything else: the trailing strip the interpolated camera exposes next to
    # a screen-held drawing. The source COVERED that strip at every photographed instant, which
    # is why the plate has no donor there: the information does not exist, and every guessed
    # fill drew wrong-content lines along the old silhouettes (white on dark cloak, dark on
    # light coat, two viewings running). The one continuous truth available is frame n itself
    # at these very screen positions, the photographed neighbourhood of the cel edge: spatially
    # seamless with the pasted drawing, held with it for the source frame, at most one camera
    # step of motion error in a band the drawing's own edge abuts. Screen-anchored, so never
    # cached. The world-hold renderer covered this strip the same way by accident, via the
    # mask's grown overhang, which is why it never showed these lines.
    counts = np.zeros(8, int)
    if scr is not None and scr.any():
        d = cam - positions[n]
        dp = cv2.distanceTransform((~scr).astype(np.uint8), cv2.DIST_L2, 3)
        strip = dp[ys, xs] <= np.hypot(d[0], d[1]) + 8.0
        idx = np.nonzero(strip)[0]
        out[ys[idx], xs[idx]] = shot.bgr(n)[ys[idx], xs[idx]]
        counts[0] = len(idx)
        ys, xs = ys[~strip], xs[~strip]
        if len(ys) == 0:
            return counts

    mx0, my0 = bounds[0], bounds[1]
    mh, mw = cache['val'].shape[:2]
    ix = int(np.floor(-cam[0] - mx0)) + xs      # the mosaic index render_at used for these px
    iy = int(np.floor(-cam[1] - my0)) + ys
    inm = (ix >= 0) & (ix < mw) & (iy >= 0) & (iy < mh)
    hit = inm.copy()
    hit[inm] = cache['has'][iy[inm], ix[inm]]
    out[ys[hit], xs[hit]] = cache['val'][iy[hit], ix[hit]]
    counts[7] = int(hit.sum())
    keep = ~hit
    if not keep.any():
        return counts
    ys, xs, ix, iy, inm = ys[keep], xs[keep], ix[keep], iy[keep], inm[keep]

    p = len(ys)
    px = xs - cam[0]                # painting coordinates: screen minus camera
    py = ys - cam[1]

    vals = np.zeros((shot.n, p, 3), np.float32)
    ok = np.zeros((shot.n, p), bool)
    for m in range(shot.n):
        sx = np.round(px + positions[m, 0]).astype(int)
        sy = np.round(py + positions[m, 1]).astype(int)
        v = (sx >= 0) & (sx < shot.w) & (sy >= 0) & (sy < shot.h)
        v[v] = ~eroded[m][sy[v], sx[v]]
        if v.any():
            vals[m, v] = shot.bgr(m)[sy[v], sx[v]]
        ok[m] = v

    # the local plate around each hole, the thing a fill must not visibly disagree with:
    # every unknown pixel takes its nearest known neighbour, then a small median settles grain
    dist, lab = cv2.distanceTransformWithLabels((~known).astype(np.uint8), cv2.DIST_L2, 5,
                                                labelType=cv2.DIST_LABEL_PIXEL)
    ky, kx = np.nonzero(known)
    lut = np.zeros(int(lab.max()) + 1, np.int64)
    lut[lab[ky, kx]] = ky * out.shape[1] + kx
    bgfill = bg.reshape(-1, 3)[lut[lab]].reshape(bg.shape)
    bgm = cv2.medianBlur((bgfill // 257).astype(np.uint8), 5).astype(np.float32) * 257.0
    refc = bgm[ys, xs]
    have_ref = dist[ys, xs] <= 20

    left = np.ones(p, bool)
    seen = ok.any(axis=0)
    frames = np.array(sorted(range(shot.n), key=lambda m: abs(m - n)))

    # REF: among all clean observations, the one closest to the local plate
    best = np.full(p, np.inf, np.float32)
    bestv = np.zeros((p, 3), np.float32)
    for m in frames:
        dev = np.where(ok[m], np.abs(vals[m] - refc).max(axis=1), np.inf)
        upd = dev < best - 2.0 * 257.0     # nearer frames win ties within 2 levels
        best[upd] = dev[upd]
        bestv[upd] = vals[m][upd]
    pick = left & have_ref & seen & (best <= 2.0 * tol)
    out[ys[pick], xs[pick]] = bestv[pick].astype(np.uint16)
    left &= ~pick
    counts[1] = int(pick.sum())

    # STRETCH: no observation resembles the surrounding plate, so continue the plate itself:
    # the nearest KNOWN plate pixel, a real source pixel a few px from where it belongs, for
    # slivers whose every temporal candidate was measured 25+ levels wrong (a light object
    # grazing the position in every clean look). Bounded, so a deep hole never smears.
    can = left & (dist[ys, xs] <= 16)
    out[ys[can], xs[can]] = bgfill[ys[can], xs[can]]
    left &= ~can
    counts[2] = int(can.sum())

    # AGREED: no usable reference; a corroborated observation, nearest in time
    for spacing, tier in ((8, 3), (1, 4)):
        for m in frames:
            if not (left & seen).any():
                break
            cand = left & ok[m]
            if not cand.any():
                continue
            far = np.abs(np.arange(shot.n) - m) >= spacing
            agree = ((ok[:, cand] & far[:, None]) &
                     (np.abs(vals[:, cand] - vals[m][cand]).max(axis=2) <= tol)).any(axis=0)
            idx = np.nonzero(cand)[0][agree]
            out[ys[idx], xs[idx]] = vals[m][idx].astype(np.uint16)
            left[idx] = False
            counts[tier] += int(agree.sum())
    for m in frames:                # SINGLE: any clean observation, nearest in time
        if not (left & seen).any():
            break
        idx = np.nonzero(left & ok[m])[0]
        out[ys[idx], xs[idx]] = vals[m][idx].astype(np.uint16)
        left[idx] = False
        counts[4] += len(idx)
    for m in frames:                # PHASE: output-position pixel, outside the full mask
        if not left.any():
            break
        idx = np.nonzero(left)[0]
        v = ~masks[m][ys[idx], xs[idx]]
        idx = idx[v]
        out[ys[idx], xs[idx]] = shot.bgr(m)[ys[idx], xs[idx]]
        left[idx] = False
        counts[5] += len(idx)
    if left.any():                  # RAW
        idx = np.nonzero(left)[0]
        out[ys[idx], xs[idx]] = shot.bgr(n)[ys[idx], xs[idx]]
        counts[6] = len(idx)

    cache['val'][iy[inm], ix[inm]] = out[ys[inm], xs[inm]]
    cache['has'][iy[inm], ix[inm]] = True
    return counts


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
    ap.add_argument('--ignore-hold', action='store_true',
                    help='world-hold every drawing even when hold.npz says otherwise, for an A/B')
    ap.add_argument('--motion', default='work/motion',
                    help='where motion.json lives, for the fill agreement tolerance')
    args = ap.parse_args()

    t0 = time.time()
    shot = Shot(args.shot)
    z = np.load(os.path.join(args.mosaic, 'mosaic.npz'))
    donor = z['donor']
    bounds = tuple(int(v) for v in z['bounds'])
    positions = z['positions']
    sh = tuple(z['mask_shape'])
    masks = np.unpackbits(z['masks'], axis=-1)[..., :sh[2]].astype(bool)

    # hold.npz (tools/hold.py) marks the pixels whose drawings the source keeps fixed on screen
    # while the background slides under them. Pasting those displaced by the camera saws them at
    # 24 Hz by a whole camera step, measured at 11.5 px on street-busy's foreground. The paste
    # uses the TIGHT masks when the file carries them: the mosaic's masks overhang the drawing by
    # its blur and GROW margin, and pasting that ring copies frame-n background at frame-n camera
    # phase, a visible aura of exactly the overhang.
    screen = None
    hold_p = os.path.join(args.mosaic, 'hold.npz')
    if not args.ignore_hold and os.path.exists(hold_p):
        hz = np.load(hold_p)
        hsh = tuple(hz['mask_shape'])
        key = 'paste' if 'paste' in hz.files else 'screen'
        screen = np.unpackbits(hz[key], axis=-1)[..., :hsh[2]].astype(bool)

    # for plate holes: the per-frame masks with their explicit GROW removed (see fill_holes)
    grow_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * M.GROW + 1, 2 * M.GROW + 1))
    eroded = np.zeros_like(masks)
    for f in range(masks.shape[0]):
        eroded[f] = cv2.erode(masks[f].astype(np.uint8), grow_k) > 0

    # fill agreement tolerance, in uint16 units: the mask threshold's own base
    sigma_pair = 0.0
    mj = os.path.join(args.motion, shot.tag, 'motion.json')
    if os.path.exists(mj):
        maes = [p[0]['mae'] for p in json.load(open(mj))['per_pair'] if p[0]['mae'] == p[0]['mae']]
        sigma_pair = float(np.median(maes)) * 1.2533
    fill_tol = max(M.FG_SIGMA * sigma_pair, M.FG_FLOOR) * 257.0

    os.makedirs(args.out, exist_ok=True)
    for f in os.listdir(args.out):
        if f.endswith('.png'):
            os.remove(os.path.join(args.out, f))

    n_out = int(np.floor((shot.n - 1) * args.fps / IN_FPS))
    if args.limit:
        n_out = min(n_out, args.limit)
    hole_total = 0
    fill_counts = np.zeros(8, int)
    fill_cache = dict(val=np.zeros(donor.shape + (3,), np.uint16),
                      has=np.zeros(donor.shape, bool))
    for k in range(n_out):
        tau = k / args.fps
        pos_t = tau * IN_FPS
        n = int(np.floor(pos_t))
        t = 0.0 if args.hold_only else pos_t - n
        n = min(n, shot.n - 2)
        cam = positions[n] + t * (positions[n + 1] - positions[n])

        bg, known = render_at(shot, positions, bounds, donor, cam[0], cam[1], shot.w, shot.h)

        # the drawings of frame n: world-held ones carried by the camera, screen-held ones at
        # their source position exactly, a straight pixel copy with no resampling at all
        d = cam - positions[n]
        scr = screen[n] if screen is not None else None
        fg = masks[n] if scr is None else masks[n] & ~scr
        src = shot.bgr(n).astype(np.float32)
        moved = sample_at(src, -d[0], -d[1], shot.w, shot.h, interp=cv2.INTER_CUBIC,
                          border=cv2.BORDER_REPLICATE)
        fgm = sample_at(fg.astype(np.float32), -d[0], -d[1], shot.w, shot.h,
                        interp=cv2.INTER_NEAREST) > 0.5
        out = bg.copy()
        out[fgm] = np.clip(moved[fgm] + 0.5, 0, 65535).astype(np.uint16)
        if scr is not None and scr.any():
            out[scr] = shot.bgr(n)[scr]
            fgm = fgm | scr

        hole = ~known & ~fgm
        hole_total += int(hole.sum())
        fill_counts += fill_holes(out, hole, n, shot, positions, eroded, masks, cam, fill_tol,
                                  bg, known, bounds, fill_cache, scr)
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
    print('  plate holes: %.3f %% of output pixels; edge %d; decided ref %d, stretch %d, '
          'agreed %d, single %d, phase %d, raw %d; cached %d'
          % ((100.0 * hole_total / max(n_out * shot.w * shot.h, 1),) + tuple(fill_counts)))
    print('  %.0fs -> %s' % (time.time() - t0, mp4))


if __name__ == '__main__':
    main()
