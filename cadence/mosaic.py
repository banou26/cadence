"""Build ONE background image for the whole shot, then read every frame's plate out of it.

THE SHAPE OF IT. Alternate two questions until they agree:

  1. Given what we currently believe the painting is, WHICH PIXELS OF EACH FRAME are not it?
     Answered per frame, in that frame's own coordinates, so the answer can be cleaned up as
     geometry rather than as statistics: close the gaps, fill what an ink outline encloses, drop
     specks, grow the edge. That yields whole silhouettes instead of confetti.
  2. Given which pixels are not the painting, WHAT IS THE PAINTING? Answered per mosaic pixel
     from the observations that survive.

Three passes and the masks stop moving.

The estimate used inside the loop is a median and it is never the output. The output is always one
real observation per mosaic pixel, chosen as the surviving observation closest to that estimate,
with its frame number recorded. The loop may use a computed value to DECIDE; the picture is made
only of pixels a camera recorded.

FOUR THINGS THIS FILE GETS WRONG IF YOU SIMPLIFY IT, each measured on this footage.

COLOUR, not luma. A white bear on snow, or a white coat against a pale wall, differs from the
painting by almost nothing in brightness, so a luma residual sees only the ink outline and the
flat interior stays under any threshold that does not also flag the entire forest. Whole bears
were then selected into the mosaic as if they were background. Chroma separates them at once.

THE THRESHOLD RISES WHERE THE PAINTING HAS EDGES. Registration good to a tenth of a pixel still
leaves a residual proportional to the local gradient, and a snowy forest is nothing but edges. A
fixed threshold flagged 38 percent of every frame, and the background it wrongly hid was then
reported as never revealed: those pixels were seen by 47 frames each and left unmasked in 0.03 of
them.

BRIGHTNESS IS FITTED PER FRAME before anything is compared. A fireball relighting the forest
lifts the whole frame away from the estimate, so the whole frame reads as foreground.

FILL WHAT THE OUTLINE ENCLOSES. Every anime drawing is bounded by a hard ink line, which is
exactly what a residual test does see, so whatever that line encloses belongs to the drawing.

WHAT THIS CANNOT DO, because it is a property of the footage and not of the code. Something that
never moves relative to the painting is never disoccluded, so nothing anywhere in the shot says
what is behind it. In a pan, a person standing still in the world crosses the frame at exactly
the background's rate. Those pixels come back marked STATIC: not removed, and not invented.
"""
import cv2
import numpy as np
from scipy.ndimage import binary_fill_holes

from .plate import mosaic_bounds, sample_at

UNKNOWN, KNOWN, LOW_EVIDENCE, STATIC = 0, 1, 2, 3

ITERS = 3
FG_SIGMA = 4.0          # residual threshold, in units of the shot's own measured noise
FG_FLOOR = 3.0          # levels, so a quiet shot cannot make the threshold meaningless
GRAD_SLACK = 3.0        # levels of slack per unit gradient, about a quarter pixel of registration
MIN_BLOB = 400          # px, below this a residual region is noise rather than a drawing
GROW = 4                # px the foreground mask is grown by, for soft drawing edges
LEVEL = 257.0


def colour(shot, i):
    """Frame i as float32 BGR on the same 0 to 255 scale the luma and the thresholds use."""
    return shot.bgr(i).astype(np.float32) / LEVEL


def estimate(shot, positions, bounds, masks, tile=256):
    """Median painting estimate in mosaic coordinates, per channel, ignoring masked pixels."""
    mx0, my0, mw, mh = bounds
    n, h, w = shot.n, shot.h, shot.w
    est = np.full((mh, mw, 3), np.nan, np.float32)
    cnt = np.zeros((mh, mw), np.int32)
    for jy in range(0, mh, tile):
        th = min(tile, mh - jy)
        for jx in range(0, mw, tile):
            tw = min(tile, mw - jx)
            npix = th * tw
            vals = np.empty((n, npix, 3), np.float32)
            valid = np.empty((n, npix), bool)
            for g in range(n):
                ox, oy = mx0 + jx + positions[g, 0], my0 + jy + positions[g, 1]
                vals[g] = sample_at(colour(shot, g), ox, oy, tw, th).reshape(-1, 3)
                gx, gy = ox + np.arange(tw), oy + np.arange(th)
                v = (((gy >= 1) & (gy <= h - 2))[:, None]
                     & ((gx >= 1) & (gx <= w - 2))[None, :]).reshape(-1)
                if masks is not None:
                    keep = sample_at((~masks[g]).astype(np.float32), ox, oy, tw, th,
                                     interp=cv2.INTER_NEAREST).reshape(-1) > 0.5
                    v = v & keep
                valid[g] = v
            nvalid = valid.sum(axis=0)
            idx = np.maximum((nvalid - 1) // 2, 0)
            for c in range(3):
                v = np.where(valid, vals[:, :, c], np.inf)
                v.sort(axis=0)
                med = np.take_along_axis(v, idx[None, :], axis=0)[0]
                est[jy:jy + th, jx:jx + tw, c] = np.where(nvalid > 0, med, np.nan).reshape(th, tw)
            cnt[jy:jy + th, jx:jx + tw] = nvalid.reshape(th, tw)
    return est, cnt


def foreground_masks(shot, positions, bounds, est, sigma_pair):
    """Per frame, the coherent regions that are not the painting."""
    mx0, my0, mw, mh = bounds
    base = max(FG_SIGMA * sigma_pair, FG_FLOOR)
    close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    open_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    grow_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * GROW + 1, 2 * GROW + 1))
    masks = np.zeros((shot.n, shot.h, shot.w), bool)
    for f in range(shot.n):
        ox, oy = -(mx0 + positions[f, 0]), -(my0 + positions[f, 1])
        ref = np.nan_to_num(sample_at(est, ox, oy, shot.w, shot.h,
                                      border=cv2.BORDER_REPLICATE), nan=0.0)
        img = colour(shot, f)

        good = ref.max(axis=2) > 0
        if good.sum() > 1000:
            gi = np.nonzero(good.reshape(-1))[0][::37]
            for c in range(3):
                x = ref[:, :, c].reshape(-1)[gi]
                y = img[:, :, c].reshape(-1)[gi]
                a, b = np.polyfit(x, y, 1)
                for _ in range(2):
                    r = np.abs(y - (a * x + b))
                    keep = r < max(3.0 * float(np.median(r)), 1e-3)
                    if keep.sum() > 100:
                        a, b = np.polyfit(x[keep], y[keep], 1)
                ref[:, :, c] = (a * ref[:, :, c] + b).astype(np.float32)

        g = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY)
        gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3) / 8.0
        gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3) / 8.0
        thr = cv2.GaussianBlur(base + GRAD_SLACK * np.hypot(gx, gy), (0, 0), 3.0)
        res = cv2.GaussianBlur(np.abs(img - ref).max(axis=2), (0, 0), 3.0)

        m = (np.nan_to_num(res, nan=0.0) > thr).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, close_k)
        m = binary_fill_holes(m.astype(bool)).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, open_k)
        num, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
        keep = np.zeros(num, bool)
        for i in range(1, num):
            keep[i] = stats[i, cv2.CC_STAT_AREA] >= MIN_BLOB
        masks[f] = cv2.dilate(keep[lab].astype(np.uint8), grow_k) > 0
    return masks


def choose_donors(shot, positions, bounds, masks, est, tile=256):
    """One real observation per mosaic pixel: the surviving one closest to the estimate.

    Recording a frame number rather than a value keeps the picture made of real pixels, and
    choosing per MOSAIC pixel rather than per output frame keeps it steady: the same place on the
    painting is always answered by the same source frame, so the plate cannot shimmer.
    """
    mx0, my0, mw, mh = bounds
    n, h, w = shot.n, shot.h, shot.w
    donor = np.full((mh, mw), -1, np.int32)
    flags = np.full((mh, mw), UNKNOWN, np.uint8)
    for jy in range(0, mh, tile):
        th = min(tile, mh - jy)
        for jx in range(0, mw, tile):
            tw = min(tile, mw - jx)
            npix = th * tw
            best = np.full(npix, np.inf, np.float32)
            pick = np.full(npix, -1, np.int32)
            nobs = np.zeros(npix, np.int32)
            nseen = np.zeros(npix, np.int32)
            ref = est[jy:jy + th, jx:jx + tw].reshape(-1, 3)
            for g in range(n):
                ox, oy = mx0 + jx + positions[g, 0], my0 + jy + positions[g, 1]
                v = sample_at(colour(shot, g), ox, oy, tw, th).reshape(-1, 3)
                gx, gy = ox + np.arange(tw), oy + np.arange(th)
                inside = (((gy >= 1) & (gy <= h - 2))[:, None]
                          & ((gx >= 1) & (gx <= w - 2))[None, :]).reshape(-1)
                nseen += inside
                keep = sample_at((~masks[g]).astype(np.float32), ox, oy, tw, th,
                                 interp=cv2.INTER_NEAREST).reshape(-1) > 0.5
                ok = inside & keep
                nobs += ok
                d = np.where(ok, np.abs(v - ref).max(axis=1), np.inf)
                take = d < best
                best = np.where(take, d, best)
                pick = np.where(take, g, pick)
            fl = np.where(pick >= 0, KNOWN, UNKNOWN).astype(np.uint8)
            fl = np.where((pick < 0) & (nseen > 0), STATIC, fl)
            fl = np.where((pick >= 0) & (nobs < 3), LOW_EVIDENCE, fl)
            donor[jy:jy + th, jx:jx + tw] = pick.reshape(th, tw)
            flags[jy:jy + th, jx:jx + tw] = fl.reshape(th, tw)
    return donor, flags


def render_mosaic(shot, positions, bounds, donor):
    """Paint the mosaic by sampling each pixel's own donor frame. No blending anywhere."""
    mx0, my0, mw, mh = bounds
    out = np.zeros((mh, mw, 3), np.uint16)
    for g in np.unique(donor[donor >= 0]):
        sel = donor == g
        ys, xs = np.nonzero(sel)
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        ox = mx0 + x0 + positions[g, 0]
        oy = my0 + y0 + positions[g, 1]
        patch = sample_at(shot.bgr(int(g)).astype(np.float32), ox, oy, x1 - x0, y1 - y0,
                          interp=cv2.INTER_CUBIC, border=cv2.BORDER_REPLICATE)
        sub = sel[y0:y1, x0:x1]
        out[y0:y1, x0:x1][sub] = np.clip(patch[sub] + 0.5, 0, 65535).astype(np.uint16)
    return out


def build(shot, positions, sigma_pair, iters=ITERS, progress=None):
    """Alternate, then keep only what every pass agreed on.

    The loop is a feedback path and it drifts in one direction: masking more starves the
    estimate, a starved estimate raises the residual, and a raised residual masks more. Measured
    on the battle shot the mask grew 33.0, then 41.1, then 41.5 percent of the frame, and the
    background it swallowed was reported as never revealed. Auditing those pixels showed they
    were clear in 1.87 frames each and 41 percent of them were clear at least once, so real data
    was being thrown away and then called unrecoverable.

    So the final mask is a VOTE: foreground only where a majority of the passes said so. A
    drawing sits in the same place every pass and wins the vote; a region that only becomes
    suspicious once the estimate has been eroded does not.
    """
    bounds = mosaic_bounds(positions, shot.w, shot.h)
    masks, est, cnt = None, None, None
    votes = np.zeros((shot.n, shot.h, shot.w), np.uint8)
    for it in range(iters):
        est, cnt = estimate(shot, positions, bounds, masks)
        masks = foreground_masks(shot, positions, bounds, est, sigma_pair)
        votes += masks
        if progress:
            progress('foreground %.1f%%' % (100 * masks.mean()), it + 1, iters)
    masks = votes >= (iters + 1) // 2
    if progress:
        progress('agreed foreground %.1f%%' % (100 * masks.mean()), iters, iters)
    est, cnt = estimate(shot, positions, bounds, masks)
    donor, flags = choose_donors(shot, positions, bounds, masks, est)
    return dict(bounds=bounds, donor=donor, flags=flags, masks=masks, est=est, count=cnt)
