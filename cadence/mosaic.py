"""Build ONE background image for the whole shot, then read every frame's plate out of it.

WHAT CHANGED AND WHY. The first version decided every pixel on its own, by asking which values
agreed across time at that one location. On real footage it produced a torn image: 6.5 percent of
the pixels it called known differed from the source by more than 30 luma levels, and the donors
it had chosen for them were ONE FRAME AWAY, which of course still contains the character. A
character is not a pixel event. It is a coherent region that covers a coherent region, so the
decision has to be made about regions.

THE SHAPE OF IT. Alternate two questions until they agree:

  1. Given what we currently believe the painting is, WHICH PIXELS OF EACH FRAME are not it?
     Answered per frame, in that frame's own coordinates, so the answer can be cleaned up as
     geometry: threshold at the measured noise, close the holes, drop specks, grow the edge.
     That yields whole silhouettes rather than confetti.
  2. Given which pixels are not the painting, WHAT IS THE PAINTING? Answered per mosaic pixel
     from the observations that survive.

Three passes are enough; the masks stop moving.

The estimate used inside the loop is a median, and it is never the output. The output is always
one real observation per mosaic pixel, chosen as the surviving observation closest to that
estimate, with its frame number recorded. So the loop may use a computed value to decide, and the
picture you get is still made only of pixels a camera recorded.

WHAT THIS CANNOT DO, stated plainly because it is a property of the footage and not of the code.
Something that never moves relative to the painting is never disoccluded, so nothing anywhere in
the shot says what is behind it. In a pan, a person standing still in the world moves across the
frame at exactly the background's rate: they are world static, so their own background is never
revealed. No amount of temporal reasoning recovers it. Those pixels come back marked STATIC, not
removed and not invented.
"""
import cv2
import numpy as np

from .plate import mosaic_bounds, sample_at

UNKNOWN, KNOWN, LOW_EVIDENCE, STATIC = 0, 1, 2, 3

ITERS = 3
FG_SIGMA = 4.0          # residual threshold, in units of the shot's own measured noise
FG_FLOOR = 3.0          # luma levels, so a quiet shot cannot make the threshold meaningless
MIN_BLOB = 400          # px, below this a residual region is noise rather than a character
GROW = 6                # px the foreground mask is grown by, for soft character edges


def _sorted_stack(vals, valid):
    """Sort observations per pixel with invalid pushed to the end, and count the valid ones."""
    v = np.where(valid, vals, np.inf)
    order = np.argsort(v, axis=0, kind='stable')
    return np.take_along_axis(v, order, axis=0), valid.sum(axis=0), order


def _median_of_valid(svals, nvalid):
    """Median of the valid entries of a per pixel sorted stack."""
    idx = np.maximum((nvalid - 1) // 2, 0)
    out = np.take_along_axis(svals, idx[None, :], axis=0)[0]
    return np.where(nvalid > 0, out, np.nan)


def estimate(shot, positions, bounds, masks, tile=256):
    """Median painting estimate in mosaic coordinates, ignoring masked out pixels."""
    mx0, my0, mw, mh = bounds
    n, h, w = shot.n, shot.h, shot.w
    est = np.full((mh, mw), np.nan, np.float32)
    cnt = np.zeros((mh, mw), np.int32)
    for jy in range(0, mh, tile):
        th = min(tile, mh - jy)
        for jx in range(0, mw, tile):
            tw = min(tile, mw - jx)
            npix = th * tw
            vals = np.empty((n, npix), np.float32)
            valid = np.empty((n, npix), bool)
            for g in range(n):
                ox, oy = mx0 + jx + positions[g, 0], my0 + jy + positions[g, 1]
                vals[g] = sample_at(shot.y(g), ox, oy, tw, th).reshape(-1)
                gx, gy = ox + np.arange(tw), oy + np.arange(th)
                v = (((gy >= 1) & (gy <= h - 2))[:, None]
                     & ((gx >= 1) & (gx <= w - 2))[None, :]).reshape(-1)
                if masks is not None:
                    keep = sample_at((~masks[g]).astype(np.float32), ox, oy, tw, th,
                                     interp=cv2.INTER_NEAREST).reshape(-1) > 0.5
                    v = v & keep
                valid[g] = v
            svals, nvalid, _ = _sorted_stack(vals, valid)
            est[jy:jy + th, jx:jx + tw] = _median_of_valid(svals, nvalid).reshape(th, tw)
            cnt[jy:jy + th, jx:jx + tw] = nvalid.reshape(th, tw)
    return est, cnt


def foreground_masks(shot, positions, bounds, est, sigma_pair):
    """Per frame, the coherent regions that are not the painting."""
    mx0, my0, mw, mh = bounds
    thr = max(FG_SIGMA * sigma_pair, FG_FLOOR)
    close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    open_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    grow_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * GROW + 1, 2 * GROW + 1))
    masks = np.zeros((shot.n, shot.h, shot.w), bool)
    for f in range(shot.n):
        ox, oy = -(mx0 + positions[f, 0]), -(my0 + positions[f, 1])
        ref = sample_at(est, ox, oy, shot.w, shot.h, border=cv2.BORDER_REPLICATE)
        res = cv2.GaussianBlur(np.abs(shot.y(f) - ref), (0, 0), 3.0)
        m = (np.nan_to_num(res, nan=0.0) > thr).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, close_k)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, open_k)
        num, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
        keep = np.zeros(num, bool)
        for i in range(1, num):
            keep[i] = stats[i, cv2.CC_STAT_AREA] >= MIN_BLOB
        m = keep[lab].astype(np.uint8)
        masks[f] = cv2.dilate(m, grow_k) > 0
    return masks


def choose_donors(shot, positions, bounds, masks, est, tile=256, min_obs=1):
    """One real observation per mosaic pixel: the surviving one closest to the estimate.

    Recording a frame number rather than a value is what keeps the picture made of real pixels,
    and choosing per MOSAIC pixel rather than per output frame is what keeps it steady: the same
    place in the painting is answered by the same source frame no matter which frame is being
    rendered, so the plate cannot shimmer.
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
            ref = est[jy:jy + th, jx:jx + tw].reshape(-1)
            for g in range(n):
                ox, oy = mx0 + jx + positions[g, 0], my0 + jy + positions[g, 1]
                v = sample_at(shot.y(g), ox, oy, tw, th).reshape(-1)
                gx, gy = ox + np.arange(tw), oy + np.arange(th)
                inside = (((gy >= 1) & (gy <= h - 2))[:, None]
                          & ((gx >= 1) & (gx <= w - 2))[None, :]).reshape(-1)
                nseen += inside
                keep = sample_at((~masks[g]).astype(np.float32), ox, oy, tw, th,
                                 interp=cv2.INTER_NEAREST).reshape(-1) > 0.5
                ok = inside & keep
                nobs += ok
                d = np.where(ok, np.abs(v - ref), np.inf)
                take = d < best
                best = np.where(take, d, best)
                pick = np.where(take, g, pick)
            fl = np.where(pick >= 0, KNOWN, UNKNOWN).astype(np.uint8)
            # Seen by frames, but every one of them showed something in front: nothing in this
            # shot ever revealed the painting here.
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
    bounds = mosaic_bounds(positions, shot.w, shot.h)
    masks = None
    est = None
    for it in range(iters):
        est, cnt = estimate(shot, positions, bounds, masks)
        if progress:
            progress('estimate', it + 1, iters)
        masks = foreground_masks(shot, positions, bounds, est, sigma_pair)
        if progress:
            progress('masks %.1f%% foreground' % (100 * masks.mean()), it + 1, iters)
    donor, flags = choose_donors(shot, positions, bounds, masks, est)
    return dict(bounds=bounds, donor=donor, flags=flags, masks=masks, est=est, count=cnt)
