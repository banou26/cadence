"""Recover the background of a shot from pixels the camera really saw, and nothing else.

THE PRODUCT IS PROVENANCE, NOT COLOUR. For every output pixel this stage decides which single
source frame it comes from, and stores that frame's number. It never stores, computes or averages
a colour. A blend of two frames is not something this representation can express, so the rule
that every output pixel is real observed pixels is enforced by the data structure rather than by
intent, and a reviewer can check it by grepping for the one function that writes a donor.

The default is UNKNOWN. A pixel becomes KNOWN only when a donor is positively found, so every bug
anywhere in this file fails towards reporting an honest hole rather than towards inventing
background.

HOW A DONOR IS FOUND. Register the shot first, so every frame's pixels have a place in one common
coordinate system fixed to the painting. A given place in the painting is then seen by many
frames: sometimes showing the painting, sometimes showing whatever passed in front of it. The
painting is what those observations AGREE on.

Agreement is counted only between observations at least SPACING frames apart. Two reasons, both
measured. Grain in this source is temporally correlated, about 0.75 at lag 1 and 0.06 by lag 8,
so neighbouring frames agree partly because they share their noise rather than because they show
the same thing. And anything that pauses in front of the painting for a moment agrees with itself
across those frames. Spacing defeats both at once.

WHY NOT A MEDIAN, which is the obvious answer. It was measured on this footage and it is wrong in
two ways that matter: it freezes falling snow, which covers 33.8 percent of the dark forest shot,
into a still pattern, and it bakes whole characters into the market shot wherever something covers
one place for more than half the frames that see it. Both failures are silent. Choosing a real
observation from the agreeing group has neither problem, and it also keeps the grain intact
instead of smoothing it into something no camera produced.
"""
import numpy as np

import cv2

SPACING = 8            # frames apart before two observations count as independent evidence
MIN_SPACED = 2         # independent observations required before a pixel may be called KNOWN
TOL_SIGMA = 3.5        # agreement window, in units of the measured frame to frame noise

UNKNOWN, KNOWN, NEVER_CLEAR = 0, 1, 2


def mosaic_bounds(positions, w, h):
    """The rectangle of painting the shot ever showed, in frame 0's coordinates."""
    x0 = float(np.floor((-positions[:, 0]).min()))
    x1 = float(np.ceil((-positions[:, 0]).max() + w))
    y0 = float(np.floor((-positions[:, 1]).min()))
    y1 = float(np.ceil((-positions[:, 1]).max() + h))
    return int(x0), int(y0), int(x1 - x0), int(y1 - y0)


def sample_at(img, ox, oy, tw, th, interp=cv2.INTER_LINEAR, border=cv2.BORDER_CONSTANT):
    """Patch of img starting at the float position (ox, oy), size (tw, th)."""
    m = np.float32([[1, 0, -ox], [0, 1, -oy]])
    return cv2.warpAffine(img, m, (tw, th), flags=interp, borderMode=border, borderValue=0)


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


def widest_agreeing(values, valid, tol):
    """Per pixel, the largest group of observations that all sit within tol of each other.

    values is (T, P) sorted along axis 0 with invalid entries pushed to the end. Returns the size
    of the biggest group and the index of its first member, both per pixel.

    Found by asking, for each group size d, whether any window of d consecutive sorted values
    spans less than tol. That is exact for a one dimensional clustering and costs T passes of
    array arithmetic rather than a per pixel loop.
    """
    T, P = values.shape
    n_valid = valid.sum(axis=0)
    best_d = np.ones(P, np.int32)
    best_i = np.zeros(P, np.int32)
    for d in range(1, T):
        span = values[d:] - values[:-d]                     # (T-d, P)
        ok = span <= tol
        # a window starting at i only counts if all of i..i+d are real observations
        ok &= (np.arange(d, T)[:, None] < n_valid[None, :])
        has = ok.any(axis=0)
        take = has & (d + 1 > best_d)
        if not take.any():
            continue
        first = np.argmax(ok, axis=0).astype(np.int32)
        best_i = np.where(take, first, best_i)
        best_d = np.where(take, d + 1, best_d)
    return best_d, best_i


def spaced_count(times, spacing):
    """How many of these observation times can be chosen pairwise at least spacing apart."""
    n = 0
    last = -10 ** 9
    for t in times:
        if t - last >= spacing:
            n += 1
            last = t
    return n


def nearest_true(member):
    """For every time f and pixel, the nearest time whose observation is background, or -1.

    One forward pass and one backward pass over the time axis, vectorised across pixels. The
    version this replaces asked the question by warping a whole frame for every candidate donor,
    which is a full frame resample per frame pair and does not finish on a 105 frame shot.
    """
    n, P = member.shape
    FAR = np.int32(10 ** 6)
    prev = np.empty((n, P), np.int32)
    last = np.full(P, -FAR, np.int32)
    for g in range(n):
        last = np.where(member[g], g, last)
        prev[g] = last
    nxt = np.empty((n, P), np.int32)
    nl = np.full(P, FAR, np.int32)
    for g in range(n - 1, -1, -1):
        nl = np.where(member[g], g, nl)
        nxt[g] = nl
    f = np.arange(n, dtype=np.int32)[:, None]
    out = np.where((f - prev) <= (nxt - f), prev, nxt)
    return np.where((prev < 0) & (nxt >= FAR), -1, out).astype(np.int32)


def build(shot, positions, sigma_pair, tile=256, spacing=SPACING, min_spaced=MIN_SPACED,
          analysis_stride=1, bg_mask=None, progress=None):
    """Decide a donor frame for every pixel of every output frame.

    Returns (donor, flags, info). donor holds a source frame index, meaningful only where flags
    is KNOWN. flags is UNKNOWN where nothing ever observed the pixel, NEVER_CLEAR where frames
    observed it but never agreed on a background value, and KNOWN where a real donor was found.
    """
    n, h, w = shot.n, shot.h, shot.w
    mx0, my0, mw, mh = mosaic_bounds(positions, w, h)
    tol = TOL_SIGMA * sigma_pair
    donor = np.full((n, h, w), -1, np.int32)
    flags = np.full((n, h, w), UNKNOWN, np.uint8)
    an = np.array(list(range(0, n, max(1, analysis_stride))), np.int32)

    n_tiles = ((mh + tile - 1) // tile) * ((mw + tile - 1) // tile)
    done = 0
    for jy in range(0, mh, tile):
        th = min(tile, mh - jy)
        for jx in range(0, mw, tile):
            tw = min(tile, mw - jx)
            npix = th * tw
            vals = np.empty((n, npix), np.float32)
            valid = np.empty((n, npix), bool)
            for g in range(n):
                ox = mx0 + jx + positions[g, 0]
                oy = my0 + jy + positions[g, 1]
                patch = sample_at(shot.y(g), ox, oy, tw, th)
                gx = ox + np.arange(tw)
                gy = oy + np.arange(th)
                v = (((gy >= 1) & (gy <= h - 2))[:, None]
                     & ((gx >= 1) & (gx <= w - 2))[None, :]).reshape(-1)
                if bg_mask is not None:
                    # An observation only counts as evidence about the painting where the
                    # registration found that this frame's pixel moved WITH the painting.
                    # Value agreement alone cannot tell a painting from something large and slow
                    # in front of it: on the static camera shot it agreed on the cart.
                    ok = sample_at(bg_mask[g].astype(np.float32), ox, oy, tw, th,
                                   interp=cv2.INTER_NEAREST)
                    v = v & (ok.reshape(-1) > 0.5)
                valid[g] = v
                vals[g] = np.where(v, patch.reshape(-1), np.inf)

            sub, subv = vals[an], valid[an]
            order = np.argsort(sub, axis=0, kind='stable')
            svals = np.take_along_axis(sub, order, axis=0)
            svalid = np.take_along_axis(subv, order, axis=0)
            best_d, best_i = widest_agreeing(svals, svalid, tol)
            idx = np.arange(npix)
            lo = svals[best_i, idx]
            hi = svals[np.minimum(best_i + best_d - 1, svals.shape[0] - 1), idx]

            times = an[order]
            member_an = ((np.arange(svals.shape[0])[:, None] >= best_i[None, :])
                         & (np.arange(svals.shape[0])[:, None] < (best_i + best_d)[None, :]))
            mt = np.where(member_an, times, -1)
            mt.sort(axis=0)
            cnt = np.zeros(npix, np.int32)
            last = np.full(npix, -10 ** 6, np.int32)
            for r in range(mt.shape[0]):
                t = mt[r]
                take = (t >= 0) & (t - last >= spacing)
                cnt += take
                last = np.where(take, t, last)
            usable = (cnt >= min_spaced) & np.isfinite(lo)
            seen = valid.any(axis=0)

            # Membership is tested against the agreed value with a margin of real noise, not
            # against the cluster's extremes. The extremes are order statistics of a handful of
            # noisy samples, so a frame's own honest value falls outside them by grain alone
            # perhaps a quarter of the time; every such pixel then got fetched from a distant
            # frame instead, and the plate came out covered in salt and pepper speckle.
            margin = 1.5 * (tol / TOL_SIGMA)
            member = valid & (vals >= lo[None, :] - margin) & (vals <= hi[None, :] + margin)
            member &= usable[None, :]
            near = nearest_true(member)

            us = usable.reshape(th, tw)
            sn = seen.reshape(th, tw)
            for f in range(n):
                px0 = int(round(mx0 + jx + positions[f, 0]))
                py0 = int(round(my0 + jy + positions[f, 1]))
                i0, j0 = max(0, -px0), max(0, -py0)
                i1, j1 = min(tw, w - px0), min(th, h - py0)
                if i1 <= i0 or j1 <= j0:
                    continue
                nm = near[f].reshape(th, tw)[j0:j1, i0:i1]
                dst = donor[f, py0 + j0:py0 + j1, px0 + i0:px0 + i1]
                fl = flags[f, py0 + j0:py0 + j1, px0 + i0:px0 + i1]
                got = nm >= 0
                dst[got] = nm[got]
                fl[got] = KNOWN
                # observed by some frame but never agreed on: the background there was never
                # actually seen, which is a different thing from never being in shot
                fl[(~got) & sn[j0:j1, i0:i1]] = NEVER_CLEAR
            done += 1
            if progress:
                progress('agree', done, n_tiles)
    return donor, flags, dict(mosaic=(mx0, my0, mw, mh), tol=float(tol),
                              analysis_frames=int(len(an)))


def render(shot, positions, donor, flags, f):
    """Build frame f's plate by sampling each pixel's own donor frame. No blending anywhere.

    Every pixel is taken from exactly one source frame with a Catmull-Rom kernel, which is a
    resample of one drawing, never a mix of two.
    """
    h, w = shot.h, shot.w
    out = np.zeros((h, w, 3), np.uint16)
    d = donor[f]
    for g in np.unique(d[d >= 0]):
        sel = d == g
        ys, xs = np.nonzero(sel)
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        dxg = positions[g, 0] - positions[f, 0]
        dyg = positions[g, 1] - positions[f, 1]
        # Resample only this donor's own footprint, not the whole frame.
        #
        # The offset sign here is the one thing in this file that fails invisibly. Output pixel p
        # sits at painting coordinate p - position[f], which donor g shows at
        # p + (position[g] - position[f]), so the source must be read FORWARD by that amount.
        # warpAffine's translation moves the source the other way, hence the negation. Getting it
        # backwards is silent, because for the 83 percent of pixels whose donor is their own frame
        # the offset is zero and looks perfect; only pixels fetched from another frame, which is
        # precisely the occluded ones this whole stage exists for, come back sampled at twice the
        # wrong offset. It scored 12.72 dB against truth while the blind occluder sat untouched in
        # the output.
        m = np.float32([[1, 0, -(x0 + dxg)], [0, 1, -(y0 + dyg)]])
        wp = cv2.warpAffine(shot.bgr(int(g)).astype(np.float32), m, (x1 - x0, y1 - y0),
                            flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        sub = sel[y0:y1, x0:x1]
        out[y0:y1, x0:x1][sub] = np.clip(wp[sub] + 0.5, 0, 65535).astype(np.uint16)
    return out
