"""Build ONE background image for the whole shot, then read every frame's plate out of it.

THE SHAPE OF IT. Alternate two questions until they agree:

  1. Given what we currently believe the painting is, WHICH PIXELS OF EACH FRAME are not it?
     Answered per frame, in that frame's own coordinates, so the answer can be cleaned up as
     geometry rather than as statistics: close the gaps, fill what an ink outline encloses, drop
     specks, grow the edge. That yields whole silhouettes instead of confetti.
  2. Given which pixels are not the painting, WHAT IS THE PAINTING? Answered per mosaic pixel
     from the observations that survive.

Three passes and the masks stop moving.

The estimate used inside the loop is never the output. The output is always one real observation
per mosaic pixel, chosen as the surviving observation closest to that estimate, with its frame
number recorded. The loop may use a computed value to DECIDE; the picture is made only of pixels
a camera recorded.

THE PAINTING IS NOT THE MEDIAN, IT IS THE LONGEST STINT. This is the change that matters and the
reason this file was rewritten. A median answers "what did most observations show here", and
wherever something in front of the painting holds a place for most of the frames that see it, the
answer is that thing. The estimate is then the occluder, the frames that show the real painting are
the pixels that DISAGREE with the estimate, and the E step deletes the only evidence there ever
was. Measured on the battle shot's disputed patch, over 93 observations per pixel: the median lands
8.42 levels from the truth on average and 26.19 levels in the 15.7 percent hard core, wrong by more
than 6 levels on 98.3 percent of core pixels.

What replaces it uses a property the occluder does not have. A place in the painting does not
change while the camera looks at it, so the painting appears as a STINT: a run of consecutive
observations, consecutive among the frames that see the place and are not already masked, that all
hold one value. Something moving in front holds a value only for as long as one flat part of it
happens to cover that place. Measured on those same pixels, the observations that agree with the
truth sit within 3.7 levels of each other while the rest are spread over 53.4, and the painting's
stint runs 12 to 25 observations long even where it is a minority. A minority is therefore exactly
as admissible as a majority, which is the whole point.

The estimate is the longest stint's mean, refined to the mean of every observation anywhere in the
shot that agrees with it, which brings the noise back down and picks up the other times the same
place was clear. Where no stint reaches two observations there is nothing to prefer and the median
is used, so the estimator degrades to the old one rather than to noise. Measured against the same
truth: mean error 2.30 levels instead of 8.42, and 5.49 instead of 26.19 in the hard core. On a
quiet control strip where the median was already right the two answers differ by 0.18 levels and by
more than 6 levels on 0.00 percent of pixels, so this is not a licence to mask less.

A SHARPER ESTIMATE IS A SHARPER OCCLUDER WHERE THE OCCLUDER NEVER LEFT, so the vouching rule below
is not optional decoration, it is the other half of this change. See choose_donors.

FIVE THINGS THIS FILE GETS WRONG IF YOU SIMPLIFY IT, each measured on this footage.

COLOUR, not luma. A white bear on snow, or a white coat against a pale wall, differs from the
painting by almost nothing in brightness, so a luma residual sees only the ink outline and the
flat interior stays under any threshold that does not also flag the entire forest. Whole bears
were then selected into the mosaic as if they were background. Chroma separates them at once.

THE THRESHOLD RISES WHERE THE PAINTING HAS EDGES. Registration good to a tenth of a pixel still
leaves a residual proportional to the local gradient, and a snowy forest is nothing but edges. A
fixed threshold flagged 38 percent of every frame, and the background it wrongly hid was then
reported as never revealed: those pixels were seen by 47 frames each and left unmasked in 0.03 of
them.

EVERY TOLERANCE IS IN UNITS OF THE SHOT'S OWN MEASURED NOISE. sigma_pair is 1.51 luma levels on the
battle shot, 0.83 on the market shot and 0.73 on the cart shot. A build that replaces
FG_SIGMA * sigma_pair or RUN_SIGMA * sigma_pair with a fixed level count is calibrated to whichever
shot it was written against; that substitution was tried and it claimed 94.18 percent of a
static-camera shot as recovered background with two characters rendered whole.

BRIGHTNESS IS FITTED PER FRAME before anything is compared. A fireball relighting the forest
lifts the whole frame away from the estimate, so the whole frame reads as foreground.

FILL WHAT THE OUTLINE ENCLOSES. Every anime drawing is bounded by a hard ink line, which is
exactly what a residual test does see, so whatever that line encloses belongs to the drawing.

WHAT THIS CANNOT DO, because it is a property of the footage and not of the code. Something that
never moves relative to the painting is never disoccluded, so nothing anywhere in the shot says
what is behind it. In a pan, a person standing still in the world crosses the frame at exactly
the background's rate. Those pixels come back marked STATIC: not removed, and not invented. The
one such figure in the market shot is measured in choose_donors and is NOT fully refused by this
build; read that docstring before believing the market recovery number.
"""
import cv2
import numpy as np
from scipy.ndimage import binary_fill_holes

from .plate import mosaic_bounds, sample_at            # noqa: E402

UNKNOWN, KNOWN, LOW_EVIDENCE, STATIC = 0, 1, 2, 3

ITERS = 3
FG_SIGMA = 4.0          # residual threshold, in units of the shot's own measured noise
FG_FLOOR = 3.0          # levels, so a quiet shot cannot make the threshold meaningless
GRAD_SLACK = 3.0        # levels of slack per unit gradient, about a quarter pixel of registration
MIN_BLOB = 400          # px, below this a residual region is noise rather than a drawing
GROW = 4                # px the foreground mask is grown by, for soft drawing edges
LEVEL = 257.0

RUN_SIGMA = 4.0         # a stint holds its value to this many noise sigma between observations
RUN_FLOOR = 5.0         # levels, the floor for a very quiet shot
RUN_DRIFT = 2.5         # tolerances of total walk a stint is allowed away from its own mean

SPACING = 8             # frames apart before two looks count as independent evidence
MIN_LOOKS = 2
COHERE_R = 7            # px, half the window the donor cost is averaged over
COHERE_MIN = 0.15       # share of that window that must be covered for the average to count
STRONG_DENSITY = 0.88   # share of the window cleared in the SAME frame for one look to suffice


def colour(shot, i):
    """Frame i as float32 BGR on the same 0 to 255 scale the luma and the thresholds use."""
    return shot.bgr(i).astype(np.float32) / LEVEL


def longest_stint(vals, valid, tol):
    """Per pixel, the longest run of consecutive observations that all hold one value.

    Returns its length and its mean value. One forward pass over time, vectorised across the
    pixels of the tile, so this costs one more pass than the median it replaces.

    A STEP IS COMPARED WITH THE PREVIOUS OBSERVATION, not with the stint's mean: the painting
    itself drifts slowly as the shot's lighting changes, and an anchored stint breaks every time
    it does (5.07 mean error against 2.30). BUT THE STINT MAY NOT WALK, or a smooth occluder
    drifting slowly across a place would count as one long stint, so a step must also stay within
    RUN_DRIFT tolerances of the running mean. That bound costs 0.01 levels on the benchmark
    (2.31 against 2.30) and removes the unbounded walk.
    """
    n, P, _ = vals.shape
    drift = RUN_DRIFT * tol
    cur_n = np.zeros(P, np.int32)
    cur_sum = np.zeros((P, 3), np.float32)
    best_n = np.zeros(P, np.int32)
    best_mean = np.zeros((P, 3), np.float32)
    prev = np.zeros((P, 3), np.float32)
    have = np.zeros(P, bool)
    for t in range(n):
        v = vals[t]
        ok = valid[t]
        mean = cur_sum / np.maximum(cur_n, 1)[:, None]
        cont = (have & ok & (cur_n > 0)
                & (np.abs(v - prev).max(axis=1) <= tol)
                & (np.abs(v - mean).max(axis=1) <= drift))
        cur_n = np.where(cont, cur_n + 1, np.where(ok, 1, cur_n))
        cur_sum = np.where(cont[:, None], cur_sum + v, np.where(ok[:, None], v, cur_sum))
        take = ok & (cur_n > best_n)
        best_n = np.where(take, cur_n, best_n)
        best_mean = np.where(take[:, None], cur_sum / np.maximum(cur_n, 1)[:, None], best_mean)
        prev = np.where(ok[:, None], v, prev)
        have = have | ok
    return best_n, best_mean


def estimate(shot, positions, bounds, masks, tol, tile=256):
    """Painting estimate in mosaic coordinates: the longest stint, refined by everything that
    agrees with it, and the median wherever no stint of two exists."""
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

            best_n, best_mean = longest_stint(vals, valid, tol)
            agree = valid & (np.abs(vals - best_mean[None]).max(axis=2) <= tol)
            na = agree.sum(axis=0)
            ref = np.where(na[:, None] > 0,
                           (vals * agree[:, :, None]).sum(axis=0) / np.maximum(na, 1)[:, None],
                           best_mean)

            weak = best_n < 2
            if weak.any():
                idx = np.maximum((nvalid - 1) // 2, 0)
                for c in range(3):
                    v = np.where(valid, vals[:, :, c], np.inf)
                    v.sort(axis=0)
                    med = np.take_along_axis(v, idx[None, :], axis=0)[0]
                    ref[:, c] = np.where(weak, med, ref[:, c])
            ref = np.where((nvalid > 0)[:, None], ref, np.nan)

            est[jy:jy + th, jx:jx + tw] = ref.reshape(th, tw, 3)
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


def choose_donors(shot, positions, bounds, masks, est, tol, tile=256):
    """One real observation per mosaic pixel: the surviving one closest to the estimate, AND ONLY
    WHERE SEPARATE LOOKS CONFIRM IT.

    WHY THE VOUCHING DECIDES THE DONOR AND NOT MERELY THE FLAG. The stint estimator is sharp where
    a median was a smear, and that cuts both ways: where something large and flat never left, the
    estimate becomes that thing in full detail, it then matches its own frames exactly, nothing
    masks it, and the plate claims it as background with MORE confidence than the median build had.
    Measured on the battle shot's bear head, a region every frame that sees it shows covered:
    recovery went 56.5 to 68.3 percent purely from the estimator getting sharper. So a build that
    takes the estimator without this rule is worse than the median build at the one thing the flag
    map exists to be honest about.

    WHAT SEPARATES THE TWO CASES IS WHEN THE AGREEING OBSERVATIONS HAPPENED, not what they showed.
    Measured per pixel over the observation stack, mean and 10th percentile:

        place                      observations   longest stint   spaced looks   agreeing span
        battle disputed patch          93.0        33.3 (p10 22)   8.00 (p10 5)   77.2 frames
        battle forest, occluded       100.0        15.4 (p10 11)   4.88 (p10 3)   66.6 frames
        battle clear sky              100.0        74.5 (p10 46)  11.96 (p10 12)  90.0 frames
        battle bear head, NEVER        29.6         8.3 (p10  3)   2.10 (p10 1)   14.1 frames

    A place that was really revealed is seen again every time the camera comes back to it. A thing
    that crosses supports its own value for as long as it is there and no longer. So a donor is
    kept only when MIN_LOOKS observations at least SPACING frames apart agree with the estimate.
    Both constants are cadence/plate.py's own, derived there from the grain autocorrelation of this
    source (0.75 at lag 1, 0.06 by lag 8) rather than from any result in this file.

    The requirement scales down with the window the camera actually gave the place, so a pixel that
    only ever sat in shot for a few frames is not punished for the camera's path.

    A PIXEL THAT FAILS GETS NO DONOR AND IS FLAGGED STATIC, so it is a hole in the picture and its
    area is reported. The alternative, keeping the donor and demoting the flag, was measured and is
    dishonest in the only way that matters: the flag map refused 75 percent of that bear head while
    mosaic.png still painted 73 percent of it, against 59 percent for the median build. The refusal
    has to reach the picture or it is not a refusal.

    LOW_EVIDENCE now means one thing only: vouched for, but by fewer than 3 surviving observations.
    That is the thin data at the ends of the pan, and it keeps its donor.

    WHAT THIS RULE DOES NOT CATCH, measured. The market shot's walking figure keeps pace with the
    pan, so her pixels give 5.74 spaced looks (p10 3) over a 50.8 frame span, which is indistinct
    from the battle shot's genuinely recovered occluded forest at 4.88 (p10 3) over 66.6 frames.
    No threshold on this statistic refuses her without also refusing that forest. She is claimed.
    """
    mx0, my0, mw, mh = bounds
    n, h, w = shot.n, shot.h, shot.w
    donor = np.full((mh, mw), -1, np.int32)
    flags = np.full((mh, mw), UNKNOWN, np.uint8)
    ksz = (2 * COHERE_R + 1, 2 * COHERE_R + 1)
    for jy in range(0, mh, tile):
        th = min(tile, mh - jy)
        for jx in range(0, mw, tile):
            tw = min(tile, mw - jx)
            npix = th * tw
            best = np.full(npix, np.inf, np.float32)
            pick = np.full(npix, -1, np.int32)
            nobs = np.zeros(npix, np.int32)
            nseen = np.zeros(npix, np.int32)
            looks = np.zeros(npix, np.int32)
            strong = np.zeros(npix, bool)
            last = np.full(npix, -10 ** 6, np.int32)
            first_seen = np.full(npix, 10 ** 6, np.int32)
            last_seen = np.full(npix, -1, np.int32)
            ref = est[jy:jy + th, jx:jx + tw].reshape(-1, 3)
            for g in range(n):
                ox, oy = mx0 + jx + positions[g, 0], my0 + jy + positions[g, 1]
                v = sample_at(colour(shot, g), ox, oy, tw, th).reshape(-1, 3)
                gx, gy = ox + np.arange(tw), oy + np.arange(th)
                inside = (((gy >= 1) & (gy <= h - 2))[:, None]
                          & ((gx >= 1) & (gx <= w - 2))[None, :]).reshape(-1)
                nseen += inside
                first_seen = np.where(inside, np.minimum(first_seen, g), first_seen)
                last_seen = np.where(inside, g, last_seen)
                keep = sample_at((~masks[g]).astype(np.float32), ox, oy, tw, th,
                                 interp=cv2.INTER_NEAREST).reshape(-1) > 0.5
                ok = inside & keep
                nobs += ok
                dist = np.abs(v - ref).max(axis=1)
                # SPATIAL COHERENCE. Choosing each pixel's donor on its own stitches the plate
                # out of a hundred frames at random: measured, 90.9 percent of neighbouring
                # mosaic pixels disagreed about which frame they came from. Where the painting is
                # genuinely static that is invisible, since every frame shows the same thing.
                # Where it is not, the pieces come from drawings that differ, and the result is a
                # mess of loose pixels. So the cost is averaged over a window before the argmin,
                # which makes a neighbourhood settle on one frame unless a pixel has a strong
                # private reason to differ. The average counts only observations that actually
                # cover each pixel, so a donor still cannot be chosen for a pixel it does not
                # reach.
                okf = ok.reshape(th, tw).astype(np.float32)
                cs = cv2.boxFilter(np.where(ok, dist, 0.0).astype(np.float32).reshape(th, tw),
                                   -1, ksz, normalize=False)
                ws = cv2.boxFilter(okf, -1, ksz, normalize=False)
                smooth = np.where(ws > COHERE_MIN * ksz[0] * ksz[1],
                                  cs / np.maximum(ws, 1e-6), np.float32(np.inf)).reshape(-1)
                d = np.where(ok, smooth, np.inf)
                take = d < best
                best = np.where(take, d, best)
                pick = np.where(take, g, pick)
                confirm = ok & (dist <= tol) & ((g - last) >= SPACING)
                looks += confirm
                last = np.where(confirm, g, last)
                # A REVEAL CORROBORATED IN SPACE COUNTS AS MUCH AS ONE CORROBORATED IN TIME.
                # Demanding two separate looks throws away background that the shot only ever
                # uncovers once: measured on a patch the owner found, 49.1 percent of the pixels
                # reported never revealed were in fact clear in at least one frame, with frame 61
                # alone clearing 493 of them together. One pixel matching by chance is a
                # coincidence; several hundred adjacent pixels clearing and agreeing in the same
                # frame is a disocclusion. So a single look also suffices when most of that
                # pixel's neighbourhood was cleared and agreed in the SAME frame.
                cd = cv2.boxFilter((ok & (dist <= tol)).reshape(th, tw).astype(np.float32),
                                   -1, ksz, normalize=True).reshape(-1)
                strong |= (ok & (dist <= tol) & (cd > STRONG_DENSITY))
            window = np.where(last_seen >= 0, last_seen - first_seen, 0)
            need = np.minimum(MIN_LOOKS, 1 + window // SPACING)
            pick = np.where((looks >= need) | strong, pick, -1)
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
    tol = max(RUN_SIGMA * sigma_pair, RUN_FLOOR)
    masks, est, cnt = None, None, None
    votes = np.zeros((shot.n, shot.h, shot.w), np.uint8)
    for it in range(iters):
        est, cnt = estimate(shot, positions, bounds, masks, tol)
        masks = foreground_masks(shot, positions, bounds, est, sigma_pair)
        votes += masks
        if progress:
            progress('foreground %.1f%% (stint tol %.2f)' % (100 * masks.mean(), tol),
                     it + 1, iters)
    masks = votes >= (iters + 1) // 2
    if progress:
        progress('agreed foreground %.1f%%' % (100 * masks.mean()), iters, iters)
    est, cnt = estimate(shot, positions, bounds, masks, tol)
    donor, flags = choose_donors(shot, positions, bounds, masks, est, tol)
    return dict(bounds=bounds, donor=donor, flags=flags, masks=masks, est=est, count=cnt)
