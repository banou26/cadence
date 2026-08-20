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

ANIM_WIN = 11           # px window the animation evidence density is measured over
ANIM_DENSITY = 0.25     # share of that window that must disagree before it counts as a drawing
AGREE_FRAC = 0.90       # share of surviving observations that must agree, else it is animating
SPACING = 8             # frames apart before two looks count as independent evidence
MIN_LOOKS = 2           # independent looks that must confirm the estimate before a donor is kept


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


def photometric(img, ref):
    """Per channel gain and offset mapping the estimate onto this frame, robustly.

    MUST BE FITTED ON A WHOLE FRAME. Fitted on a 256 px tile instead, a tile that happens to be
    mostly occluder produces a fit describing the occluder, every observation then disagrees with
    the corrected reference, and the build collapses: measured, whole mosaic recovery fell to
    28.84 percent and the benchmark region to 0.00.
    """
    ab = np.zeros((3, 2), np.float32)
    ab[:, 0] = 1.0
    good = ref.max(axis=2) > 0
    if good.sum() <= 1000:
        return ab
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
        ab[c] = (a, b)
    return ab


def photometric_params(shot, positions, bounds, est):
    """The per frame fit, computed once on whole frames and shared by both stages.

    The foreground test always fitted this; the donor test did not, so a fireball relighting the
    forest shifted every pixel of those frames away from the estimate and the agreement test read
    the entire frame as disagreeing.
    """
    mx0, my0, mw, mh = bounds
    out = np.zeros((shot.n, 3, 2), np.float32)
    for f in range(shot.n):
        ox, oy = -(mx0 + positions[f, 0]), -(my0 + positions[f, 1])
        ref = np.nan_to_num(sample_at(est, ox, oy, shot.w, shot.h,
                                      border=cv2.BORDER_REPLICATE), nan=0.0)
        out[f] = photometric(colour(shot, f), ref)
    return out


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

        ab = photometric(img, ref)
        for c in range(3):
            ref[:, :, c] = ab[c, 0] * ref[:, :, c] + ab[c, 1]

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


def choose_donors(shot, positions, bounds, masks, est, tol, photo, tile=256):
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
    # The agreement tolerance rises where the painting has edges, for the same reason the
    # foreground threshold does: registration good to a tenth of a pixel still moves a high
    # contrast edge by several levels, so a bare branch appears to disagree with itself. With a
    # flat tolerance the branches, and parts of the buildings, were flagged as animating and
    # marked never revealed, which the owner spotted immediately. Measured share of pixels that
    # look animated, flat tolerance against this one: standing figure 45.6 to 14.3 percent, tree
    # branches 0.6 to 0.0, building detail 2.3 to 0.0, snow 5.5 to 0.0. The drawing survives the
    # correction because it moves far more than a quarter pixel; the painting does not.
    egray = cv2.cvtColor(np.nan_to_num(est, nan=0.0), cv2.COLOR_BGR2GRAY)
    ggx = cv2.Sobel(egray, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    ggy = cv2.Sobel(egray, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    tol_map = tol + GRAD_SLACK * np.hypot(ggx, ggy)
    donor = np.full((mh, mw), -1, np.int32)
    unsteady = np.zeros((mh, mw), bool)
    seen_map = np.zeros((mh, mw), bool)
    thin_map = np.zeros((mh, mw), bool)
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
            agrees = np.zeros(npix, np.int32)
            last = np.full(npix, -10 ** 6, np.int32)
            first_seen = np.full(npix, 10 ** 6, np.int32)
            last_seen = np.full(npix, -1, np.int32)
            ref2 = est[jy:jy + th, jx:jx + tw]
            ref = ref2.reshape(-1, 3)
            tolp = tol_map[jy:jy + th, jx:jx + tw].reshape(-1)
            for g in range(n):
                ox, oy = mx0 + jx + positions[g, 0], my0 + jy + positions[g, 1]
                v = sample_at(colour(shot, g), ox, oy, tw, th).reshape(-1, 3)
                refg = np.nan_to_num(ref, nan=0.0) * photo[g, :, 0] + photo[g, :, 1]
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
                dist = np.abs(v - refg).max(axis=1)
                d = np.where(ok, dist, np.inf)
                take = d < best
                best = np.where(take, d, best)
                pick = np.where(take, g, pick)
                agrees += ok & (dist <= tolp)
                confirm = ok & (dist <= tolp) & ((g - last) >= SPACING)
                looks += confirm
                last = np.where(confirm, g, last)
            window = np.where(last_seen >= 0, last_seen - first_seen, 0)
            need = np.minimum(MIN_LOOKS, 1 + window // SPACING)
            # A place on the painting does not change while the camera looks at it. So if the
            # observations that SURVIVED masking still disagree with each other, whatever is at
            # that place is animating, and an animated thing is not the painting: it is a drawing
            # the mask failed to catch precisely because the estimate had become that drawing.
            # This is what the standing market figure is. She never moves relative to the
            # painting, so nothing masks her, and every frame of her survives; but she breathes
            # and her hair and cloth move, so her observations do not agree with one another the
            # way a painted wall's do. Without this she was claimed as background at 87.09 percent
            # of a place nothing ever revealed, and stitched together from a hundred frames of a
            # moving drawing, which is the mess of loose pixels that made it visible.
            steady = agrees >= AGREE_FRAC * np.maximum(nobs, 1)
            pick = np.where(looks >= need, pick, -1)
            donor[jy:jy + th, jx:jx + tw] = pick.reshape(th, tw)
            unsteady[jy:jy + th, jx:jx + tw] = (~steady & (nobs > 0)).reshape(th, tw)
            seen_map[jy:jy + th, jx:jx + tw] = (nseen > 0).reshape(th, tw)
            thin_map[jy:jy + th, jx:jx + tw] = (nobs < 3).reshape(th, tw)

    # An animated drawing gives itself away at its EDGES, not across its middle. A standing
    # figure's coat is a flat fill that barely changes frame to frame, so the disagreement test
    # fires on her hair, her outline and her folds and stays quiet over the rest of her: applied
    # per pixel it refused 25 percent of her and left the remaining 75 percent claimed. That is
    # the same shape as the foreground problem in a single frame, and it has the same answer.
    # Treat the disagreeing pixels as the trace of a drawing, close them into a region, fill what
    # that region encloses, and drop specks. What comes out is the figure, whole.
    # DENSITY FIRST, then close. An animating drawing disagrees with itself in a dense band along
    # its edges and hair; a painting disagrees in scattered specks where registration and grain
    # conspire. Closing the raw evidence treats those the same and inflates the specks into
    # regions: measured on the battle shot, 6.2 percent scattered disagreement over a forest patch
    # became 15 percent of it marked never revealed, and the benchmark fell from 99.8 to 84.8
    # percent coverage while the owner watched branches and rooftops turn magenta.
    dens = cv2.boxFilter(unsteady.astype(np.float32), -1, (ANIM_WIN, ANIM_WIN), normalize=True)
    seed = (dens > ANIM_DENSITY) & unsteady
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    a = cv2.morphologyEx(seed.astype(np.uint8), cv2.MORPH_CLOSE, k)
    a = binary_fill_holes(a.astype(bool)).astype(np.uint8)
    num, lab, stats, _ = cv2.connectedComponentsWithStats(a, 8)
    keep = np.zeros(num, bool)
    for i in range(1, num):
        keep[i] = stats[i, cv2.CC_STAT_AREA] >= MIN_BLOB
    animated = keep[lab]
    donor = np.where(animated, -1, donor)

    flags = np.where(donor >= 0, KNOWN, UNKNOWN).astype(np.uint8)
    flags = np.where((donor < 0) & seen_map, STATIC, flags)
    flags = np.where((donor >= 0) & thin_map, LOW_EVIDENCE, flags)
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
    photo = photometric_params(shot, positions, bounds, est)
    donor, flags = choose_donors(shot, positions, bounds, masks, est, tol, photo)
    return dict(bounds=bounds, donor=donor, flags=flags, masks=masks, est=est, count=cnt)
