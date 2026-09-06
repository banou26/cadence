"""Which space the source holds each drawing in between redraws: world or screen.

The source itself uses two different holds, and the converter has to reproduce the one each
drawing actually got. A drawing painted into the scene (a bystander, a parked cart) is carried
WITH the camera: between its redraws the cel slides at exactly the camera step. A drawing the
camera is following (street-busy's foreground group) is held ON SCREEN: the background slides
under it and the cel does not move a pixel until the next redraw. Rendering a screen-held
drawing with a world hold makes it drift with the background for a whole source-frame interval
and snap back at the next, a sawtooth at 24 Hz with the camera's per-frame travel as amplitude,
which on street-busy is 11.5 px over 17 percent of the frame.

Measured on the two anchor shots (probes/probe_hold_space.py, 2026-08-27): market-pan's tracks
are world on every decisive pair (65 world, 0 screen on the big track, cadence redraw x1 world
x2); street-busy's big track is screen on 113 decisive pairs against 4, camera at 11.5 px per
frame throughout. The control that makes the verdict trustworthy runs in the same pass: the mask
COMPLEMENT is world-held by definition, and it reads world on every decisive panning pair of
both shots (93 and 78, zero screen), so the test separates the hypotheses within a single shot.

THE TEST, per foreground component per adjacent pair: masked highpass MAE of frame t against
frame t+1 under shift zero (screen) and under shift by the solved camera step (world), winner
only when below DECISIVE times the loser. Both failing is a redraw pair, a camera step under
MIN_CAM px distinguishes nothing, and a flat cel interior ties (no highpass texture under the
eroded mask); none of those three votes. Components chain into tracks by screen overlap, and a
track's hold is the majority of its decisive votes, world when it has none, since world is the
established behaviour and the two holds render identically wherever no pair could tell them
apart. A track whose minority side still carries more than a third of its decisive votes is
reported as AMBIGUOUS so a caller can refuse instead of guessing.
"""
import cv2
import numpy as np
from scipy.ndimage import binary_fill_holes

from .mosaic import FG_FLOOR, FG_SIGMA, GRAD_SLACK, colour
from .plate import render_at
from .shot import LEVEL, highpass, warp

MIN_AREA = 1500      # px, component floor
ERODE = 7            # px kernel, keeps the measurement off the mixed cel edge
MIN_ERODED = 400
DECISIVE = 0.7       # winner must be below this share of the loser
MIN_CAM = 0.5        # px, below this the hypotheses are the same measurement
REDRAW_X = 3.0       # min MAE above this multiple of shot noise means a new drawing
AMBIGUOUS = 1 / 3    # minority share of decisive votes above this refuses a clean verdict


def _components(mask):
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    return [(lab == i, stats[i, cv2.CC_STAT_AREA])
            for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= MIN_AREA]


def measure(shot, positions, masks, noise, progress=None):
    """Per-track hold verdicts plus a per-frame screen-held mask.

    Returns (screen, tracks): screen is (n, h, w) bool, True where the drawing must be pasted at
    its source position rather than carried by the camera; tracks is a list of per-track dicts
    with the vote counts, the chosen hold, and the ambiguity flag.
    """
    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ERODE, ERODE))
    redraw_thr = REDRAW_X * noise

    tracks = {}
    members = {}         # tid -> [(t, mask)]
    prev, next_id = [], 0
    hp1 = highpass(shot.y(0))
    for t in range(shot.n - 1):
        hp0, hp1 = hp1, highpass(shot.y(t + 1))
        d = positions[t + 1] - positions[t]
        hp1w = warp(hp1, -d[0], -d[1])
        cur = []
        for m, area in _components(masks[t]):
            tid = next((pid for pm, pid in prev
                        if (m & pm).sum() > 0.3 * min(m.sum(), pm.sum())), None)
            if tid is None:
                tid, next_id = next_id, next_id + 1
                tracks[tid] = dict(screen=0, world=0, pairs=0, area=0, t0=t, t1=t)
                members[tid] = []
            tr = tracks[tid]
            tr['t1'] = t + 1
            tr['pairs'] += 1
            tr['area'] = max(tr['area'], int(area))
            members[tid].append((t, m))
            cur.append((m, tid))

            em = cv2.erode(m.astype(np.uint8), kern).astype(bool)
            if em.sum() < MIN_ERODED:
                continue
            mae_s = float(np.abs(hp0[em] - hp1[em]).mean())
            mae_w = float(np.abs(hp0[em] - hp1w[em]).mean())
            if min(mae_s, mae_w) > redraw_thr or np.hypot(*d) < MIN_CAM:
                continue
            if mae_s < DECISIVE * mae_w:
                tr['screen'] += 1
            elif mae_w < DECISIVE * mae_s:
                tr['world'] += 1
        prev = cur
        if progress:
            progress(t)

    screen = np.zeros((shot.n,) + masks.shape[1:], bool)
    out = []
    for tid, tr in sorted(tracks.items(), key=lambda kv: -kv[1]['area']):
        decisive = tr['screen'] + tr['world']
        hold = 'screen' if tr['screen'] > tr['world'] else 'world'
        ambiguous = decisive > 0 and min(tr['screen'], tr['world']) > AMBIGUOUS * decisive
        if hold == 'screen':
            for t, m in members[tid]:
                screen[t] |= m
        out.append(dict(tr, id=tid, hold=hold, ambiguous=bool(ambiguous)))
    return screen, out


def tighten(shot, positions, bounds, donor, screen, sigma_pair, progress=None):
    """The screen-held pixels restricted to the drawing itself plus a soft-edge margin.

    The mosaic's masks overhang the drawing: the residual is blurred, closed and then grown by
    GROW px, which is right for keeping soft edges OUT of the plate and wrong for pasting a
    drawing IN. Everything in the overhang is frame-n background at frame-n camera phase, and
    pasted over the interpolated camera it reads as an aura around every screen-held character,
    about 10 px of background that disagrees with the background it sits on.

    So the paste mask is recomputed against the exact plate render at the frame's own camera
    position, with the same residual thresholds the mosaic uses and NO grow, closed and
    hole-filled so the drawing stays solid, then dilated 2 px for the anti-aliased cel edge and
    clipped back to the mosaic's mask. Where the plate is unknown the residual cannot testify
    and the pixel stays foreground, which costs nothing: the alternative there was a hole. Note
    an interior pixel whose colour matches the plate within the threshold may paste from the
    plate instead of the cel; that is imperceptible by construction, since the two agree within
    noise, and the close-and-fill keeps it rare.
    """
    base = max(FG_SIGMA * sigma_pair, FG_FLOOR)
    close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    edge_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    paste = np.zeros_like(screen)
    for f in range(shot.n):
        if not screen[f].any():
            continue
        ref16, known = render_at(shot, positions, bounds, donor,
                                 positions[f, 0], positions[f, 1], shot.w, shot.h)
        ref = ref16.astype(np.float32) / LEVEL
        img = colour(shot, f)

        good = known & (ref.max(axis=2) > 0)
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

        m = ((res > thr) | ~known).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, close_k)
        m = binary_fill_holes(m.astype(bool)).astype(np.uint8)
        paste[f] = (cv2.dilate(m, edge_k) > 0) & screen[f]
        if progress:
            progress(f)
    return paste
