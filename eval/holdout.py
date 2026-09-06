#!/usr/bin/env python3
"""Score the whole 24-to-60 chain against frames it was never shown.

    ./py eval/holdout.py <shot-dir> <motion-dir> [--out work/eval/holdout] [--iters N]

THE PROTOCOL. Drop every odd frame of a real shot, run the full pipeline (mosaic, hold,
convert) on the surviving even frames, render at DOUBLE rate so every output lands exactly on
an original frame's time, and compare each reconstructed ODD frame against the real photographed
frame the pipeline never saw. No hand-made ground truth, no eyeballing: the source itself is the
referee, and every artifact class caught by eye so far (black holes, wrong-content fill lines,
sawtooth jitter) shows up as a coherent blob of error against the held-out frame.

WHY THE PROTOCOL IS SELF-CONSISTENT. Wherever the held-out frame shows BACKGROUND, the
reconstruction must match it to grain level: the camera position at that instant is real, the
painting is the same painting, and the odd frames were never inputs, so agreement there is
evidence about the pipeline and nothing else. Wherever the held-out frame shows the CHARACTER,
no photographed background exists at all (that is exactly why the plate has holes), so those
pixels are excluded rather than scored: a fill there cannot be judged against anything, and the
character's own pixels are judged by cadence, not equality, since the held-out instant may carry
a drawing that exists in neither neighbour.

JURISDICTION COMES FROM THE SOURCE, NOT FROM MASKS. A pixel is judged only where the held-out
frame AGREES with a kept input frame under the solved camera: there the truth is proven
reproducible from what the pipeline was given, so any reconstruction error is a genuine
artifact. Where it agrees with no input (a drawing existing only at that instant, a
never-photographed strip) no ground truth exists and the pixel is out of jurisdiction by
construction. Masks were tried first and failed both ways: they under-cover parked world-held
characters, which ARE plate, and their dilation shielded the very band every fill artifact so
far has lived in.

WHAT IS SCORED, per held-out frame, inside jurisdiction and outside our own drawing's band:
  aligned MAE     after removing the camera model's own error: the reconstruction is rendered at
                  the midpoint camera and the truth at the solved position, so recon is warped by
                  the difference first. The raw midpoint gap is reported separately as the path's
                  nonlinearity, which is a statement about the camera solve, not about pixels.
  artifact blobs  connected regions of |diff| above THR (default max(8 sigma, 10 levels)) of at
                  least MIN_BLOB px. This is the automated version of the owner's eye: the fill
                  lines measured 20 to 80 levels, an order above grain.
  edge strip      the judged pixels inside our drawing's dilated band, where the EDGE fill holds
                  frame-2i content by design: reported so it can be tracked, never gated.
  verdict         FAIL if any odd frame carries an artifact blob above --fail-blob px, or its
                  aligned background MAE exceeds --fail-mae sigma. The worst frames are written
                  as truth|recon|diff strips next to the report, so a failure is inspectable
                  without re-running anything.

The even output frames are scored too, as a renderer-only control: they reconstruct frames the
pipeline DID see, so an artifact there is a rendering bug with no interpolation involved.
"""
import argparse
import json
import os
import subprocess
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cadence import mosaic as M                  # noqa: E402
from cadence.hold import measure, tighten        # noqa: E402
from cadence.shot import Shot, warp              # noqa: E402

IN_FPS = 24000.0 / 1001.0
MIN_BLOB = 64
BORDER = 48


def luma(img16):
    return (img16.astype(np.float32) @ np.array([0.0722, 0.7152, 0.2126], np.float32)) / 257.0


def build_even(shot_dir, out_root, tag):
    src = sorted(f for f in os.listdir(shot_dir) if f.endswith('.png'))
    even_dir = os.path.join(out_root, tag)
    os.makedirs(even_dir, exist_ok=True)
    names = src[::2]
    for i, nm in enumerate(names):
        dst = os.path.join(even_dir, 'f%05d.png' % i)
        if not os.path.exists(dst):
            os.symlink(os.path.abspath(os.path.join(shot_dir, nm)), dst)
    return even_dir, len(names)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('shot')
    ap.add_argument('motion', help='the FULL shot motion dir, e.g. work/motion')
    ap.add_argument('--out', default='work/eval/holdout')
    ap.add_argument('--iters', type=int, default=M.ITERS)
    ap.add_argument('--thr-sigma', type=float, default=8.0)
    ap.add_argument('--fail-blob', type=int, default=300)
    ap.add_argument('--fail-mae', type=float, default=3.0)
    ap.add_argument('--keep', type=int, default=6, help='worst frames to write as strips')
    args = ap.parse_args()

    full = Shot(args.shot)
    m = json.load(open(os.path.join(args.motion, full.tag, 'motion.json')))
    pos = np.array(m['positions'][0], np.float64)
    maes = [p[0]['mae'] for p in m['per_pair'] if p[0]['mae'] == p[0]['mae']]
    sigma = float(np.median(maes)) * 1.2533
    thr = max(args.thr_sigma * sigma, 10.0)

    tag = full.tag + '-h2'
    root = os.path.join(args.out, full.tag)
    os.makedirs(root, exist_ok=True)
    even_dir, ne = build_even(args.shot, root, tag)
    pos_even = pos[::2].copy()
    print('%s: %d frames -> %d even, sigma %.2f levels, artifact thr %.1f'
          % (full.tag, full.n, ne, sigma, thr))

    # the pipeline, on the half-rate shot only
    mosaic_dir = os.path.join(root, 'mosaic')
    npz = os.path.join(mosaic_dir, 'mosaic.npz')
    if not os.path.exists(npz):
        even = Shot(even_dir)
        r = M.build(even, pos_even, sigma, iters=args.iters,
                    progress=lambda w, i, t: print('  pass %d/%d: %s' % (i, t, w), flush=True))
        os.makedirs(mosaic_dir, exist_ok=True)
        np.savez_compressed(npz, donor=r['donor'], flags=r['flags'],
                            bounds=np.array(r['bounds']), positions=pos_even,
                            masks=np.packbits(r['masks'], axis=-1),
                            mask_shape=np.array(r['masks'].shape))
        screen, tracks = measure(even, pos_even, r['masks'], sigma)
        paste = tighten(even, pos_even, tuple(r['bounds']), r['donor'], screen, sigma) \
            if screen.any() else screen
        np.savez_compressed(os.path.join(mosaic_dir, 'hold.npz'),
                            screen=np.packbits(screen, axis=-1),
                            paste=np.packbits(paste, axis=-1),
                            mask_shape=np.array(screen.shape),
                            report=np.array(json.dumps(tracks)))
        mdir = os.path.join(root, 'motion', tag)
        os.makedirs(mdir, exist_ok=True)
        json.dump({'positions': [pos_even.tolist()],
                   'per_pair': [[{'mae': sigma / 1.2533}]]}, open(os.path.join(mdir, 'motion.json'), 'w'))

    recon_dir = os.path.join(root, 'recon')
    if not os.path.exists(os.path.join(recon_dir, 'o%05d.png' % (2 * (ne - 1) - 2))):
        # fps a hair under double, so an even output's source index k/2 cannot round DOWN a ulp
        # and silently hold the previous drawing at t=1; production never lands on exact times
        subprocess.run([sys.executable, 'tools/convert.py', even_dir, mosaic_dir, recon_dir,
                        '--fps', repr(2 * IN_FPS * (1 - 1e-9)),
                        '--motion', os.path.join(root, 'motion')], check=True)

    # scoring
    z = np.load(npz)
    sh = tuple(z['mask_shape'])
    masks_even = np.unpackbits(z['masks'], axis=-1)[..., :sh[2]].astype(bool)
    hz = np.load(os.path.join(mosaic_dir, 'hold.npz'))
    hsh = tuple(hz['mask_shape'])
    paste_even = np.unpackbits(hz['paste'], axis=-1)[..., :hsh[2]].astype(bool)
    rows = []
    for k in range(2 * (ne - 1) - 1):
        rp = os.path.join(recon_dir, 'o%05d.png' % k)
        img = cv2.imread(rp, cv2.IMREAD_UNCHANGED)
        recon = luma(img)
        truth = full.y(k)
        odd = k % 2 == 1
        i0 = k // 2
        cam_recon = (pos_even[i0] + pos_even[min(i0 + 1, ne - 1)]) / 2 if odd else pos[k]
        drift = pos[k] - cam_recon
        aligned = warp(recon, drift[0], drift[1])

        # JURISDICTION FROM THE SOURCE ITSELF, no masks in the verdict. A pixel is judged only
        # where the truth frame AGREES with a kept input frame under the solved camera: there
        # the truth is proven reproducible from what the pipeline was given, so any recon error
        # is a genuine artifact. Where truth agrees with no input (a drawing that exists only at
        # the held-out instant, a never-photographed strip), no ground truth exists and the
        # pixel is out of jurisdiction automatically. Masks were tried first and failed both
        # ways: they under-cover parked world-held characters (which ARE plate) and their
        # dilation shielded the very band every fill artifact lived in.
        neigh = (k - 1, k + 1) if odd else (k,)
        judged = np.zeros(truth.shape, bool)
        for j in neigh:
            dj = pos[k] - pos[j]
            judged |= np.abs(truth - warp(full.y(j), dj[0], dj[1])) <= thr
        judged = cv2.erode(judged.astype(np.uint8),
                           cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))).astype(bool)

        # our own drawing plus its edge strip: held by design, reported, never gated
        step = float(np.hypot(*(pos[min(k + 1, full.n - 1)] - pos[max(k - 1, 0)]))) / 2 + 2
        rad = 2 * (int(np.ceil(step)) + 8) + 1
        kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (rad, rad))
        own = paste_even[i0].copy()
        for j in (i0 - 1, i0, i0 + 1):
            if 0 <= j < ne:
                dj = cam_recon - pos_even[j]
                own |= np.roll(np.roll(masks_even[j], int(round(dj[1])), axis=0),
                               int(round(dj[0])), axis=1)
        own = cv2.dilate(own.astype(np.uint8), kern).astype(bool)

        keep = judged & ~own
        keep[:BORDER] = keep[-BORDER:] = False
        keep[:, :BORDER] = keep[:, -BORDER:] = False
        zone = judged & own
        zone[:BORDER] = zone[-BORDER:] = False
        zone[:, :BORDER] = zone[:, -BORDER:] = False

        diff = np.abs(truth - aligned)
        wrong = diff > thr
        if odd:
            # a held-out instant may carry a drawing the inputs place one instant later: the
            # source redrew AT k, and a converter fed only even frames cannot know that. So a
            # mismatch is excused when the recon's content is itself a real neighbouring input's
            # content, under the camera warp (background, world holds) or without it (screen
            # holds). An artifact is content from NOWHERE: matching neither the truth nor any
            # adjacent real frame.
            excused = np.zeros_like(wrong)
            for j in (k - 1, k + 1):
                nb = full.y(j)
                dj = cam_recon - pos[j]
                excused |= np.abs(recon - warp(nb, dj[0], dj[1])) <= thr
                excused |= np.abs(recon - nb) <= thr
            wrong &= ~excused
        bad = (wrong & keep).astype(np.uint8)
        nb, lab, stats, _ = cv2.connectedComponentsWithStats(bad, 8)
        blobs = stats[1:, cv2.CC_STAT_AREA]
        blobs = blobs[blobs >= MIN_BLOB]
        rows.append(dict(k=k, odd=odd, mae=float(diff[keep].mean()),
                         drift=float(np.hypot(*drift)),
                         art=int(blobs.sum()), biggest=int(blobs.max()) if len(blobs) else 0,
                         strip_mae=float(diff[zone].mean()) if zone.any() else 0.0,
                         strip_px=int(zone.sum())))

    for parity, name in ((True, 'held-out ODD frames'), ((False), 'seen EVEN frames (renderer control)')):
        rs = [r for r in rows if r['odd'] == parity]
        mae = np.array([r['mae'] for r in rs])
        art = np.array([r['art'] for r in rs])
        print('%s: %d frames' % (name, len(rs)))
        print('  bg MAE levels: p50 %.2f p90 %.2f max %.2f (grain sigma %.2f)'
              % (*np.percentile(mae, [50, 90, 100]), sigma))
        print('  artifact px: p50 %d p90 %d max %d; frames with any blob: %d'
              % (*np.percentile(art, [50, 90, 100]).astype(int), int((art > 0).sum())))
        if parity:
            drift = np.array([r['drift'] for r in rs])
            print('  camera midpoint vs solved path: p50 %.2f px, max %.2f px'
                  % (np.median(drift), drift.max()))
        if rs and 'strip_mae' in rs[0]:
            sm = np.array([r['strip_mae'] for r in rs])
            print('  edge strip (held by design, not gated): MAE p50 %.2f p90 %.2f levels, '
                  'about %d px per frame' % (np.percentile(sm, 50), np.percentile(sm, 90),
                                             int(np.mean([r['strip_px'] for r in rs]))))

    odd_rows = [r for r in rows if r['odd']]
    failures = [r for r in odd_rows
                if r['biggest'] > args.fail_blob or r['mae'] > args.fail_mae * sigma]
    worst = sorted(odd_rows, key=lambda r: -(r['biggest'] + r['mae'] * 100))[:args.keep]
    for r in worst:
        img = cv2.imread(os.path.join(recon_dir, 'o%05d.png' % r['k']), cv2.IMREAD_UNCHANGED)
        recon = luma(img)
        truth = full.y(r['k'])
        d = np.clip(np.abs(truth - recon) * 4, 0, 255).astype(np.uint8)
        strip = np.concatenate([(truth * 257).astype(np.uint16),
                                (recon * 257).astype(np.uint16),
                                d.astype(np.uint16) * 257], axis=1)
        cv2.imwrite(os.path.join(root, 'worst-f%05d.png' % r['k']),
                    (strip / 257).astype(np.uint8))
    print('worst frames (frame, bgMAE, artifact px, biggest blob):')
    for r in worst:
        print('  f%05d  %.2f  %6d  %6d' % (r['k'], r['mae'], r['art'], r['biggest']))
    print('VERDICT: %s (%d of %d held-out frames failed; --fail-blob %d px, --fail-mae %.1f sigma)'
          % ('FAIL' if failures else 'PASS', len(failures), len(odd_rows),
             args.fail_blob, args.fail_mae))
    json.dump(dict(tag=full.tag, sigma=sigma, thr=thr, rows=rows,
                   failed=[r['k'] for r in failures]),
              open(os.path.join(root, 'report.json'), 'w'))


if __name__ == '__main__':
    main()
