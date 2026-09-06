"""Screen/world segmentation from observed motion evidence, independent of old masks."""
import argparse
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import breadth_first_order, maximum_flow

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cadence.shot import Shot, warp


def graphcut(image, score, smooth=4.0):
    """Minimize binary screen/world costs with color-edge-weighted grid regularity."""
    h, w = score.shape
    count = h * w
    ids = np.arange(count, dtype=np.int32).reshape(h, w)
    a = np.concatenate((ids[:, :-1].ravel(), ids[:-1].ravel()))
    b = np.concatenate((ids[:, 1:].ravel(), ids[1:].ravel()))
    differences = image.reshape(-1, 3)[a] - image.reshape(-1, 3)[b]
    edge2 = np.sum(differences ** 2, axis=1)
    pair = (smooth * np.exp(-edge2 / (2 * 12 ** 2)) + .02)
    nodes = ids.ravel()
    source, sink = count, count + 1
    rows = np.concatenate((a, b, np.full(count, source), nodes))
    cols = np.concatenate((b, a, nodes, np.full(count, sink)))
    capacities = np.concatenate((pair, pair, np.maximum(score.ravel(), 0), np.maximum(-score.ravel(), 0)))
    network = coo_matrix((np.maximum(0, np.round(capacities * 100)).astype(np.int32), (rows, cols)), shape=(count + 2, count + 2)).tocsr()
    result = maximum_flow(network, source, sink)
    residual = network - result.flow
    residual.data = np.maximum(residual.data, 0)
    residual.eliminate_zeros()
    reachable = breadth_first_order(residual, source, directed=True, return_predecessors=False)
    mask = np.zeros(count + 2, bool)
    mask[reachable] = True
    return mask[:count].reshape(h, w)


def run(tag, frame, scale, smooth, out):
    """Write evidence and binary segmentation for one source frame."""
    start = time.time()
    shot = Shot(f"work/shots/{tag}")
    pos = np.asarray(json.loads(Path(f"work/motion/{tag}/motion.json").read_text())["positions"][0])
    size = (round(shot.w * scale), round(shot.h * scale))
    def read(n):
        return cv2.resize(shot.bgr(n).astype(np.float32) / 257, size, interpolation=cv2.INTER_AREA)
    source = read(frame)
    es, ew = [], []
    for n in range(max(0, frame - 3), min(shot.n, frame + 4)):
        if n == frame or np.linalg.norm(pos[n] - pos[frame]) < 1:
            continue
        other = read(n)
        d = (pos[frame] - pos[n]) * scale
        aligned = warp(other, *d)
        es.append(cv2.GaussianBlur(np.abs(source - other).max(axis=2), (0, 0), .7))
        ew.append(cv2.GaussianBlur(np.abs(source - aligned).max(axis=2), (0, 0), .7))
    if not es:
        screen = np.full(source.shape[:2], 100, np.float32)
        world = screen.copy()
    else:
        screen = np.min(es, axis=0)
        world = np.min(ew, axis=0)
    # Flat regions contribute almost nothing; evidence is strongest at matching line work.
    floor = max(1., float(np.percentile(np.minimum(world, screen), 30)) * 1.5)
    clean_screen = np.maximum(screen - floor, 0)
    clean_world = np.maximum(world - floor, 0)
    score = np.clip((clean_world - clean_screen) / (2 + np.minimum(world, screen)), -6, 6)
    score *= np.exp(-np.minimum(world, screen) / 8)
    score -= .01
    score[:5] = score[-5:] = -.5
    score[:, :5] = score[:, -5:] = -.5
    mask = graphcut(source, score, smooth)
    overlay = source.copy()
    overlay[mask] = .6 * overlay[mask] + .4 * np.array([30, 200, 255])
    heat = cv2.applyColorMap(np.clip(score * 20 + 128, 0, 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    panel = np.concatenate((source, heat, overlay), axis=1).astype(np.uint8)
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{tag}-f{frame:05d}-s{smooth:g}"
    cv2.imwrite(str(out / f"{stem}.png"), panel)
    cv2.imwrite(str(out / f"{stem}-mask.png"), mask.astype(np.uint8) * 255)
    np.savez_compressed(out / f"{stem}.npz", score=score, mask=mask, screen=screen, world=world)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    print(json.dumps(dict(tag=tag, frame=frame, fraction=float(mask.mean()), positive_fraction=float((score > 0).mean()),
                          strong_screen_fraction=float((score > 1).mean()), strong_world_fraction=float((score < -1).mean()),
                          largest_areas=sorted(stats[1:, cv2.CC_STAT_AREA].tolist(), reverse=True)[:8],
                          seconds=time.time() - start, preview=str(out / f"{stem}.png"))), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale", type=float, default=.5)
    parser.add_argument("--smooth", type=float, default=4)
    parser.add_argument("--tag", default="street-busy")
    parser.add_argument("--frames", type=int, nargs="+", default=[0, 15, 35, 70])
    parser.add_argument("--out", type=Path, default=Path("work/audit_segmentation"))
    args = parser.parse_args()
    for frame in args.frames:
        run(args.tag, frame, args.scale, args.smooth, args.out)
