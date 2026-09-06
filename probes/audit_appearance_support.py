"""Motion-seeded appearance and graph-objective probes, with fixed cameras."""
from pathlib import Path
import json
import sys
import hashlib

import cv2
import numpy as np
import maxflow
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cadence.camera import CameraPath
from cadence.layers import LayeredRenderer
import cadence.segmentation as segmentation
from eval.layered_fixture import FixtureConfig, LayeredFixture, evaluate_outputs
from eval.bench_layered import mask_scores
from tools.layered import load_frames

ORIGINAL_CUT = segmentation._cut
CODE_HASHES = {name: hashlib.sha256((ROOT / ('cadence/' + name + '.py')).read_bytes()).hexdigest()
               for name in ('layers', 'segmentation')}


def objective_cut(image, score, smoothness, backend, edge_floor=.02, remove_bias=False):
    score = score + .01 if remove_bias else score
    height, width = score.shape
    count = height * width
    ids = np.arange(count, dtype=np.int32).reshape(height, width)
    first = np.concatenate((ids[:, :-1].ravel(), ids[:-1].ravel()))
    second = np.concatenate((ids[:, 1:].ravel(), ids[1:].ravel()))
    difference = image.reshape(-1, 3)[first] - image.reshape(-1, 3)[second]
    costs = smoothness * np.exp(-np.sum(difference ** 2, axis=1) / (2 * 12 ** 2)) + edge_floor
    graph = maxflow.Graph[int](count, len(first))
    nodes = graph.add_grid_nodes((height, width))
    capacity = np.round(costs * 100).astype(np.int64)
    graph.add_edges(first, second, capacity, capacity)
    graph.add_grid_tedges(nodes, np.round(np.maximum(score, 0) * 100).astype(np.int64),
                          np.round(np.maximum(-score, 0) * 100).astype(np.int64))
    graph.maxflow()
    return ~graph.get_grid_segments(nodes)


def appearance_cut(image, score, smoothness, backend):
    support = ORIGINAL_CUT(image, score, smoothness, backend)
    foreground = score > 1
    background = score < -.5
    if min(foreground.sum(), background.sum()) < 10:
        return support
    labels = np.where(support, cv2.GC_PR_FGD, cv2.GC_PR_BGD).astype(np.uint8)
    labels[foreground] = cv2.GC_FGD
    labels[background] = cv2.GC_BGD
    cv2.setRNGSeed(114)
    cv2.grabCut(np.clip(image, 0, 255).astype(np.uint8), labels, None,
                np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64),
                3, cv2.GC_INIT_WITH_MASK)
    return (labels == cv2.GC_FGD) | (labels == cv2.GC_PR_FGD)


def color_region_cut(image, score, smoothness, backend):
    height, width = score.shape
    count = height * width
    ids = np.arange(count, dtype=np.int32).reshape(height, width)
    first = np.concatenate((ids[:, :-1].ravel(), ids[:-1].ravel()))
    second = np.concatenate((ids[:, 1:].ravel(), ids[1:].ravel()))
    difference = image.reshape(-1, 3)[first] - image.reshape(-1, 3)[second]
    connected = np.sum(difference ** 2, axis=1) <= 12 ** 2
    graph = coo_matrix((np.ones(int(connected.sum()), np.uint8),
                        (first[connected], second[connected])), shape=(count, count)).tocsr()
    _, labels = connected_components(graph, directed=False)
    evidence = score.ravel() + .01
    positive = np.bincount(labels, weights=np.maximum(evidence - .5, 0))
    negative = np.bincount(labels, weights=np.maximum(-evidence - .5, 0))
    released = (positive > negative) & (positive > 1)
    correction = released[labels].reshape(height, width) * .01
    return ORIGINAL_CUT(image, score + correction, smoothness, backend)


def run(real, methods):
    if real:
        frames, _ = load_frames('work/shots/street-busy', 640)
        source = frames[::2]
        loaded = np.load('work/real-layered/street/analysis.npz')
        camera = CameraPath(loaded['even_camera'])
        fixture = None
        target = frames[93]
        frozen = np.load('work/alpha-feasibility/street93-inputs.npz')
        blob = frozen['blob']
        times = [46.5]
        out = ROOT / 'work/audit_segmentation/appearance-real'
    else:
        folder = ROOT / 'work/bench/final-seed17-clean'
        report = json.loads((folder / 'scores.json').read_text())
        fixture = LayeredFixture(FixtureConfig(**report['config']))
        source = fixture.source_frames.astype(np.float32) / 257
        loaded = np.load(folder / 'automatic.npz')
        camera = CameraPath.from_matrices(loaded['camera_matrices'])
        truth_mask = np.stack([fixture.render(t).screen_alpha > .5 for t in fixture.source_times])
        times = fixture.output_times
        out = ROOT / 'work/audit_segmentation/appearance-fixture'
    out.mkdir(parents=True, exist_ok=True)
    results = {}
    for method in methods:
        if method == 'grabcut':
            segmentation._cut = appearance_cut
        elif method == 'color-regions':
            segmentation._cut = color_region_cut
        elif method == 'baseline':
            segmentation._cut = ORIGINAL_CUT
        elif method == 'biased-floor0.2':
            segmentation._cut = lambda *args: objective_cut(*args, edge_floor=.2, remove_bias=False)
        else:
            floor = float(method.removeprefix('floor'))
            segmentation._cut = lambda *args: objective_cut(*args, edge_floor=floor, remove_bias=True)
        masks, diagnostic = segmentation.segment_screen(source, camera)
        renderer = LayeredRenderer(source, camera, masks)
        outputs = np.stack([renderer.render(float(t)) for t in times])
        if fixture:
            result = evaluate_outputs(fixture, outputs)
            result['mask'] = mask_scores(masks, truth_mask)
            result['boundary'] = result['boundary_mae']
            result['all'] = result['all_mae']
        else:
            error = np.abs(outputs[0] - target).mean(axis=2)
            result = dict(blob_mae=float(error[blob].mean()), blob_gt10=int((error[blob] > 10).sum()),
                          blob_max=float(error[blob].max()), source92_mask_pixels=int(masks[46].sum()),
                          blob_screen_pixels=int(masks[46][blob].sum()))
            cv2.imwrite(str(out / (method + '.png')), outputs[0].astype(np.uint8))
            overlay = source[46].copy()
            overlay[masks[46]] = .5 * overlay[masks[46]] + .5 * np.array([20, 220, 100])
            cv2.imwrite(str(out / (method + '-mask.png')), overlay.astype(np.uint8))
        result['renderer_sha256'] = CODE_HASHES['layers']
        result['segmentation_sha256'] = CODE_HASHES['segmentation']
        results[method] = result
        np.savez_compressed(out / (method + '.npz'), masks=masks, output=outputs)
        (out / (method + '-scores.json')).write_text(json.dumps(result, indent=2) + '\n')
        print(('real' if real else 'fixture'), method, json.dumps({k: v for k, v in result.items() if k != 'mask'}), flush=True)
    segmentation._cut = ORIGINAL_CUT


if __name__ == '__main__':
    real = '--real' in sys.argv
    methods = [arg for arg in sys.argv[1:] if not arg.startswith('--')]
    run(real, methods or ['baseline', 'floor0.02', 'floor0.2', 'grabcut'])
