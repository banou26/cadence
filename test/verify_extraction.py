"""Measure saved WASM and native extractions using the original Python scorer.

Run extraction_reference.py and the TypeScript extraction/scoring commands first.
This optional migration oracle does not run from the TypeScript test suite.
"""
import json
from pathlib import Path
import shutil
import sys
import tempfile

import cv2
import numpy as np

from plate_alpha import read_plate, sample_plate
from score import as_codes, comparable_errors, compose_pieces

cv2.setNumThreads(1)
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'test/out/layers-market-pan'
DIAGNOSTICS = OUT / 'diagnostics'


def load(path):
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f'Cannot read {path}')
    return image


def state_path(layer, state, native):
    name = layer['files'][state]
    return DIAGNOSTICS / ('python-extraction-' + name) if native else OUT / 'aligned' / name


def states(native, wasm):
    """Compare drawings in their first frame's coordinate system, including crop offsets."""
    rows = []
    for left, right in zip(native['layers'], wasm['layers'], strict=True):
        assert left['layer'] == right['layer'] and left['states'] == right['states']
        for number in range(left['states']):
            a = next(p for p in left['placements'] if p['state'] == number)
            b = next(p for p in right['placements'] if p['state'] == number)
            if a['frame'] != b['frame']:
                raise ValueError('Drawing identities differ; compare state assignments before pixels')
            ai, bi = load(state_path(left, number, True)), load(state_path(right, number, False))
            x0, y0 = min(a['x'], b['x']), min(a['y'], b['y'])
            x1 = max(a['x'] + ai.shape[1], b['x'] + bi.shape[1])
            y1 = max(a['y'] + ai.shape[0], b['y'] + bi.shape[0])
            aa = np.zeros((y1-y0, x1-x0, 4), np.uint16)
            bb = np.zeros_like(aa)
            aa[a['y']-y0:a['y']-y0+ai.shape[0], a['x']-x0:a['x']-x0+ai.shape[1]] = ai
            bb[b['y']-y0:b['y']-y0+bi.shape[0], b['x']-x0:b['x']-x0+bi.shape[1]] = bi
            am, bm = aa[..., 3] > 0, bb[..., 3] > 0
            common = am & bm
            rows.append(dict(layer=left['layer'], state=number, frame=a['frame'],
                native_shape=list(ai.shape), wasm_shape=list(bi.shape),
                native_alpha=int(am.sum()), wasm_alpha=int(bm.sum()),
                alpha_disagreement=int((am != bm).sum()), common_alpha=int(common.sum()),
                different_rgb_pixels=int(((aa[..., :3] != bb[..., :3]).any(axis=2) & common).sum())))
    return rows


def score_scene(scene, native):
    """Use unchanged Python sampling/compositing/scoring on each saved candidate."""
    plate_path = DIAGNOSTICS / 'python-extraction-plate.png' if native else OUT / 'aligned' / scene['plate']['file']
    plate, opacity = read_plate(plate_path)
    pieces = {}
    for layer in scene['layers']:
        drawings = [load(state_path(layer, state, native)) for state in range(layer['states'])]
        for p in layer['placements']:
            pieces.setdefault(p['frame'], []).append((drawings[p['state']], p['x'], p['y']))
    files = sorted((ROOT / 'work/shots' / scene['shot']).glob('*.png'))[:scene['frames']]
    assert len(files) == scene['frames']
    rows = []
    for index, path in enumerate(files):
        original = as_codes(load(path))
        height, width = original.shape[:2]
        base, alpha = sample_plate(plate, opacity, *scene['plate']['at'][index], height, width)
        picture, coverage, _ = compose_pieces(base, alpha, pieces.get(index, []))
        rows.append(dict(frame=index, bare=comparable_errors(base, alpha, original)[1],
                         recomposed=comparable_errors(picture, coverage, original)[1]))
        if (index + 1) % 20 == 0:
            print(f'{"Native" if native else "WASM"} candidate: {index + 1}/{len(files)}', flush=True)
    medians = [row['recomposed']['median'] for row in rows if row['recomposed']['median'] is not None]
    return dict(median=float(np.median(medians)), worst=max(medians),
                unknown_pixels=sum(row['recomposed']['unknown_pixels'] for row in rows), rows=rows)


def main():
    native = json.loads((DIAGNOSTICS / 'python-extraction-reference.json').read_text())['scene']
    wasm = json.loads((OUT / 'aligned/wasm-layers.json').read_text())
    assert native['frames'] == wasm['frames'] and native['size'] == wasm['size']
    drawings = states(native, wasm)
    totals = {key: sum(row[key] for row in drawings) for key in
              ['native_alpha', 'wasm_alpha', 'alpha_disagreement', 'common_alpha', 'different_rgb_pixels']}
    with np.load(DIAGNOSTICS / 'python-extraction-evidence.npz', allow_pickle=False) as a, \
            np.load(OUT / 'aligned/wasm-plate-evidence.npz', allow_pickle=False) as b:
        raw_motion_delta = float(np.max(np.abs(a['spots'] - b['spots'])))
    native_scores, wasm_scores = score_scene(native, True), score_scene(wasm, False)
    ts = json.loads((DIAGNOSTICS / 'wasm-extraction-recomposition-scores.json').read_text())
    median_delta, count_differences = 0.0, []
    for left, right in zip(wasm_scores['rows'], ts['comparison_rows'], strict=True):
        for arm in ['bare', 'recomposed']:
            for key, value in left[arm].items():
                other = right[arm][key]
                if key == 'median' and value is not None and other is not None:
                    median_delta = max(median_delta, abs(value-other))
                elif value != other:
                    count_differences.append(dict(frame=left['frame'], arm=arm, field=key,
                                                  python=value, typescript=other))
    report = dict(frames=wasm['frames'], raw_motion_max_delta_px=raw_motion_delta,
                  state_counts=[layer['states'] for layer in wasm['layers']], state_totals=totals,
                  drawings=drawings, native_extraction_scores=native_scores,
                  wasm_extraction_scored_by_python=wasm_scores,
                  scorer_max_median_delta=median_delta, scorer_count_differences=count_differences)
    path = DIAGNOSTICS / 'wasm-python-parity.json'
    path.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({key: report[key] for key in ['frames', 'raw_motion_max_delta_px', 'state_totals', 'scorer_max_median_delta', 'scorer_count_differences']}, indent=2))


def full_score():
    """Isolate scorer parity by passing the same saved reference to unchanged Python main()."""
    import score
    with np.load(DIAGNOSTICS / 'wasm-reference.npz', allow_pickle=False) as data:
        held = score.Reference(*(data[key] for key in ['spots', 'plate', 'seen', 'sampled', 'agree']),
                               np.packbits(data['odd'], axis=-1))
    scene = json.loads((OUT / 'aligned/wasm-layers.json').read_text())
    rows, shares = [], score.shares_of
    def capture(*args):
        row = shares(*args)
        rows.append(row)
        return row
    score.reference_for = lambda *_args: held
    score.shares_of = capture
    with tempfile.TemporaryDirectory(prefix='cadence-python-score-') as folder:
        folder = Path(folder)
        (folder / 'layers.json').write_text(json.dumps(scene))
        names = [scene['plate']['file'], *(name for layer in scene['layers'] for name in layer['files'])]
        for name in names:
            shutil.copyfile(OUT / 'aligned' / name, folder / name)
        sys.argv = ['score.py', str(folder)]
        score.main()
        report = json.loads((folder / 'scores.json').read_text())
    report['controls'] = dict(zip(['everything', 'the whole envelope', "the reference's residual"], rows[:3], strict=True))
    report['reference_scope'] = 'same WASM reference; checks scorer behavior independently of reference construction'
    (DIAGNOSTICS / 'python-full-score-reference.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    full_score() if '--full-score' in sys.argv else main()
