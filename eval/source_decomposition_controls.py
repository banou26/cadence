"""Small falsification controls for the unchanged source-decomposition prototype.

Perfect masks and camera placements isolate silhouette pooling; synthetic source
ambiguity and representation probes are not full extractor or renderer tests.
"""
import argparse
from contextlib import redirect_stdout
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
PRODUCERS = ('test/reconstruct.py', 'test/extract.py', 'test/score.py')


def _require(value, message):
    if not value:
        raise ValueError(message)


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _array_sha(array):
    digest = hashlib.sha256(array.dtype.str.encode('ascii'))
    digest.update(str(array.shape).encode('ascii'))
    digest.update(array.tobytes())
    return digest.hexdigest()


def producer_bindings():
    return {str(ROOT / name): _sha(ROOT / name) for name in PRODUCERS}


def _modules():
    def load(name, path):
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    reconstruct = load('_cadence_control_reconstruct', ROOT / PRODUCERS[0])
    # Claude's standalone scripts import this unqualified module name.
    with patch.dict(sys.modules, {'reconstruct': reconstruct}):
        extract = load('_cadence_control_extract', ROOT / PRODUCERS[1])
        score = load('_cadence_control_score', ROOT / PRODUCERS[2])
    return extract, score


def held_motion_control(extract, relative_step):
    """Call the real pooler with one identical drawing and perfect observations."""
    shape = (24, 48)
    mask = np.ones((5, 7), bool)
    artwork = np.arange(5 * 7 * 3, dtype=np.uint16).reshape(5, 7, 3) * 257
    spots = np.column_stack((np.arange(5) * 2, np.zeros(5))).astype(np.float64)
    entries, truth = [], []
    for index in range(5):
        x, y = 14 - int(spots[index, 0]) + relative_step * index, 9
        entries.append((index, x, y, 7, 5, mask.copy()))
        full = np.zeros(shape, bool)
        full[y:y + 5, x:x + 7] = mask
        truth.append(full)
    pooled = extract.union_over_hold(entries, [list(range(5))], spots, shape)
    _require([entry[0] for entry in pooled] == list(range(5)), 'Pooler lost frame identity')
    rows = []
    for index, x, y, width, height, observed in pooled:
        recovered = np.zeros(shape, bool)
        recovered[y:y + height, x:x + width] = observed
        target = truth[index]
        rows.append(dict(frame=index, true_pixels=int(target.sum()),
            predicted_pixels=int(recovered.sum()),
            true_positive=int((recovered & target).sum()),
            false_positive=int((recovered & ~target).sum()),
            false_negative=int((~recovered & target).sum())))
    totals = {name: sum(row[name] for row in rows) for name in
        ('true_pixels', 'predicted_pixels', 'true_positive', 'false_positive', 'false_negative')}
    return dict(scope='isolated actual union_over_hold; perfect masks/camera/held-run supplied',
        artwork_ids=['held-a'] * 5, artwork_sha256=_array_sha(artwork),
        relative_translation_per_source_frame=[relative_step, 0],
        camera_plate_origin_per_source_frame=[2, 0], frames=rows, totals=totals,
        truth_coverage=totals['true_positive'] / totals['true_pixels'],
        full_hold_inference_or_extraction_exercised=False)


def hidden_plate_control():
    """Two different hidden plates give exactly the same opaque source images."""
    first = np.full((12, 16, 3), 20 * 257, np.uint16)
    second = first.copy()
    mask = np.zeros(first.shape[:2], bool)
    mask[4:8, 6:11] = True
    second[mask] = np.array([71, 119, 163], np.uint16) * 257
    drawing = np.full_like(first, 210 * 257)
    frames_a = np.repeat(np.where(mask[..., None], drawing, first)[None], 3, axis=0)
    frames_b = np.repeat(np.where(mask[..., None], drawing, second)[None], 3, axis=0)
    equal = np.array_equal(frames_a, frames_b)
    _require(equal and not np.array_equal(first, second), 'Hidden-plate counterexample invalid')
    return dict(scope='exact synthetic observational ambiguity, no extractor invoked',
        source_frames=3, identical_source_bytes=equal,
        first_source_sha256=_array_sha(frames_a), second_source_sha256=_array_sha(frames_b),
        first_plate_sha256=_array_sha(first), second_plate_sha256=_array_sha(second),
        distinct_hidden_plate_pixels=int(np.any(first != second, axis=2).sum()),
        never_revealed_pixels=int(mask.sum()),
        hidden_plate_identifiable_from_these_sources=False,
        unseen_fill_is_ground_truth_recovery=False)


def alpha_export_control(extract, directory):
    """Actual export of a translucent observed crop retains its old background."""
    plate = np.full((12, 16, 3), 20 * 257, np.uint16)
    foreground = np.full((3, 4, 3), 220 * 257, np.uint16)
    alpha = 0.5
    observed = np.rint(alpha * foreground + (1 - alpha) * plate[3:6, 4:8]).astype(np.uint16)
    frames = plate[None].copy()
    frames[0, 3:6, 4:8] = observed
    entries = [(0, 4, 3, 4, 3, np.ones((3, 4), bool))]
    with redirect_stdout(io.StringIO()):
        extract.write_out(directory, Path('synthetic-alpha-control'), frames,
            np.zeros((1, 2)), plate, [(entries, [[0]])])
    exported = cv2.imread(str(directory / 'layer-1/state-000.png'), cv2.IMREAD_UNCHANGED)
    _require(exported is not None and exported.dtype == np.uint16, 'State export unavailable')
    new_background = np.full_like(foreground, 80 * 257)
    stored_alpha = exported[..., 3:4].astype(np.float64) / 65535
    transferred = exported[..., :3] * stored_alpha + new_background * (1 - stored_alpha)
    expected = alpha * foreground + (1 - alpha) * new_background
    return dict(scope='actual states_of/write_out with perfect mask and one supplied held run',
        true_alpha=alpha, stored_alpha_codes=np.unique(exported[..., 3]).tolist(),
        stored_rgb_equals_observed_composite=bool(np.array_equal(exported[..., :3], observed)),
        changed_background_max_error_codes=float(np.abs(transferred - expected).max() / 257),
        soft_alpha_recovered=False,
        full_segmentation_or_hold_inference_exercised=False)


def offscreen_score_control(score, directory):
    """Run the real disk judge on a clipped placement, with a perfect mock reference."""
    directory.mkdir()
    height, width = 96, 128
    plate = np.full((height, width, 3), 20 * 257, np.uint16)
    rgba = np.full((7, 9, 4), 180 * 257, np.uint16)
    rgba[..., 3] = 65535
    frame = plate.copy()
    frame[44:51, :6] = rgba[:, 3:, :3]
    visible = np.zeros((height, width), bool)
    visible[44:51, :6] = True
    layer = directory / 'layer-1'
    layer.mkdir()
    _require(cv2.imwrite(str(directory / 'layer-0-plate.png'), plate), 'Plate write failed')
    _require(cv2.imwrite(str(layer / 'state-000.png'), rgba), 'State write failed')
    scene = dict(shot='synthetic-offscreen-control', frames=1, size=[width, height],
        plate=dict(file='layer-0-plate.png', at=[[0, 0]]),
        layers=[dict(layer=1, states=1, placements=[dict(frame=0, state=0, x=-3, y=44, error=0)])])
    (directory / 'layers.json').write_text(json.dumps(scene), encoding='ascii')
    seen = np.full((height, width), 20, np.int32)
    reference = score.Reference(np.zeros((1, 2)), plate, seen, seen, seen,
        np.packbits(visible[None], axis=-1))
    with patch.object(score, 'read_shot', return_value=(['f00000'], frame[None])), \
            patch.object(score, 'reference_for', return_value=reference), \
            patch.object(sys, 'argv', ['score.py', str(directory)]), redirect_stdout(io.StringIO()):
        score.main()
    result = json.loads((directory / 'scores.json').read_text())
    return dict(scope='actual score.main; source reader/reference mocked with exact tiny truth',
        expected_visible_pixels=int(visible.sum()), placement=[-3, 44],
        judge_reported_painted_fraction=result['painted'],
        partially_visible_placement_skipped=result['painted'] == 0,
        edge_error_exclusion_pixels=score.EDGE,
        extraction_or_retiming_exercised=False)


def run_controls():
    before = producer_bindings()
    threads = cv2.getNumThreads()
    cv2.setNumThreads(1)
    try:
        extract, score = _modules()
        camera = held_motion_control(extract, 0)
        moving = held_motion_control(extract, 2)
        _require(camera['totals']['false_positive'] == camera['totals']['false_negative'] == 0,
            'Camera-only positive control failed')
        _require(moving['totals']['false_positive'] > 0 and moving['truth_coverage'] == 1.0
            and moving['artwork_sha256'] == camera['artwork_sha256'],
            'Differential-motion falsification no longer reproduced; inspect changed producer')
        with TemporaryDirectory(prefix='cadence-decomposition-controls-') as name:
            temporary = Path(name)
            alpha = alpha_export_control(extract, temporary / 'alpha')
            offscreen = offscreen_score_control(score, temporary / 'offscreen')
        _require(alpha['stored_alpha_codes'] == [65535]
            and alpha['changed_background_max_error_codes'] > 0,
            'Binary-alpha representation limit no longer reproduced')
        _require(offscreen['partially_visible_placement_skipped'],
            'Offscreen judge limitation no longer reproduced')
        _require(producer_bindings() == before, 'Claude producer changed during controls')
        return dict(status='complete_isolated_falsification_controls',
            producer_bindings=before, producer_files_rehashed_after=True,
            diagnostic_bindings={str(Path(__file__).resolve()): _sha(__file__),
                str(ROOT / 'eval/test_source_decomposition_controls.py'):
                    _sha(ROOT / 'eval/test_source_decomposition_controls.py')},
            dependencies=dict(numpy=np.__version__, opencv=cv2.__version__),
            camera_only_held=camera, differential_motion_held=moving,
            hidden_plate_ambiguity=hidden_plate_control(), alpha_export=alpha,
            offscreen_judge=offscreen, unchanged_producer_files=True,
            full_pipeline_run=False, passing_renderer_claim=False,
            grain_model_or_threshold_changes=False, artifact_free_claim=False)
    finally:
        cv2.setNumThreads(threads)


def run(output):
    output = Path(output).resolve()
    _require(not output.exists(), 'Fresh diagnostic output directory required')
    report = run_controls()
    _require(producer_bindings() == report['producer_bindings'], 'Late producer change')
    output.mkdir(parents=True, exist_ok=False)
    path = output / 'report.json'
    with path.open('x', encoding='ascii') as handle:
        json.dump(report, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write('\n')
    return dict(path=str(path), sha256=_sha(path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.out), sort_keys=True))


if __name__ == '__main__':
    main()
