"""Evaluation-only oracle-clean grain transport controls, not noise extraction.

Original noisy RGB minus a SUPPLIED ORACLE-CLEAN composite isolates the realized
source residual, including any clipping interaction. No matte is fitted and no
truth grain field is read directly. Unobserved 60fps grain has no ground truth;
these are declared source-hold policies, not predictions of missing noise.
"""
from contextlib import ExitStack
from fractions import Fraction
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eval.hd_entry_fixture import make_hd_entry_case
from probes.hd_video import CheckedVideo, compatible_preview
from probes.probe_hd_drawing import _observation_hash, _pair, _rgb8, sample_track


LAYERS = ('background', 'target', 'front')
MODES = ('screen', 'layer')
PRODUCERS = (
    'probes/probe_v8_grain_transport.py', 'probes/hd_video.py', 'tools/playback.py',
    'probes/probe_hd_drawing.py', 'probes/probe_decomposition.py',
    'eval/hd_entry_fixture.py', 'eval/hd_drawing_fixture.py',
    'eval/inverse_drawing_fixture.py', 'eval/decomposition_fixture.py',
    'cadence/integer_drawing.py', 'cadence/inverse_drawing.py',
    'cadence/inverse_observability.py', 'cadence/drawing_recovery.py',
    'cadence/sampling_operator.py',
)


def _image(value, *, signed=False):
    array = np.asarray(value)
    if (array.ndim != 3 or array.shape[-1] != 3 or min(array.shape[:2]) < 1
            or array.dtype != np.float32 or not np.isfinite(array).all()
            or (not signed and (array.min() < 0 or array.max() > 255))):
        raise ValueError('finite float32 BGR image required, with unsigned images in 0..255')
    return array


def oracle_residual(source, supplied_clean):
    """An explicitly oracle-dependent subtraction; never a production estimator."""
    source, supplied_clean = _image(source), _image(supplied_clean)
    if source.shape != supplied_clean.shape:
        raise ValueError('source and supplied clean image must have identical shape')
    return source - supplied_clean


def integer_copy(array, offset):
    """Translate samples by exact integer copying, with explicit missing support."""
    array = np.asarray(array)
    if array.ndim < 2 or min(array.shape[:2]) < 1:
        raise ValueError('nonempty raster required')
    offset = tuple(offset)
    if (len(offset) != 2 or any(not isinstance(v, (int, np.integer))
                               or isinstance(v, (bool, np.bool_)) for v in offset)):
        raise ValueError('offset must contain two exact integers, without rounding')
    dx, dy = map(int, offset)
    h, w = array.shape[:2]
    x0, x1, y0, y1 = max(0, dx), min(w, w + dx), max(0, dy), min(h, h + dy)
    result, valid = np.zeros_like(array), np.zeros((h, w), bool)
    if x1 > x0 and y1 > y0:
        result[y0:y1, x0:x1] = array[y0-dy:y1-dy, x0-dx:x1-dx]
        valid[y0:y1, x0:x1] = True
    return result, valid


def coverage(context):
    visible = 1 - context.occluder_alpha
    return dict(background=visible * (1 - context.target_alpha),
                target=visible * context.target_alpha, front=context.occluder_alpha)


def _weights(weights, shape):
    if set(weights) != set(LAYERS):
        raise ValueError('background, target and front coverage are all required')
    total = np.zeros(shape, np.float64)
    for name in LAYERS:
        value = np.asarray(weights[name])
        if (value.shape != shape or value.dtype.kind not in 'fiu' or not np.isfinite(value).all()
                or value.min() < 0 or value.max() > 1):
            raise ValueError('coverage must be finite matching arrays in 0..1')
        total += value
    if not np.allclose(total, 1., atol=1e-6, rtol=0):
        raise ValueError('layer coverage must sum to one')


def transport_residual(residual, source_weights, query_weights, offsets, *, mode):
    """Compare fixed screen samples against a declared layer-following control.

    The layer control duplicates the post-composite source residual onto visible
    layers, translates by integer copies, and combines query coverage. Missing
    viewport/occlusion support uses the SAME donor's screen-coordinate sample.
    Fractional coverage mixes samples and is explicitly not pixel preservation.
    """
    residual = _image(residual, signed=True)
    shape = residual.shape[:2]
    if mode not in MODES or set(offsets) != set(LAYERS):
        raise ValueError('known mode and all layer offsets required')
    _weights(source_weights, shape)
    _weights(query_weights, shape)
    for offset in offsets.values():
        if (len(offset) != 2 or any(not isinstance(v, (int, np.integer))
                                   or isinstance(v, (bool, np.bool_)) for v in offset)):
            raise ValueError('transport offsets must be exact integers')
    if mode == 'screen':
        return residual.copy(), dict(fallback_pixels=0, fallback_by_layer={},
            mixed_coverage_pixels=0, changed_screen_sample_pixels=0,
            exact_same_coordinate_samples=True)
    # Difference form makes identity transport exact without an anchor bypass.
    result = residual.astype(np.float64)
    fallback = np.zeros(shape, bool)
    fallback_by_layer = {}
    for name in LAYERS:
        moved, viewport = integer_copy(residual, offsets[name])
        visible, _ = integer_copy(source_weights[name] > 0, offsets[name])
        eligible = viewport & visible
        needed = query_weights[name] > 0
        missing = needed & ~eligible
        fallback |= missing
        fallback_by_layer[name] = int(missing.sum())
        weight = np.asarray(query_weights[name], np.float64) * eligible
        result += weight[..., None] * (moved.astype(np.float64) - residual)
    result = result.astype(np.float32)
    return result, dict(fallback_pixels=int(fallback.sum()), fallback_by_layer=fallback_by_layer,
        mixed_coverage_pixels=int((sum(query_weights[name] > 0 for name in LAYERS) > 1).sum()),
        changed_screen_sample_pixels=int(np.any(result != residual, axis=2).sum()),
        exact_same_coordinate_samples=False)


def compose(supplied_clean, residual):
    supplied_clean, residual = _image(supplied_clean), _image(residual, signed=True)
    if supplied_clean.shape != residual.shape:
        raise ValueError('composition shapes must match')
    raw = supplied_clean + residual
    clipped = np.any((raw < 0) | (raw > 255), axis=2)
    return np.clip(raw, 0, 255), int(clipped.sum())


def _hash(array):
    array = np.ascontiguousarray(array)
    digest = hashlib.sha256(array.dtype.str.encode() + str(array.shape).encode())
    digest.update(memoryview(array).cast('B'))
    return digest.hexdigest()


def run_case(case, out, *, video=False):
    """Full source interval, with oracle truth confined to this component probe."""
    out.mkdir()
    started = time.perf_counter()
    matrices = np.stack([case.source_local_to_screen(i) for i in case.source_ids])
    identities = tuple(case.drawing_id_at_source(i) for i in case.source_ids)
    count = int(Fraction(len(case.source_ids) - 1) * 60 / Fraction(str(case.source_fps))) + 1
    writers, manifest, ledger = {}, [], []
    anchors = {mode: [] for mode in MODES}
    donor_id, donor, source_weights, residual = None, None, None, None
    negative = None
    totals = {mode: dict(clipped_pixels=0, fallback_pixels=0, changed_screen_sample_pixels=0,
                         mixed_coverage_pixels=0, maximum_residual_difference_from_screen=0.) for mode in MODES}
    energies = {mode: {region: dict(sum_squares=0., channel_samples=0)
                       for region in ('full', 'fractional_target', 'opaque_target')} for mode in MODES}
    with ExitStack() as stack:
        if video:
            for mode in MODES:
                writers[mode] = stack.enter_context(CheckedVideo(out / f'{mode}-rgb8.mp4',
                    case.screen_shape, rate=60, expected_frames=count))
                writers[mode + '-comparison'] = stack.enter_context(CheckedVideo(
                    out / f'{mode}-comparison-rgb8.mp4', (case.screen_shape[0] + 48, case.screen_shape[1] * 2),
                    rate=60, expected_frames=count))
        for output_index in range(count):
            query_time = float(Fraction(output_index, 60))
            track = sample_track(matrices, identities, output_index, source_rate=case.source_fps)
            context = case.truth.layers_at(query_time)
            if context.drawing_id != track.drawing_id or not np.array_equal(context.local_to_screen, track.matrix):
                raise RuntimeError('independent fixture geometry/art differs from source-driven track')
            clean = case.truth.render_context(context)
            query_weights = coverage(context)
            regions = dict(fractional_target=(context.target_alpha > 0) & (context.target_alpha < 1)
                               & (context.occluder_alpha == 0),
                           opaque_target=(context.target_alpha == 1) & (context.occluder_alpha == 0))
            if donor_id != track.source_index:
                donor_id = track.source_index
                donor = case.source_observation(donor_id)
                source_context = case.truth.layers_at(donor.time)
                source_clean = case.truth.render_context(source_context)
                source_weights = coverage(source_context)
                residual = oracle_residual(donor.image, source_clean)
                zero = {name: (0, 0) for name in LAYERS}
                for mode in MODES:
                    stationary, _ = transport_residual(residual, source_weights, source_weights, zero, mode=mode)
                    restored, clipped = compose(source_clean, stationary)
                    anchors[mode].append(dict(source_id=donor_id,
                        maximum_error=float(np.abs(restored - donor.image).max()),
                        residual_exact=bool(np.array_equal(stationary, residual)), clipped_pixels=clipped))
                wrong_clean, valid = integer_copy(source_clean, (1, 0))
                wrong_clean[~valid] = source_clean[~valid]
                structured_leak = source_clean - wrong_clean
                negative = dict(supplied_clean_error='one-pixel right shift; unchanged at missing border',
                    maximum_structured_contamination=float(np.abs(structured_leak).max()),
                    contaminated_pixels_over_4=int((np.abs(structured_leak).max(axis=2) > 4).sum()))
                manifest.append(dict(source_id=donor_id, drawing_id=donor.drawing_id,
                    source_sha256=_observation_hash(donor), oracle_clean_sha256=_hash(source_clean),
                    oracle_residual_sha256=_hash(residual),
                    maximum_absolute_oracle_residual=float(np.abs(residual).max()),
                    contaminated_clean_control=negative))
            if donor.drawing_id != track.drawing_id:
                raise RuntimeError('layer residual attempted to cross an authored drawing change')
            pan_step = max(1, round(case.screen_shape[1] * 7 / 1920))
            offsets = dict(background=(donor_id * pan_step - round(query_time * case.source_fps * pan_step), 0),
                target=tuple(map(int, track.matrix[:2, 2] - matrices[donor_id, :2, 2])), front=(0, 0))
            row = dict(output_index=output_index, time=query_time, donor_source_id=donor_id,
                drawing_id=track.drawing_id, offsets=offsets, contaminated_clean_control=negative, modes={})
            source_rgb = _rgb8(donor.image) if video else None
            for mode in MODES:
                moved, diagnostic = transport_residual(residual, source_weights, query_weights, offsets, mode=mode)
                candidate, clipped = compose(clean, moved)
                diagnostic['clipped_pixels'] = clipped
                diagnostic['maximum_residual_difference_from_screen'] = float(np.abs(moved - residual).max())
                for key in ('clipped_pixels', 'fallback_pixels', 'changed_screen_sample_pixels', 'mixed_coverage_pixels'):
                    totals[mode][key] += diagnostic[key]
                totals[mode]['maximum_residual_difference_from_screen'] = max(
                    totals[mode]['maximum_residual_difference_from_screen'], diagnostic['maximum_residual_difference_from_screen'])
                for region in energies[mode]:
                    values = moved if region == 'full' else moved[regions[region]]
                    energies[mode][region]['sum_squares'] += float(np.square(values, dtype=np.float64).sum())
                    energies[mode][region]['channel_samples'] += int(values.size)
                row['modes'][mode] = diagnostic
                if video:
                    pixels = _rgb8(candidate)
                    label = ('Screen-held original residual' if mode == 'screen' else 'Layer-transported residual; coverage blends')
                    writers[mode].write(pixels)
                    writers[mode + '-comparison'].write(_pair(source_rgb, pixels,
                        'Original source: 24 fps | HD offscreen entry',
                        f'ORACLE CLEAN CONTROL: 60 fps | {label}'))
            ledger.append(row)
            if output_index % 30 == 0:
                print(json.dumps(dict(stage='oracle_grain_control', output=output_index)), flush=True)
    exports = {name: writer.report for name, writer in writers.items()}
    previews = {name: compatible_preview(out / f'{name}-rgb8.mp4', out / f'{name}-preview.mp4') for name in writers}
    if [row['source_id'] for row in manifest] != list(case.source_ids):
        raise RuntimeError('component control did not visit every source donor')
    for mode in MODES:
        for region, values in energies[mode].items():
            values['rms_code_values'] = ((values['sum_squares'] / values['channel_samples']) ** .5
                                        if values['channel_samples'] else None)
    report = dict(status='complete', scope='EVALUATION ONLY: supplied oracle-clean grain component transport',
        clean_oracle_required=True, matte_fitter_used=False, production_noise_extraction=False,
        direct_truth_grain_access=False, synthetic_replacement_grain=False, fixture='offscreen-entry HD',
        native_shape=list(case.screen_shape), source_frames=len(case.source_ids), source_rate=case.source_fps,
        output_frames=count, output_rate=60, noise_sigma_fixture=case.noise_sigma,
        source_manifest=manifest, source_anchor_and_stationary_controls=anchors, totals=totals,
        residual_amplitude=energies,
        amplitude_semantics='Observed component RMS on evaluation-only oracle regions; not independent-sample sigma or uncertainty.',
        ledger=ledger, exports=exports, previews=previews,
        policy=dict(donor='rational-time previous source; reset every source including redraws',
            screen='same original residual sample at the same screen coordinates; add after clean composition',
            layer='integer copy per supplied visible layer, query coverage blend, same-donor screen fallback',
            layer_offsets='supplied target anchors; background pan7px/source at1920 width; stationary front occluder',
            clipping='final RGB clipped to0..255; affected output pixels counted',
            unknown_60fps_grain_reference=False),
        negative_control='Replacing oracle-clean source by a one-pixel misregistered clean source leaves the reported structured art in I-clean. These contaminated residuals are diagnosed but never used in the positive videos.',
        limitations=[
            'Oracle-clean source and query composites are supplied; this does not solve real-video noise separation.',
            'The source residual includes any clipping interaction, not necessarily the pre-clipping grain field.',
            'Screen hold preserves source residual samples, not unknown intermediate-time grain or continuously evolving noise.',
            'Layer transport is an alternative prior inconsistent with globally post-composite screen grain in this fixture.',
            'Layer coverage can blend samples and reduce variation; missing layer samples explicitly use screen fallback.',
            'Exact source anchors and non-ghosting oracle residuals do not certify residuals from an imperfect reconstruction.',
            'All49 source observations are available to this presentation control; it is not a train/holdout recovery benchmark.'],
        seconds=time.perf_counter() - started)
    (out / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--video', action='store_true')
    args = parser.parse_args(argv)
    if args.out.exists():
        parser.error('use a new output directory')
    args.out.mkdir(parents=True)
    cv2.setNumThreads(4)
    hashes = {}
    for name in PRODUCERS:
        content = (ROOT / name).read_bytes()
        hashes[name] = hashlib.sha256(content).hexdigest()
        target = args.out / 'producers' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
    status = dict(status='running', clean_oracle_required=True, code_sha256=hashes)
    try:
        result = run_case(make_hd_entry_case(noise_sigma=1.7), args.out / 'entry', video=args.video)
        for name, digest in hashes.items():
            if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest:
                raise RuntimeError(f'producer changed during component test: {name}')
        status.update(status='complete', totals=result['totals'])
    except BaseException as error:
        status.update(status='failed', error=str(error))
        raise
    finally:
        (args.out / 'report.json').write_text(json.dumps(status, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
