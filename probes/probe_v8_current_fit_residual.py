"""Actual screen-held fitted residuals from full-input or cross-art archives.

No new fit, true-grain input, source denoising or target oracle enters candidate
rendering. The residual includes the imported decomposition's errors. All49
source-anchor identities are construction, never held-out validation.
"""
from contextlib import ExitStack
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
from cadence.inverse_drawing import InverseDrawing, _readonly
from eval.hd_entry_fixture import make_hd_entry_case
from probes.hd_video import CheckedVideo, compatible_preview
from probes.probe_hd_drawing import _pair, _rgb8
from probes.probe_v8_observed_residual import (
    PRODUCERS as RESIDUAL_PRODUCERS, _array_hash, _evaluate_frozen, _file_hash, candidate_frames,
)

DEFAULT_REFERENCE = ROOT/'work/decomposition-v8/full-input-covariance/grain'
PRODUCERS = ('probes/probe_v8_current_fit_residual.py', *RESIDUAL_PRODUCERS)
ARRAYS = ('premultiplied', 'alpha', 'supported', 'observation_count', 'information_ratio')


def _document(path, files):
    path = Path(path).resolve()
    files[str(path)] = _file_hash(path)
    return json.loads(path.read_text())


def _source_hashes(document):
    rows = document['source_manifest']
    hashes = {int(row['source_id']): row['sha256'] for row in rows}
    if len(rows) != 49 or set(hashes) != set(range(49)):
        raise ValueError('complete distinct all49 source manifest required')
    return hashes


def _load_arrays(path, shape, expected_hash, files):
    path = Path(path).resolve()
    if _file_hash(path) != expected_hash:
        raise ValueError('imported drawing hash differs from frozen fit')
    with np.load(path, allow_pickle=False) as saved:
        arrays = {name: saved[name] for name in ARRAYS}
    for name, value in arrays.items():
        expected = (*shape, 3) if name == 'premultiplied' else shape
        if value.shape != expected or not np.isfinite(value).all():
            raise ValueError('imported drawing has invalid shape or values')
    if (arrays['alpha'].dtype != np.float32 or arrays['premultiplied'].dtype != np.float32
            or arrays['supported'].dtype != bool or np.any((arrays['alpha'] < 0) | (arrays['alpha'] > 1))
            or np.any(arrays['premultiplied'] < 0)
            or np.any(arrays['premultiplied'] > 255*arrays['alpha'][..., None]+1e-4)):
        raise ValueError('imported drawing violates physical array contract')
    files[str(path)] = expected_hash
    return arrays


def load_imported_fit(directory, *, fit_format='full-input', source_reference=DEFAULT_REFERENCE):
    directory = Path(directory).resolve()
    files = {}
    report = _document(directory/'report.json', files)
    if report.get('status') != 'complete' or report.get('fixture') != 'entry':
        raise ValueError('completed entry fit artifact required')
    expected = _source_hashes(report)
    if fit_format == 'full-input':
        frozen_path = directory/report['fit_file']
        frozen = _document(frozen_path, files)
        if _file_hash(frozen_path) != report['fit_file_sha256']:
            raise ValueError('full-input freeze hash mismatch')
        if frozen['fit_source_ids'] != list(range(49)) or frozen['heldout_source_ids']:
            raise ValueError('all49 fitter inputs and no held-out partition required')
        if {int(key): value for key, value in frozen['source_sha256'].items()} != expected:
            raise ValueError('full-input source manifest mismatch')
        metadata, shape = report, tuple(report['local_shape'])
        artifacts = {identity: (directory/item['path'], item['sha256'])
                     for identity, item in frozen['fitted_files'].items()}
        drawing_reports = frozen['drawings']
        label = 'ALL49 GLS'
        budget = None
    elif fit_format == 'cross-art':
        parent = directory.parent
        parent_report = _document(parent/'report.json', files)
        if parent_report.get('status') != 'complete':
            raise ValueError('completed cross-art case report required')
        frozen_path = parent/parent_report['fit_file']
        frozen = _document(frozen_path, files)
        if _file_hash(frozen_path) != parent_report['fit_sha256']:
            raise ValueError('cross-art freeze hash mismatch')
        if frozen['fit_source_ids'] != list(range(49)) or frozen['heldout_source_ids']:
            raise ValueError('all49 fitter inputs and no held-out partition required')
        if {int(key): value for key, value in frozen['source_sha256'].items()} != expected:
            raise ValueError('cross-art source manifest mismatch')
        treatment = frozen['treatments'][directory.name]
        prior = treatment['report']
        budget = float(prior['config']['noise_energy_factor'])
        if budget != float(report['budget']):
            raise ValueError('cross-art treatment label disagrees with frozen settings')
        metadata = _document(Path(source_reference)/'report.json', files)
        if metadata.get('status') != 'complete' or metadata.get('fixture') != 'entry' or _source_hashes(metadata) != expected:
            raise ValueError('source-reference fixture metadata does not bind the same all49 sources')
        shape = tuple(metadata['local_shape'])
        if tuple(prior['canonical_shape']) != shape:
            raise ValueError('canonical shape differs from source-reference metadata')
        artifacts = {identity: (directory/treatment['files'][identity]['path'], treatment['files'][identity]['sha256'])
                     for identity in prior['identities']}
        # The archive did not save full per-ID selected solver reports. Do not
        # invent rank/stationarity certificates; rendering uses require_complete=False.
        drawing_reports = {identity: dict(drawing_id=identity, shape=list(shape),
            solver=dict(method='imported selected cross-art candidate; no optimization rerun',
                        converged=bool(prior.get('joint_solver_converged', prior.get('zero_noise_bypass', False)))),
            global_observability=dict(status='not_imported_per_id_report'),
            imported_report_role='per-ID solver report unavailable; see bound global prior report',
            cross_art_alias=prior) for identity in artifacts}
        label = f'CROSS-ART ALIAS budget{budget:g}'
    else:
        raise ValueError('unknown fit format')
    if set(artifacts) != {'a', 'b'}:
        raise ValueError('both entry drawing identities required')
    drawings = {}
    for identity, (path, expected_hash) in artifacts.items():
        arrays = _load_arrays(path, shape, expected_hash, files)
        if (drawing_reports[identity].get('drawing_id') != identity
                or tuple(drawing_reports[identity].get('shape', ())) != shape):
            raise ValueError('imported drawing report identity or shape disagrees with arrays')
        drawings[identity] = InverseDrawing(identity, *(_readonly(arrays[name]) for name in ARRAYS),
            True, drawing_reports[identity])
    binding = dict(directory=str(directory), format=fit_format, label=label, noise_budget=budget, files=files,
        fitting_source_ids=list(range(49)), residual_source_ids=list(range(49)), heldout_source_ids=[],
        outside_known=True, outside_known_provenance='same finite supplied canonical canvas as bound entry producers',
        source_hashes=expected, original_fitted_arrays_unchanged=True,
        per_id_solver_reports_imported=fit_format == 'full-input',
        source_reference_role='fixture construction metadata only, exact49 source hashes verified; no alternate fitted pixels used')
    return drawings, metadata, binding


def run_case(case, drawings, binding, out, *, video=False):
    out.mkdir()
    start = time.perf_counter()
    expected = binding['source_hashes']
    frames, anchors, manifest, writers = [], [], [], {}
    with ExitStack() as stack:
        if video:
            writers['result'] = stack.enter_context(CheckedVideo(out/'result-rgb8.mp4',
                case.screen_shape, rate=60, expected_frames=121))
            writers['comparison'] = stack.enter_context(CheckedVideo(out/'comparison-rgb8.mp4',
                (case.screen_shape[0]+48, case.screen_shape[1]*2), rate=60, expected_frames=121))
        for frame in candidate_frames(case, drawings, expected):
            if frame['new_donor']:
                anchors.append(frame['source_anchor'])
                manifest.append(dict(source_id=frame['donor'].source_id, sha256=frame['source_sha256'],
                    residual_sha256=_array_hash(frame['residual']), fitted_source_sha256=_array_hash(frame['fitted_source'])))
            frames.append(dict(output_index=frame['index'], time=frame['time'], donor=frame['donor'].source_id,
                drawing_id=frame['drawing_id'], result_sha256=_array_hash(frame['result']),
                support_sha256=_array_hash(frame['supported']), clipped_pixels=frame['clipped_pixels'],
                unknown_source_residual_pixels=int((~frame['source_supported']).sum()),
                unknown_query_pixels=int((~frame['query_supported']).sum()),
                unknown_output_pixels=int((~frame['supported']).sum())))
            if video:
                pixels = _rgb8(frame['result'])
                pixels[~frame['supported']] = [25, 25, 255]
                writers['result'].write(pixels)
                writers['comparison'].write(_pair(_rgb8(frame['donor'].image), pixels,
                    'Original source: 24 fps | HD offscreen entry',
                    f'EXPERIMENTAL {binding["label"]} + ORIGINAL RESIDUAL HOLD | 60 fps | unknown red'))
            if frame['index'] % 30 == 0:
                print(json.dumps(dict(stage='actual_imported_fit_residual_before_oracle', output=frame['index'],
                                     imported_fit=binding['label'])), flush=True)
    if [row['source_id'] for row in manifest] != list(range(49)):
        raise RuntimeError('every original source must supply its own residual')
    frozen = dict(status='frozen_before_oracle_evaluation', fit_binding=binding, frames=frames,
        source_manifest=manifest, source_anchors=anchors, extraction_claim=False,
        clean_target_truth_used_for_render=False,
        supplied_context='bound entry clean background, binary foreground occluder, identities and integer geometry',
        source_anchor_interpretation='all49 input source anchors reconstructed algebraically, not held-out validation',
        residual_precision='float64 subtraction/addition then float32 candidate; original fitted arrays unchanged')
    freeze_path = out/'render-frozen.json'
    freeze_path.write_text(json.dumps(frozen, indent=2, allow_nan=False)+'\n')
    freeze_hash = _file_hash(freeze_path)
    evaluation = _evaluate_frozen(case, drawings, expected, frozen)
    if _file_hash(freeze_path) != freeze_hash:
        raise RuntimeError('candidate frame binding changed after freeze')
    exports = {name: writer.report for name, writer in writers.items()}
    previews = {name: compatible_preview(out/f'{name}-rgb8.mp4', out/f'{name}-preview.mp4') for name in writers}
    report = dict(status='complete', scope='EXPERIMENTAL ACTUAL FITTED RESIDUAL HOLD, not extracted true grain',
        imported_fit_label=binding['label'], fit_binding=binding,
        frozen_render_file=freeze_path.name, frozen_render_sha256=freeze_hash,
        source_frames=len(manifest), output_frames=len(frames), output_rate=60,
        source_anchors=anchors, totals={key: sum(row[key] for row in frames) for key in (
            'clipped_pixels', 'unknown_source_residual_pixels', 'unknown_query_pixels', 'unknown_output_pixels')},
        evaluation=evaluation, exports=exports, previews=previews,
        clean_target_truth_used_for_render=False, oracle_evaluation_after_pixel_freeze=True,
        matte_refitted=False, fitted_support_unchanged=True, synthetic_replacement_grain=False,
        limitations=[
            'Residuals contain errors of the imported fit as well as grain; no clean-noise extraction is claimed.',
            'All49 source RGB observations were fitting inputs and residual donors; anchor agreement is algebraic.',
            'The supplied clean background, foreground occlusion, drawing identity and geometry remain conditional inputs.',
            'Cross-art variants additionally assume common canonical coordinates and a declared unchanged-pixel prior.',
            'The oracle-grain reference is a declared source-hold control, not true unobserved60fps noise.',
            'Unknown pixels remain in support accounting and are marked red only in presentation.',
            'Grain retention and exact source anchors do not establish artifact-free interpolation.'],
        seconds=time.perf_counter()-start)
    (out/'report.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--fit', type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument('--fit-format', choices=('full-input', 'cross-art'), default='full-input')
    parser.add_argument('--source-reference', type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument('--video', action='store_true')
    args = parser.parse_args(argv)
    if args.out.exists():
        parser.error('use a new output directory')
    drawings, metadata, binding = load_imported_fit(args.fit, fit_format=args.fit_format,
                                                  source_reference=args.source_reference)
    case = make_hd_entry_case(noise_sigma=metadata['noise_sigma'], screen_shape=tuple(metadata['native_shape']),
                              local_shape=tuple(metadata['local_shape']))
    args.out.mkdir(parents=True)
    cv2.setNumThreads(4)
    hashes, copies = {}, {}
    for name in PRODUCERS:
        content = (ROOT/name).read_bytes()
        hashes[name] = hashlib.sha256(content).hexdigest()
        destination = args.out/'producers'/name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(content)
    for index, (source, expected_hash) in enumerate(binding['files'].items()):
        content = Path(source).read_bytes()
        if hashlib.sha256(content).hexdigest() != expected_hash:
            raise RuntimeError('imported fit changed before input archive')
        destination = args.out/'frozen-inputs'/f'{index:03}'/Path(source).name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(content)
        copies[source] = str(destination.relative_to(args.out))
    status = dict(status='running', producer_sha256=hashes, fit_binding=binding, imported_copies=copies)
    try:
        result = run_case(case, drawings, binding, args.out/'entry', video=args.video)
        if any(_file_hash(ROOT/name) != value for name, value in hashes.items()):
            raise RuntimeError('residual producer changed during run')
        for source, expected_hash in binding['files'].items():
            if _file_hash(source) != expected_hash or _file_hash(args.out/copies[source]) != expected_hash:
                raise RuntimeError('imported fit or archived copy changed during run')
        status.update(status='complete', evaluation_summaries=result['evaluation']['summaries'],
                      signal_leakage=result['evaluation']['signal_leakage'])
        print(json.dumps(dict(status='complete', imported_fit=binding['label'],
            evaluation_summaries=status['evaluation_summaries'], signal_leakage=status['signal_leakage'])), flush=True)
    except BaseException as error:
        status.update(status='failed', error=str(error))
        raise
    finally:
        (args.out/'report.json').write_text(json.dumps(status, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
