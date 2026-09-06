"""Post-freeze empirical-null candidate audit against unchanged v12 output.

Reuses the frozen v12 float/video auditor without changing it. Adds six fixed
screenshot regions, all-source anchor checks and protected state-3 checks.
No recovered or oracle artwork is read before both cases have been bound.
"""
import argparse
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from probes import audit_v12_candidate as original
from probes.audit_v11_complexity import arrays, fixture, FIELDS
from probes.audit_v11_conditioned_grain import read, write, sha
from probes.audit_occupancy_graph import composite, array_sha
from probes.probe_hd_drawing import _observation_hash

PRODUCERS = (
    'probes/audit_v14_candidate.py', 'eval/test_v14_candidate_audit.py',
    'probes/audit_v12_candidate.py', 'probes/audit_v11_complexity.py',
    'probes/audit_v11_complexity_materials.py', 'probes/audit_v11_conditioned_grain.py',
    'probes/audit_occupancy_graph.py', 'probes/hd_video.py', 'probes/probe_hd_drawing.py',
    'probes/probe_decomposition.py', 'tools/playback.py', 'cadence/inverse_drawing.py',
    'cadence/sampling_operator.py', 'cadence/inverse_observability.py',
    'cadence/drawing_recovery.py', 'eval/hd_entry_fixture.py', 'eval/hd_drawing_fixture.py',
    'eval/inverse_drawing_fixture.py', 'eval/decomposition_fixture.py',
)


def merged_regions(older, recent):
    records = {}
    for group, document in (('old', older), ('new', recent)):
        for name, row in document['records'].items():
            if group == 'old':
                point, crop = row['screen_xy'], row['screenshot_region_xywh']
            else:
                point, crop = row['worst_screen_xy'], row['crop_xywh']
            x, y, width, height = crop
            if (len(point) != 2 or width <= 0 or height <= 0 or
                    not (0 <= row['output_index'] <= 120) or
                    not (x <= point[0] < x+width and y <= point[1] < y+height)):
                raise ValueError('fixed screenshot representative must belong to its crop')
            records[group+'_'+name] = dict(output_index=row['output_index'],
                screen_xy=list(point), screenshot_region_xywh=list(crop))
    return dict(records=records,
        scope='Fixed user screenshots selected on earlier candidates, not untouched validation; no v14-dependent crop selection.')


def array_summary(current, previous, state, old_state, *, clean):
    if state.shape != old_state.shape or state.shape != current['alpha'].shape:
        raise ValueError('state/canonical canvas mismatch')
    rows = {}
    for field in FIELDS:
        a, b = current[field], previous[field]
        if a.shape != b.shape or a.dtype != b.dtype:
            raise ValueError('canonical array type or shape changed: '+field)
        equal = np.array_equal(a, b)
        if field in ('supported', 'observation_count', 'information_ratio') and not equal:
            raise ValueError('support/count/information promotion is forbidden: '+field)
        if clean and not equal:
            raise ValueError('clean bypass must preserve every baseline array exactly')
        changed = a != b
        rows[field] = dict(current_sha256=array_sha(a), baseline_sha256=array_sha(b),
            byte_exact=equal, changed_values=int(changed.sum()),
            changed_pixels=int((changed.any(-1) if changed.ndim == 3 else changed).sum()))
    protected = old_state == 3
    if (not np.array_equal(state[protected], old_state[protected]) or
            not np.array_equal(current['alpha'][protected], previous['alpha'][protected]) or
            not np.array_equal(current['premultiplied'][protected], previous['premultiplied'][protected])):
        raise ValueError('v12 color-profile state3 was changed')
    return dict(fields=rows, protected_state3_pixels=int(protected.sum()), protected_state3_byte_exact=True)


def state_arrays(directory, metadata):
    states = {}
    for identity in ('a', 'b'):
        with np.load(directory/metadata['files']['diagnostics-'+identity]['path'], allow_pickle=False) as archive:
            states[identity] = archive['state']
    return states


def inputs_path(output):
    return output.with_name(output.name+'-inputs')


def verify_inputs(args):
    directory = inputs_path(args.out)
    manifest = read(directory/'audit-inputs-frozen.json')
    for filename, expected in manifest['files'].items():
        if sha(filename) != expected:
            raise ValueError('audit input changed: '+filename)
    for filename, expected in manifest['producers'].items():
        if sha(ROOT/filename) != expected or sha(directory/'producers'/filename) != expected:
            raise ValueError('audit producer changed: '+filename)
    if str(args.run.resolve()) != manifest['candidate'] or str(args.baseline.resolve()) != manifest['baseline']:
        raise ValueError('audit run/baseline path differs from frozen inputs')
    return manifest


def prepare(args):
    directory = inputs_path(args.out)
    if args.out.exists() or directory.exists():
        raise ValueError('pixel audit requires fresh output and sibling inputs directories')
    current_meta, previous_meta, checked = original.verify_pair(args.run, args.baseline)
    summaries = {}
    for case_name in ('clean', 'grain'):
        current = arrays(args.run/case_name, current_meta[case_name], '')
        previous = arrays(args.baseline/case_name, previous_meta[case_name], '')
        states = state_arrays(args.run/case_name, current_meta[case_name])
        old_states = state_arrays(args.baseline/case_name, previous_meta[case_name])
        summaries[case_name] = {identity: array_summary(current[identity], previous[identity],
            states[identity], old_states[identity], clean=case_name == 'clean') for identity in ('a', 'b')}
    older, recent = args.old_user_audit/'diagnosis.json', args.new_user_audit/'diagnosis.json'
    regions = merged_regions(read(older), read(recent))
    directory.mkdir(parents=True)
    write(directory/'diagnosis.json', regions)
    files = dict(checked)
    for path in (args.run/'all-fits-frozen.json', args.baseline/'all-fits-frozen.json', older, recent,
                 args.new_user_audit/'matches.json', args.new_user_audit/'source-selected-points.json',
                 directory/'diagnosis.json'):
        files[str(path.resolve())] = sha(path)
    for case_name in ('clean', 'grain'):
        path = args.baseline/case_name/'review/render-frozen.json'
        files[str(path.resolve())] = sha(path)
    producers = {name: sha(ROOT/name) for name in PRODUCERS}
    for name in PRODUCERS:
        target = directory/'producers'/name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT/name, target)
    write(directory/'audit-inputs-frozen.json', dict(candidate=str(args.run.resolve()), baseline=str(args.baseline.resolve()),
        files=files, producers=producers, canonical_arrays=summaries,
        all_case_and_source_bindings_checked_before_oracle=True,
        no_fitting_or_candidate_selection=True, screenshot_crop_count=len(regions['records'])))
    return current_meta


def source_anchors(args, metadata):
    pixel_audit = read(args.out/'pixel-audit.json')
    result = {}
    for name in ('clean', 'grain'):
        fit = metadata[name]
        context_path = Path(fit['imported_conditioned_directory'])/'fit-frozen.json'
        if sha(context_path) != fit['imported_files'][str(context_path.resolve())]:
            raise ValueError('conditioned source context binding changed')
        case = fixture(read(context_path))
        drawings = arrays(args.run/name, fit, '')
        front_p, front_a = case.truth._occluder
        rows = []
        for index in range(49):
            source = case.source_observation(index)
            if _observation_hash(source) != fit['source_hashes'][str(index)]:
                raise ValueError('original source observation changed')
            position = case.source_local_to_screen(index)[:2, 2]
            identity = case.drawing_id_at_source(index)
            fitted, known = composite(drawings[identity], position, source.background, front_p, front_a)
            residual = source.image.astype(float)-fitted
            restored = np.clip(fitted.astype(float)+residual, 0, 255).astype(np.float32)
            if not np.array_equal(restored, source.image):
                raise ValueError('source-anchor residual reconstruction is not original-exact')
            coincident_output = index*5//2 if index % 2 == 0 else None
            if coincident_output is not None:
                frame = pixel_audit['cases'][name]['frames'][coincident_output]
                if frame['result_sha256'] != array_sha(restored) or frame['support_sha256'] != array_sha(known):
                    raise ValueError('60fps coincident anchor uses different art/geometry/support')
            rows.append(dict(source_id=index, drawing_id=identity, original_exact=True,
                restored_sha256=array_sha(restored), support_sha256=array_sha(known),
                known_pixels=int(known.sum()), unknown_pixels=int((~known).sum()), coincident_output=coincident_output))
        result[name] = rows
    return dict(cases=result, exact_source_anchors=98,
        scope='Original-residual algebra/geometry consistency, not matte correctness or support promotion.')


def pixels(args):
    metadata = prepare(args)
    adapted = SimpleNamespace(**vars(args), user_audit=inputs_path(args.out))
    original.pixels(adapted)
    anchors = source_anchors(args, metadata)
    manifest = verify_inputs(args)
    write(args.out/'v14-audit.json', dict(status='complete', producer_sha256=sha(__file__),
        inputs_freeze_sha256=sha(inputs_path(args.out)/'audit-inputs-frozen.json'),
        pixel_audit_sha256=sha(args.out/'pixel-audit.json'), canonical_arrays=manifest['canonical_arrays'],
        source_anchors=anchors, native_float_frames_replayed=242,
        baseline='latest endpoint-preserving v12, not v11 complexity',
        screenshot_crop_count=manifest['screenshot_crop_count']))


def videos(args):
    verify_inputs(args)
    extension = read(args.out/'v14-audit.json')
    if sha(args.out/'pixel-audit.json') != extension['pixel_audit_sha256']:
        raise ValueError('completed pixel audit changed')
    if (args.out/'video-audit.json').exists() or any(args.out.glob('*-detail-*')):
        raise ValueError('completed or partial video outputs are never overwritten')
    original.videos(SimpleNamespace(**vars(args), user_audit=inputs_path(args.out)))
    verify_inputs(args)
    write(args.out/'v14-video-binding.json', dict(status='complete', producer_sha256=sha(__file__),
        input_manifest_sha256=sha(inputs_path(args.out)/'audit-inputs-frozen.json'),
        pixel_audit_sha256=sha(args.out/'pixel-audit.json'), video_audit_sha256=sha(args.out/'video-audit.json'),
        scope='Only actual current candidate versus fixture plus held-grain policy; no old treatment is shown.'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=['pixels', 'videos'])
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--baseline', type=Path, default=ROOT/'work/decomposition-v12/endpoint-preserving-review-v2')
    parser.add_argument('--old-user-audit', type=Path, default=ROOT/'work/decomposition-v11/user-defect-audit')
    parser.add_argument('--new-user-audit', type=Path, default=ROOT/'work/decomposition-v13/user-defect-audit/final-registration')
    args = parser.parse_args()
    cv2.setNumThreads(2)
    {'pixels': pixels, 'videos': videos}[args.phase](args)
