"""RGB-SIFT baseline on the exact images of a frozen region proposal pack.

No fixtures, original observations, target pixels, region masks or truth are
opened. Inputs must be a default non-injected all12/49/181 region collection.
Its pair diagnostics record the RANSAC threshold, spatial block, seed and derived
minimum inlier counts. Exact min_inliers=12 and max_motions=8 are instead proven
by the pinned default collector/matcher/fitter call path: those arguments are
not individually recorded in the old pair diagnostics. Custom source collectors
are rejected rather than silently assuming equivalent settings.
The four recorded numerical-library versions must also match the runtime;
matching Python source alone does not establish compiled SIFT/RANSAC parity.
"""
import argparse
from copy import deepcopy
from functools import lru_cache
from importlib.metadata import version
import inspect
import json
from pathlib import Path
from types import MappingProxyType

import cv2
import numpy as np

from cadence.motion_discovery import MotionDiscovery, discover_correspondence_motions, discover_pair_motions
from probes import collect_region_motion_pack as region
from probes.audit_v15_scenes import inside
from probes.run_bucket_regression import freeze_producers, verify_files, verify_producers
from probes.run_null_component_regression import merge_bindings
from probes.run_regression import ROOT, atomic_json, sha, validate_pack


UPSTREAM_PINS = {
    'probes/collect_region_motion_pack.py': '25b8b197e4094c3e789ffa301052e7bfd5a754ee7c9b087345502173a59787b5',
    'cadence/region_motion_matching.py': '1b36e26ff183195003f6aee07ce97c9674f8fe77d97d5b76d7caf7ce344dcbad',
    'cadence/motion_discovery.py': '04a5433b1d33ac8e67aece41bea1d3fa5a56493612c52a2eae63b29a995e72e1',
    'cadence/camera.py': '7f9d3fc507d1ee1dbbb5a25a1c01e3b8292b03649ac2d581876cac201a1d799c',
    'cadence/region_motion_features.py': '512cea6e9738bcaa18662fc90753ff4c48270c578856521d947c65de3ac28ca7',
}
MOTION_SETTINGS = MappingProxyType(dict(ransac_threshold=2., min_inliers=12,
    max_motions=8, validation_block_size=32, seed=73))
RGB_SETTINGS = MappingProxyType(dict(max_features=12000, descriptor_ratio=.75))
DIAGNOSTIC_SETTINGS = dict(ransac_threshold=2., validation_block_size=32, seed=73,
    minimum_training_inliers=6, minimum_validation_inliers=3)
PRODUCERS = tuple(sorted(set(region.PRODUCERS) | {'probes/collect_rgb_motion_baseline.py',
    'eval/test_rgb_motion_baseline.py', 'probes/audit_v15_scenes.py',
    'probes/run_null_component_regression.py'}))
POLICY = dict(schema='image_only_rgb_motion_baseline_v1', source_cases=12, sources_per_case=49,
    pairs_per_case=181, input='exact archived float32 analysis images of the default region pack',
    correspondence='unchanged grid-budgeted mutual RGB-luma SIFT primitive',
    fitter_settings=dict(MOTION_SETTINGS), rgb_settings=dict(RGB_SETTINGS),
    settings_provenance='pinned non-injected default call path plus every recorded pair diagnostic subset',
    original_images_regenerated=False, truth_accessed=False, masks_accessed=False,
    region_correspondences_select_rgb_features=False, independently_validated=False,
    layer_instances_inferred=False, drawing_ids_inferred=False, proposal_only=True)


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _digest(value):
    return type(value) is str and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def _json(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(',', ':'))


def _document(path):
    return json.loads(Path(path).read_text())


def _dependencies():
    return dict(numpy=np.__version__, opencv=cv2.__version__,
        scipy=version('scipy'), scikit_image=version('scikit-image'))


def _resize_contract(screen_shape, width):
    height, original_width = screen_shape
    target_width = min(width, original_width)
    target_height = int(round(height*target_width/original_width))
    _require(min(target_height, target_width) >= 16, 'valid archived analysis image dimensions required')
    sx, sy = target_width/original_width, target_height/height
    return dict(interpolation='INTER_AREA' if sx != 1 or sy != 1 else 'detached_copy',
        requested_width=width, original_shape=[height, original_width, 3],
        analysis_shape=[target_height, target_width, 3], coordinate_convention='pixel_centers',
        original_to_analysis=[[sx, 0., (sx-1)/2], [0., sy, (sy-1)/2], [0., 0., 1.]],
        analysis_to_original=[[1/sx, 0., (1/sx-1)/2], [0., 1/sy, (1/sy-1)/2], [0., 0., 1.]])


def load_region_inputs(region_report, *, expected_sha256):
    """Authenticate metadata/complete file closure without decoding image arrays."""
    path = Path(region_report).resolve()
    _require(path.name == 'report.json' and _digest(expected_sha256), 'explicit region report SHA256 required')
    verify_files({str(path): expected_sha256})
    root = path.parent
    report = _document(path)
    validate_pack(report['cases'])
    _require(report['status'] == 'complete_all12_source_only_region_motion_pack'
        and _json(report['counts']) == _json(dict(cases=12, sources=588, pairs=2172))
        and report['all12_source_and_proposal_reports_frozen'] is True
        and report['original_reverification_scope'] == 'all49 originals per case after its proposals'
        and all(report[name] is False for name in
                ('oracle_scoring_performed', 'native_rendering_performed', 'independently_validated')),
        'complete proposal-only all12 region pack required')
    graph = dict(report['output_bindings'])
    _require(all(type(name) is str and str(Path(name).resolve()) == name
        and Path(name).is_relative_to(root) and _digest(value) for name, value in graph.items()),
        'absolute suite-owned region output bindings required')
    observed = {}

    def bind(file, expected=None):
        file = Path(file).resolve()
        value = graph.get(str(file))
        _require(file.is_relative_to(root) and _digest(value)
            and (expected is None or expected == value), 'region file association differs: '+str(file))
        verify_files({str(file): value})
        observed[str(file)] = value
        return file

    design_path = bind(root/'design.json')
    design = _document(design_path)
    roster = region.pair_roster()
    _require(_json(design) == _json(report['design'])
        and design['schema'] == 'image_only_region_motion_pack_v1'
        and design['injected_callbacks'] is False
        and type(design['source_frames']) is int and design['source_frames'] == 49
        and type(design['source_fps']) is int and design['source_fps'] == 24
        and _json(design['baselines']) == _json(list(region.DEFAULT_BASELINES))
        and _json(design['pair_roster']) == _json([list(pair) for pair in roster])
        and type(design['analysis_width']) is int and design['analysis_width'] >= 16
        and len(design['screen_shape']) == 2
        and all(type(value) is int and value >= 16 for value in design['screen_shape'])
        and all(design[name] is False for name in
                ('oracle_scoring_performed', 'native_rendering_performed', 'independently_validated')),
        'default non-injected region source and complete baseline contract required')
    _require(_json(design.get('dependencies')) == _json(_dependencies()),
        'archived numerical dependencies differ from current RGB runtime')
    specs = {row['key']: row for row in design['cases']}
    validate_pack(specs)
    _require(len(specs) == len(design['cases']) == 12, 'unique complete source case design required')
    producers = dict(report['producers'])
    _require(set(producers) == set(region.PRODUCERS)
        and all(producers.get(name) == value for name, value in UPSTREAM_PINS.items()),
        'exact reviewed default region producer closure required')
    verify_producers(root, producers)
    for name, value in MOTION_SETTINGS.items():
        _require(inspect.signature(discover_correspondence_motions).parameters[name].default == value
            and inspect.signature(discover_pair_motions).parameters[name].default == value,
            'RGB and region fitter default settings differ')
    resize = _resize_contract(design['screen_shape'], design['analysis_width'])
    cases = {}
    for key, entry in sorted(report['cases'].items()):
        directory = root/key
        _require(entry['path'] == key+'/report.json', 'region case report path differs')
        case_path = bind(directory/'report.json', entry['sha256'])
        case = _document(case_path)
        _require(case['status'] == 'complete_source_only_region_proposals' and case['key'] == key
            and _json(case['spec']) == _json(specs[key])
            and case['spec']['fixture_kwargs']['screen_shape'] == design['screen_shape']
            and type(case['source_frames']) is int and case['source_frames'] == 49
            and type(case['source_fps']) is int and case['source_fps'] == 24
            and len(case['sources']) == 49 and len(case['pairs']) == 181
            and case['original_pixels_reverified_after_proposals'] is True
            and all(case[name] is False for name in
                    ('oracle_scoring_performed', 'native_rendering_performed', 'independently_validated')),
            'complete matching source case, clock and original replay required')
        case_graph = {}

        def artifact(file, expected):
            bound = bind(file, expected)
            case_graph[str(bound)] = expected
            return bound

        def packet(item, stem):
            _require(set(item) == {'metadata', 'arrays'}, 'complete region packet pair required')
            for role, suffix in (('metadata', '.json'), ('arrays', '.npz')):
                _require(item[role]['path'] == stem+suffix, 'region artifact role or filename differs')
                artifact(inside(item[role]['path'], directory), item[role]['sha256'])

        for source_id, row in enumerate(case['sources']):
            image = row['analysis_file']
            _require(type(row['source_id']) is int and row['source_id'] == source_id
                and type(row['time_numerator']) is int and row['time_numerator'] == source_id
                and type(row['time_denominator']) is int and row['time_denominator'] == 24
                and row['original_dtype'] == row['analysis_dtype'] == image['dtype'] == 'float32'
                and _digest(row['original_pixel_sha256']) and _digest(row['analysis_pixel_sha256'])
                and image['pixel_sha256'] == row['analysis_pixel_sha256']
                and _json(row['resize']) == _json(resize) and image['shape'] == resize['analysis_shape']
                and image['path'] == f'sources/source-{source_id:03d}-analysis.npy'
                and all(type(row[name]) is int and row[name] >= 0 for name in ('feature_count', 'region_count')),
                'archived original/analysis identity, clock or resize contract differs')
            artifact(inside(image['path'], directory), image['sha256'])
            packet(row['files'], f'sources/source-{source_id:03d}')
        for (source, target), row in zip(roster, case['pairs'], strict=True):
            _require(type(row['source_id']) is int and row['source_id'] == source
                and type(row['target_id']) is int and row['target_id'] == target
                and type(row['baseline']) is int and row['baseline'] == target-source
                and all(type(row[name]) is int and row[name] >= 0
                        for name in ('correspondence_count', 'motion_count')),
                'complete ordered region pair population required')
            packet(row['files'], f'pairs/pair-{source:03d}-{target:03d}')
            metadata = _document(directory/row['files']['metadata']['path'])
            _require(all(metadata[name] is False for name in
                        ('independently_validated', 'layer_instances_inferred', 'drawing_ids_inferred'))
                and metadata['correspondence']['source_pixel_sha256'] == case['sources'][source]['analysis_pixel_sha256']
                and metadata['correspondence']['target_pixel_sha256'] == case['sources'][target]['analysis_pixel_sha256']
                and all(_json(metadata['spatial_geometry_diagnostics'].get(name)) == _json(value)
                        for name, value in DIAGNOSTIC_SETTINGS.items()),
                'region pair endpoint or recorded default fitter diagnostics differ')
        counts = dict(sources=49, pairs=181,
            features=sum(row['feature_count'] for row in case['sources']),
            regions=sum(row['region_count'] for row in case['sources']),
            correspondences=sum(row['correspondence_count'] for row in case['pairs']),
            motions=sum(row['motion_count'] for row in case['pairs']),
            empty_pairs=sum(row['correspondence_count'] == 0 for row in case['pairs']))
        _require(_json(counts) == _json(case['counts']) == _json(entry['counts'])
            and case_graph == case['output_bindings'], 'region case complete artifact/count closure differs')
        cases[key] = dict(directory=str(directory), report=case, path=str(case_path), sha256=entry['sha256'])
    _require(observed == graph, 'complete region root output closure differs')
    producer_files = {str(ROOT/name): value for name, value in producers.items()}
    producer_files.update({str(root/'producers'/name): value for name, value in producers.items()})
    bindings = merge_bindings(graph, producer_files, {str(path): expected_sha256})
    verify_files(bindings)
    return dict(cases=cases, design=design, source_report=str(path), source_report_sha256=expected_sha256,
        input_bindings=bindings, source_producers=producers)


def _pair_result(discovered, first_hash, second_hash):
    _require(isinstance(discovered, MotionDiscovery), 'existing RGB motion discovery result required')
    return dict(proposal_only=True, correspondence=dict(source_points=discovered.source_points,
        target_points=discovered.target_points, descriptor_distances=discovered.match_distances,
        source_pixel_sha256=first_hash, target_pixel_sha256=second_hash),
        discovery=discovered.to_dict(), motions=[dict(model=h.model, matrix=h.matrix.tolist(),
            support_indices=h.support_indices.tolist(), spatial_geometry_check_passed=bool(h.validated),
            status='proposal_only', independently_validated=False, layer_identity=None)
            for h in discovered.hypotheses], geometric_status=discovered.status,
        unassigned_correspondence_indices=discovered.unassigned_indices,
        independently_validated=False, layer_instances_inferred=False, drawing_ids_inferred=False,
        original_images_regenerated=False)


def _case(key, source, output, discoverer, settings):
    output.mkdir()
    directory, case = Path(source['directory']), source['report']
    sources, pairs, outputs = [], [], {}
    for row in case['sources']:
        image = row['analysis_file']
        sources.append(dict(source_id=row['source_id'], time_numerator=row['time_numerator'],
            time_denominator=row['time_denominator'], original_pixel_sha256=row['original_pixel_sha256'],
            analysis_pixel_sha256=row['analysis_pixel_sha256'],
            analysis_file=dict(image, path=str(directory/image['path'])), resize=deepcopy(row['resize'])))

    @lru_cache(maxsize=9)
    def image(source_id):
        item = sources[source_id]['analysis_file']
        verify_files({item['path']: item['sha256']})
        values = np.load(item['path'], allow_pickle=False)
        _require(values.dtype == np.float32 and list(values.shape) == item['shape']
            and np.isfinite(values).all() and np.all((values >= 0) & (values <= 255))
            and region.pixel_sha(values) == item['pixel_sha256'], 'archived analysis pixels differ from frozen source')
        return np.frombuffer(np.ascontiguousarray(values).tobytes(), np.float32).reshape(values.shape)

    try:
        for first, second in region.pair_roster():
            a, b = image(first), image(second)
            ah, bh = sources[first]['analysis_pixel_sha256'], sources[second]['analysis_pixel_sha256']
            result = discoverer(a, b, **settings)
            _require(region.pixel_sha(a) == ah and region.pixel_sha(b) == bh,
                'archived analysis input changed during RGB discovery')
            payload = _pair_result(result, ah, bh)
            item = region._save(output, f'pairs/pair-{first:03d}-{second:03d}', payload)
            outputs.update({str(output/member['path']): member['sha256'] for member in item.values()})
            pairs.append(dict(source_id=first, target_id=second, baseline=second-first,
                geometric_status=result.status, correspondence_count=len(result.source_points),
                motion_count=len(result.hypotheses), files=item))
    finally:
        image.cache_clear()
    verify_files({row['analysis_file']['path']: row['analysis_file']['sha256'] for row in sources})
    verify_files(outputs)
    report = dict(status='complete_source_only_rgb_motion_baseline', key=key, sources=sources, pairs=pairs,
        source_region_case_report=dict(path=source['path'], sha256=source['sha256']),
        source_frames=49, source_fps=24, settings=dict(settings), output_bindings=outputs,
        counts=dict(sources=49, pairs=181, correspondences=sum(row['correspondence_count'] for row in pairs),
            motions=sum(row['motion_count'] for row in pairs), empty_pairs=sum(row['correspondence_count'] == 0 for row in pairs)),
        proposal_only=True, independently_validated=False, layer_instances_inferred=False,
        drawing_ids_inferred=False, original_images_regenerated=False, truth_accessed=False)
    atomic_json(output/'report.json', report, exclusive=True)
    return report


def run(region_report, output, *, expected_sha256, discoverer=None):
    """Collect every fixed RGB pair, preserving empty/failed/unsupported results."""
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    old_threads = cv2.getNumThreads()
    cv2.setNumThreads(1)
    completed, bindings = {}, {}
    stage, key = 'authenticate_region_pack', None
    try:
        inputs = load_region_inputs(region_report, expected_sha256=expected_sha256)
        producers = freeze_producers(output, PRODUCERS)
        settings = dict(MOTION_SETTINGS, **RGB_SETTINGS)
        design = dict(policy=deepcopy(POLICY), source_report=inputs['source_report'],
            source_report_sha256=expected_sha256, input_bindings=inputs['input_bindings'],
            cases=sorted(inputs['cases']), source_design=inputs['design'], settings=settings,
            source_producer_pins=UPSTREAM_PINS, injected_callbacks=discoverer is not None,
            dependencies=_dependencies())
        atomic_json(output/'design.json', design, exclusive=True)
        bindings[str(output/'design.json')] = sha(output/'design.json')
        for key, source in sorted(inputs['cases'].items()):
            stage = 'collect_case'
            report = _case(key, source, output/key, discover_pair_motions if discoverer is None else discoverer, settings)
            path = output/key/'report.json'
            bindings = merge_bindings(bindings, report['output_bindings'], {str(path): sha(path)})
            completed[key] = dict(path=key+'/report.json', sha256=sha(path), counts=dict(report['counts']))
            atomic_json(output/'progress.json', dict(stage=stage, completed=completed))
        stage, key = 'final_freeze', None
        validate_pack(completed)
        verify_files(inputs['input_bindings'])
        verify_files(bindings)
        verify_producers(output, producers)
        result = dict(status='complete_all12_source_only_rgb_motion_baseline', design=design,
            cases=completed, counts=dict(cases=12, sources=588, pairs=2172), producers=producers,
            input_bindings=inputs['input_bindings'], output_bindings=bindings,
            all_region_inputs_unchanged=True, proposal_only=True, independently_validated=False,
            layer_instances_inferred=False, drawing_ids_inferred=False,
            original_images_regenerated=False, truth_accessed=False,
            comparison_to_region_proposals_pending=True)
        atomic_json(output/'report.json', result, exclusive=True)
        return result
    except Exception as error:
        atomic_json(output/'partial.json', dict(status='incomplete', stage=stage, key=key,
            completed=completed, error_type=type(error).__name__, error=str(error)))
        raise
    finally:
        cv2.setNumThreads(old_threads)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--region-report', type=Path, required=True)
    parser.add_argument('--region-sha256', required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    run(args.region_report, args.out, expected_sha256=args.region_sha256)


if __name__ == '__main__':
    main()
