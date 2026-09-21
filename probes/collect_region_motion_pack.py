"""Collect image-only region motion proposals; no oracle scoring or rendering.

The default factory creates the twelve native fixtures. Only detached resized
float32 BGR arrays cross into feature extraction. Fixture observations may
contain privileged fields, but this driver reads only their image attribute.
"""
import argparse
from collections.abc import Mapping
from dataclasses import fields, is_dataclass
from functools import lru_cache
import hashlib
from importlib.metadata import version
import json
from pathlib import Path

import cv2
import numpy as np

from cadence.region_motion_features import RegionFeatureConfig, RegionFeatures, extract_region_features
from cadence.region_motion_matching import propose_region_motions
from probes.run_bucket_regression import freeze_producers, verify_producers
from probes.run_regression import CORPUS_PRODUCERS, atomic_json, sha, specs, validate_pack


SOURCE_IDS = tuple(range(49))
DEFAULT_BASELINES = (1, 2, 4, 8)
PRODUCERS = tuple(sorted(set(CORPUS_PRODUCERS) | {
    'cadence/region_motion_features.py', 'cadence/region_motion_matching.py',
    'cadence/motion_discovery.py', 'cadence/camera.py', 'probes/collect_region_motion_pack.py',
    'eval/test_region_motion_pack.py', 'eval/test_region_motion_features.py',
    'eval/test_region_motion_matching.py', 'probes/region_motion_proposals_protocol.md',
    'probes/run_regression.py', 'probes/run_bucket_regression.py',
    'probes/regression_profile_stage.py',
}))


def pixel_sha(image):
    return hashlib.sha256(np.ascontiguousarray(image).tobytes()).hexdigest()


def pair_roster(baselines=DEFAULT_BASELINES):
    values = tuple(baselines)
    if (not values or any(isinstance(v, (bool, np.bool_))
            or not isinstance(v, (int, np.integer)) or not 1 <= v < 49 for v in values)
            or values != tuple(sorted(set(values)))):
        raise ValueError('baselines must be distinct increasing integers in [1,48]')
    return tuple((source, source + int(delta)) for source in SOURCE_IDS
                 for delta in values if source + delta < 49)


def _snapshot(value, arrays):
    if isinstance(value, np.ndarray):
        if value.dtype.hasobject or value.dtype.kind not in 'biufUS':
            raise ValueError('only numeric or string arrays may be archived')
        if value.dtype.kind in 'f' and not np.isfinite(value).all():
            raise ValueError('nonfinite proposal arrays cannot be archived')
        key = 'array_' + str(len(arrays)).zfill(5)
        arrays[key] = np.array(value, copy=True, order='C')
        return dict(__npz_array__=key, dtype=value.dtype.str, shape=list(value.shape),
                    sha256=pixel_sha(value))
    if isinstance(value, np.generic):
        return _snapshot(value.item(), arrays)
    if is_dataclass(value) and not isinstance(value, type):
        return {field.name: _snapshot(getattr(value, field.name), arrays) for field in fields(value)}
    if isinstance(value, Mapping):
        if any(not isinstance(key, str) for key in value):
            raise ValueError('structured record keys must be strings')
        return {key: _snapshot(item, arrays) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_snapshot(item, arrays) for item in value]
    if value is None or type(value) in (bool, int, float, str):
        return value
    raise ValueError('unsupported structured proposal value: ' + type(value).__name__)


def _save(directory, stem, value):
    arrays = {}
    metadata = _snapshot(value, arrays)
    # Validate scalar floats too, before publishing either member of the pair.
    json.dumps(metadata, allow_nan=False)
    base = directory / stem
    base.parent.mkdir(parents=True, exist_ok=True)
    archive, record = base.with_suffix('.npz'), base.with_suffix('.json')
    np.savez_compressed(archive, **arrays)
    atomic_json(record, metadata, exclusive=True)
    return dict(metadata=dict(path=str(record.relative_to(directory)), sha256=sha(record)),
                arrays=dict(path=str(archive.relative_to(directory)), sha256=sha(archive)))


def _load(directory, item):
    for member in item.values():
        if sha(directory / member['path']) != member['sha256']:
            raise ValueError('saved proposal input changed')
    metadata = json.loads((directory / item['metadata']['path']).read_text())
    with np.load(directory / item['arrays']['path'], allow_pickle=False) as archive:
        used = set()

        def restore(value):
            if isinstance(value, dict) and '__npz_array__' in value:
                key = value['__npz_array__']
                array = archive[key]
                if (array.dtype.str != value['dtype'] or list(array.shape) != value['shape']
                        or pixel_sha(array) != value['sha256']):
                    raise ValueError('saved proposal array differs from metadata')
                used.add(key)
                return array
            if isinstance(value, dict):
                return {key: restore(item) for key, item in value.items()}
            if isinstance(value, list):
                return [restore(item) for item in value]
            return value

        result = restore(metadata)
        if used != set(archive.files):
            raise ValueError('unaccounted proposal archive arrays')
        return result


def _default_factory(spec):
    from eval.regression_fixture import make_regression_case
    return make_regression_case(**spec['fixture_kwargs'])


def _image(case, source_id, screen_shape):
    image = case.source_observation(source_id).image
    if (not isinstance(image, np.ndarray) or image.dtype != np.float32
            or image.shape != (*screen_shape, 3) or not np.isfinite(image).all()
            or np.any((image < 0) | (image > 255))):
        raise ValueError('original must be finite float32 BGR in the declared screen shape')
    return image


def _analysis(image, width):
    height, original_width = image.shape[:2]
    target_width = min(width, original_width)
    target_height = int(round(height * target_width / original_width))
    if min(target_width, target_height) < 16:
        raise ValueError('analysis geometry must have at least sixteen pixels per side')
    resized = (cv2.resize(image, (target_width, target_height), interpolation=cv2.INTER_AREA)
               if (target_height, target_width) != (height, original_width) else image.copy())
    resized = np.array(resized, dtype=np.float32, order='C', copy=True)
    sx, sy = target_width / original_width, target_height / height
    geometry = dict(interpolation='INTER_AREA' if sx != 1 or sy != 1 else 'detached_copy',
        requested_width=width, original_shape=list(image.shape), analysis_shape=list(resized.shape),
        coordinate_convention='pixel_centers',
        original_to_analysis=[[sx, 0., (sx-1)/2], [0., sy, (sy-1)/2], [0., 0., 1.]],
        analysis_to_original=[[1/sx, 0., (1/sx-1)/2], [0., 1/sy, (1/sy-1)/2], [0., 0., 1.]])
    return resized, geometry


def _case(spec, directory, *, width, screen_shape, roster, factory, extractor, proposer):
    directory.mkdir()
    case = factory(json.loads(json.dumps(spec)))
    ids = tuple(case.source_ids)
    if (ids != SOURCE_IDS or any(isinstance(v, (bool, np.bool_))
            or not isinstance(v, (int, np.integer)) for v in ids)):
        raise ValueError('exactly the 49 original source IDs in chronological order are required')
    sources, outputs = [], {}
    for source_id in SOURCE_IDS:
        original = _image(case, source_id, screen_shape)
        original_hash = pixel_sha(original)
        analysis, geometry = _analysis(original, width)
        analysis_hash = pixel_sha(analysis)
        table = extractor(analysis)
        if pixel_sha(original) != original_hash or pixel_sha(analysis) != analysis_hash:
            raise ValueError('original or analysis pixels changed during extraction')
        if (not isinstance(table, RegionFeatures) or table.image_shape != analysis.shape[:2]
                or table.source_dtype != str(analysis.dtype) or table.source_pixel_sha256 != analysis_hash):
            raise ValueError('extracted features do not bind the exact analysis image')
        item = _save(directory, f'sources/source-{source_id:03d}', table)
        analysis_path = directory / f'sources/source-{source_id:03d}-analysis.npy'
        np.save(analysis_path, analysis, allow_pickle=False)
        analysis_file = dict(path=str(analysis_path.relative_to(directory)),
                             sha256=sha(analysis_path), pixel_sha256=analysis_hash,
                             dtype=str(analysis.dtype), shape=list(analysis.shape))
        outputs[str(analysis_path.resolve())] = analysis_file['sha256']
        for member in item.values():
            outputs[str((directory / member['path']).resolve())] = member['sha256']
        sources.append(dict(source_id=source_id, time_numerator=source_id, time_denominator=24,
            original_pixel_sha256=original_hash, original_dtype=str(original.dtype),
            analysis_pixel_sha256=analysis_hash, analysis_dtype=str(analysis.dtype),
            resize=geometry, feature_count=len(table.points), region_count=len(table.region_records),
            files=item, analysis_file=analysis_file))
        del original, analysis, table

    @lru_cache(maxsize=max(target-source for source, target in roster)+1)
    def features(source_id):
        content = _load(directory, sources[source_id]['files'])
        content['config'] = RegionFeatureConfig(**content['config'])
        return RegionFeatures(**content)

    pairs = []
    for source, target in roster:
        result = proposer(features(source), features(target))
        if not isinstance(result, Mapping):
            raise ValueError('proposal result must be a structured mapping')
        correspondence = result.get('correspondence')
        if (not isinstance(correspondence, Mapping) or not isinstance(result.get('motions'), (list, tuple))
                or result.get('independently_validated') is not False
                or result.get('layer_instances_inferred') is not False
                or result.get('drawing_ids_inferred') is not False):
            raise ValueError('proposal-only result boundary required')
        if (correspondence.get('source_pixel_sha256') != sources[source]['analysis_pixel_sha256']
                or correspondence.get('target_pixel_sha256') != sources[target]['analysis_pixel_sha256']):
            raise ValueError('proposal endpoints differ from the actual analysis images')
        item = _save(directory, f'pairs/pair-{source:03d}-{target:03d}', result)
        for member in item.values():
            outputs[str((directory / member['path']).resolve())] = member['sha256']
        pairs.append(dict(source_id=source, target_id=target, baseline=target-source,
            geometric_status=result.get('geometric_status'),
            correspondence_count=len(correspondence['source_points']),
            motion_count=len(result['motions']), files=item))
    features.cache_clear()
    for row in sources:
        if pixel_sha(_image(case, row['source_id'], screen_shape)) != row['original_pixel_sha256']:
            raise ValueError('original pixels changed before source case freeze')
    for path, expected in outputs.items():
        if sha(path) != expected:
            raise ValueError('case artifact changed before source case freeze')
    report = dict(status='complete_source_only_region_proposals', key=spec['key'], spec=spec,
        source_frames=49, source_fps=24, sources=sources, pairs=pairs,
        counts=dict(sources=49, pairs=len(pairs),
            features=sum(row['feature_count'] for row in sources),
            regions=sum(row['region_count'] for row in sources),
            correspondences=sum(row['correspondence_count'] for row in pairs),
            motions=sum(row['motion_count'] for row in pairs),
            empty_pairs=sum(row['correspondence_count'] == 0 for row in pairs)),
        output_bindings=outputs, original_pixels_reverified_after_proposals=True,
        oracle_scoring_performed=False, native_rendering_performed=False,
        independently_validated=False, rgb_baseline_comparison_pending=True)
    atomic_json(directory / 'report.json', report, exclusive=True)
    return report


def run(output, *, analysis_width=640, baselines=DEFAULT_BASELINES,
        screen_shape=(1080, 1920), source_factory=None, extractor=None, proposer=None):
    """Freeze all twelve source/proposal cases before publishing report.json.

    Injected callbacks are a testing boundary, not authenticated native evidence.
    No calibration, source context, background plate, drawing ID, true transform,
    visibility, or intermediate-time image is read by this collector.
    """
    baselines = tuple(baselines)
    roster = pair_roster(baselines)
    if (isinstance(analysis_width, (bool, np.bool_))
            or not isinstance(analysis_width, (int, np.integer)) or analysis_width < 16):
        raise ValueError('analysis width must be an integer of at least sixteen')
    screen_shape = tuple(screen_shape)
    if (len(screen_shape) != 2 or any(isinstance(v, (bool, np.bool_))
            or not isinstance(v, (int, np.integer)) or v < 16 for v in screen_shape)):
        raise ValueError('declared screen shape must contain two integer sides of at least sixteen')
    screen_shape = tuple(map(int, screen_shape))
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    previous_threads = cv2.getNumThreads()
    cv2.setNumThreads(1)
    completed = {}
    stage, key = 'producer_freeze', None
    try:
        producers = freeze_producers(output, PRODUCERS)
        design = dict(schema='image_only_region_motion_pack_v1', source_frames=49, source_fps=24,
            analysis_width=int(analysis_width), screen_shape=list(screen_shape),
            baselines=list(map(int, baselines)), pair_roster=[list(pair) for pair in roster],
            cases=specs(screen_shape),
            injected_callbacks=source_factory is not None or extractor is not None or proposer is not None,
            dependencies=dict(numpy=np.__version__, opencv=cv2.__version__,
                              scipy=version('scipy'), scikit_image=version('scikit-image')),
            oracle_scoring_performed=False, native_rendering_performed=False,
            rgb_baseline_comparison_pending=True, true_motion_scoring_pending=True,
            real_anime_validation_pending=True, independently_validated=False)
        validate_pack([spec['key'] for spec in design['cases']])
        atomic_json(output / 'design.json', design, exclusive=True)
        bindings = {str(output / 'design.json'): sha(output / 'design.json')}
        for spec in design['cases']:
            stage, key = 'collect_case', spec['key']
            report = _case(spec, output / key, width=int(analysis_width), screen_shape=screen_shape,
                roster=roster, factory=_default_factory if source_factory is None else source_factory,
                extractor=extract_region_features if extractor is None else extractor,
                proposer=propose_region_motions if proposer is None else proposer)
            path = output / key / 'report.json'
            expected = sha(path)
            bindings.update(report['output_bindings'])
            bindings[str(path)] = expected
            completed[key] = dict(path=str(path.relative_to(output)), sha256=expected,
                                  counts=json.loads(json.dumps(report['counts'])))
            atomic_json(output / 'progress.json', dict(stage=stage, completed=completed))
        stage, key = 'final_freeze', None
        validate_pack(completed)
        verify_producers(output, producers)
        for path, expected in bindings.items():
            if sha(path) != expected:
                raise ValueError('bound source/proposal artifact changed before global freeze')
        result = dict(status='complete_all12_source_only_region_motion_pack', design=design,
            cases=completed, producers=producers, output_bindings=bindings,
            counts=dict(cases=12, sources=12*49, pairs=12*len(roster)),
            all12_source_and_proposal_reports_frozen=True,
            original_reverification_scope='all49 originals per case after its proposals',
            oracle_scoring_performed=False, native_rendering_performed=False,
            independently_validated=False, rgb_baseline_comparison_pending=True,
            true_motion_scoring_pending=True, real_anime_validation_pending=True)
        atomic_json(output / 'report.json', result, exclusive=True)
        return result
    except Exception as error:
        atomic_json(output / 'partial.json', dict(status='incomplete', stage=stage, key=key,
            completed=completed, error_type=type(error).__name__, error=str(error)))
        raise
    finally:
        cv2.setNumThreads(previous_threads)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--analysis-width', type=int, default=640)
    parser.add_argument('--baselines', type=int, nargs='+', default=list(DEFAULT_BASELINES))
    args = parser.parse_args()
    cv2.setNumThreads(1)
    run(args.out, analysis_width=args.analysis_width, baselines=tuple(args.baselines))


if __name__ == '__main__':
    main()
