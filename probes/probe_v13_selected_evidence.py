"""Bounded source-only evidence for RGB-selected defects, without drawing edits."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from probes.probe_v13_null_profile import physical_profiles, summarize
from probes.probe_v13_trajectory_metric import _hash, _write, compare_metrics
from probes.v13_selected_bundle_compat import validated_metadata


def evaluate(bundle, source, precision):
    if (bundle['source_ids'].tolist() != source['source_ids']
            or [int(np.count_nonzero(bundle['groups'] == i)) for i in (0, 1)] != source['group_counts']
            or not np.array_equal(bundle['query_original_images']-bundle['query_nuisance_predictions'],
                                   bundle['query_corrected_images'])):
        raise ValueError('selected original query sequences disagree with frozen binding')
    metric, arrays = compare_metrics(bundle)
    background, residuals = bundle['target_backgrounds'], bundle['corrected']
    energy = float(np.sum(source['original_conditional_marginal_energy']))
    cap = .25*energy+4*energy/len(background)
    query = physical_profiles(bundle['query_corrected_images'][None], background, precision)
    null = physical_profiles(background[None]+residuals, background, precision)
    groups = {}
    for group in (0, 1):
        gains = null['null_profile_gain'][bundle['groups'] == group]
        groups[str(group)] = dict(paths=len(gains), at_least_256_paths=len(gains) >= 256,
            gain=summarize(gains), above_old_null_cap=int(np.count_nonzero(gains > cap)),
            query_gain_above_empirical_max=bool(query['null_profile_gain'][0] > gains.max()))
    report = dict(identity=source['identity'], canonical_xy=source['canonical_xy'],
        full_path_metric=metric, original_metric_null_profile=dict(groups=groups,
            query={name: value[0].tolist() for name, value in query.items()}, old_raw_null_cap=cap,
            query_null_allowed=bool(query['null_profile_gain'][0] <= cap), opacity_decision=None),
        no_independent_scene_wide_success_claim=True, no_empirical_probability_bound=True,
        original_artwork_and_renderer_unchanged=True,
        duplicate_controls_must_not_be_pooled=True)
    arrays.update({'original_metric_'+name: values for name, values in null.items()})
    arrays['control_groups'] = bundle['groups']
    return report, arrays


def run(directory, out):
    directory, out = Path(directory).resolve(), Path(out).resolve()
    metadata, bound = validated_metadata(directory)
    model_paths = [Path(path) for path in metadata['imported_files'] if path.endswith('grain-model.npz')]
    if len(model_paths) != 1:
        raise ValueError('one bound original conditional model required')
    conditioned_path = model_paths[0].parent/'fit-frozen.json'
    if str(conditioned_path) not in bound:
        raise ValueError('conditioned metadata is not bound')
    conditioned = json.loads(conditioned_path.read_text())
    original_path = Path(conditioned['imported_baseline']['directory'])/'fit-frozen.json'
    if str(original_path) not in bound:
        raise ValueError('original covariance metadata is not bound')
    original = json.loads(original_path.read_text())
    precision = np.asarray(original['drawings']['a']['covariance_metric']['precision'])
    if not np.array_equal(precision, original['drawings']['b']['covariance_metric']['precision']):
        raise ValueError('different original drawing metrics')
    out.mkdir(parents=True, exist_ok=False)
    producers = {}
    for name in ('probes/probe_v13_selected_evidence.py', 'eval/test_v13_selected_evidence.py',
                 'probes/probe_v13_null_profile.py', 'probes/probe_v13_trajectory_metric.py',
                 'cadence/trajectory_drawing.py', 'cadence/covariance_integer_drawing.py'):
        path = out/'producers'/name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes((ROOT/name).read_bytes())
        producers[name] = _hash(path)
    _write(out/'design-frozen.json', dict(imported_files=bound, producers=producers,
        covariance_minimum_paths_per_group=256, covariance_validation_fits=32,
        old_metric_quantiles=[.95, .99], diagnostic_only=True,
        selection_role='user-reported visible RGB defects, not an independent success sample',
        schema_compatibility=metadata['schema_compatibility']))
    design_hash = _hash(out/'design-frozen.json')
    reports, files = {}, {}
    for key, row in metadata['files'].items():
        with np.load(directory/row['path'], allow_pickle=False) as archive:
            bundle = {name: archive[name] for name in archive.files}
        reports[key], arrays = evaluate(bundle, metadata['probes'][key], precision)
        path = out/(key+'-evidence.npz')
        np.savez_compressed(path, **arrays)
        files[key] = dict(path=path.name, sha256=_hash(path))
        print(json.dumps(dict(probe=key, **reports[key]), allow_nan=False), flush=True)
    for path, expected in bound.items():
        if _hash(path) != expected:
            raise ValueError('bound selected evidence changed during measurement')
    for name, expected in producers.items():
        if _hash(ROOT/name) != expected or _hash(out/'producers'/name) != expected:
            raise ValueError('selected evidence producer changed during measurement')
    if _hash(out/'design-frozen.json') != design_hash:
        raise ValueError('selected diagnostic design changed')
    _write(out/'report.json', dict(status='complete', probes=reports, files=files, producers=producers,
        imported_files=bound, design_sha256=design_hash, target_artwork_used=False,
        source_only=True, native_drawings_changed=False, output_video_changed=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    run(args.input, args.out)
