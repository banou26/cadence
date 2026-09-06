"""Source-only fresh port parity against frozen old-scene fitted arrays."""
import argparse
from dataclasses import dataclass
import gc
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eval.hd_entry_fixture import make_hd_entry_case
from probes.v15_scene_pipeline import FIELDS, PRODUCERS, SceneStream, _file_hash, _write, fit_scene


REFERENCES = dict(complexity=ROOT/'work/decomposition-v11/complexity-review',
    color=ROOT/'work/decomposition-v12/endpoint-preserving-review-v2')
PARITY_PRODUCERS = tuple(dict.fromkeys((*PRODUCERS, 'eval/hd_entry_fixture.py',
    'eval/hd_drawing_fixture.py', 'probes/probe_v15_pipeline_parity.py',
    'eval/test_v15_pipeline_parity.py')))


@dataclass(frozen=True)
class SourceOnlyCase:
    source_ids: tuple
    drawing_ids: tuple
    local_shape: tuple
    screen_shape: tuple
    source_observation: object


def facade(case):
    return SourceOnlyCase(tuple(case.source_ids), tuple(case.drawing_ids),
        tuple(case.local_shape), tuple(case.screen_shape), case.source_observation)


def check_source_hashes(case, expected):
    stream = SceneStream(case)
    stream.freeze()
    expected = {int(key): value for key, value in expected.items()}
    if dict(stream.expected) != expected:
        raise ValueError('old source hashes differ before any fresh fitting')
    return dict(stream.expected)


def compare_arrays(fresh, previous, *, allow_added_state=False):
    with np.load(fresh, allow_pickle=False) as archive:
        current = {key: archive[key] for key in archive.files}
    with np.load(previous, allow_pickle=False) as archive:
        old = {key: archive[key] for key in archive.files}
    added, removed = sorted(set(current)-set(old)), sorted(set(old)-set(current))
    permitted_state = allow_added_state and added == ['state'] and not old
    fields = {}
    for name in sorted(set(old) & set(current)):
        a, b = old[name], current[name]
        shape = a.shape == b.shape and a.dtype == b.dtype
        exact = shape and a.tobytes() == b.tobytes()
        row = dict(byte_exact=exact, old_shape=list(a.shape), fresh_shape=list(b.shape),
            old_dtype=a.dtype.str, fresh_dtype=b.dtype.str)
        if not exact and shape:
            row['unequal_values'] = int(np.count_nonzero(a != b))
            if a.size and np.issubdtype(a.dtype, np.number):
                finite = np.isfinite(a) & np.isfinite(b)
                row['maximum_finite_difference'] = float(np.max(np.abs(a[finite].astype(float)-b[finite]))) if finite.any() else None
        fields[name] = row
    return dict(exact=not removed and (not added or permitted_state)
        and all(row['byte_exact'] for row in fields.values()), fields=fields,
        added_fields=added, removed_fields=removed,
        declared_schema_only_addition=bool(permitted_state),
        fresh_sha256=_file_hash(fresh), previous_sha256=_file_hash(previous))


def run(out):
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(2)
    producers, bound, metadata = {}, {}, {}
    for name in PARITY_PRODUCERS:
        path = out/'producers'/name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes((ROOT/name).read_bytes())
        producers[name] = _file_hash(path)
    for stage, directory in REFERENCES.items():
        for condition in ('clean', 'grain'):
            root = directory/condition
            path = root/'fit-frozen.json'
            row = json.loads(path.read_text())
            metadata[stage, condition] = row
            bound[str(path)] = _file_hash(path)
            for item in row['files'].values():
                path = root/item['path']
                if _file_hash(path) != item['sha256']:
                    raise ValueError('old reference artifact changed: '+str(path))
                bound[str(path)] = item['sha256']
    design = dict(cases=[dict(condition=name, noise_sigma=sigma, screen_shape=[1080, 1920],
        local_shape=[680, 520]) for name, sigma in (('clean', 0.), ('grain', 1.7))],
        producers=producers, comparison_inputs=bound, old_arrays_used_for_fitting=False,
        fixture_truth_access=False, rendering=False, parameter_changes_allowed=False)
    _write(out/'design-frozen.json', design)
    design_hash = _file_hash(out/'design-frozen.json')
    results = {}
    for spec in design['cases']:
        name = spec['condition']
        case = make_hd_entry_case(noise_sigma=spec['noise_sigma'],
            screen_shape=tuple(spec['screen_shape']), local_shape=tuple(spec['local_shape']))
        source_case = facade(case)
        expected = metadata['complexity', name]['source_hashes']
        if expected != metadata['color', name]['source_hashes']:
            raise ValueError('old comparison stages have different source hashes')
        source_hashes = check_source_hashes(source_case, expected)
        _write(out/(name+'-source-parity.json'), dict(source_hashes=source_hashes,
            all49_original_source_hashes_exact=True))
        print(json.dumps(dict(case=name, stage='all49_original_source_hashes_exact')), flush=True)
        def progress(row):
            if row['stage'] != 'metric_color_tile' or row.get('tiles', 0) % 8 == 0:
                print(json.dumps(dict(case=name, **row)), flush=True)
        result = fit_scene(source_case, out/name, scene_id='old-entry-'+name, progress=progress)
        checks = {}
        for stage in REFERENCES:
            for identity in source_case.drawing_ids:
                for diagnostics in (False, True):
                    old_key = ('diagnostics-' if diagnostics else '')+identity
                    fresh_key = stage+('-diagnostics-' if diagnostics else '-')+identity
                    record = metadata[stage, name]['files'][old_key]
                    key = stage+'-'+old_key
                    checks[key] = compare_arrays(out/name/(fresh_key+'.npz'),
                        REFERENCES[stage]/name/record['path'],
                        allow_added_state=stage == 'complexity' and name == 'clean' and diagnostics)
        if result.source_hashes != source_hashes:
            raise ValueError('fresh fit source hashes differ from prechecked originals')
        results[name] = dict(exact=all(row['exact'] for row in checks.values()), checks=checks,
            source_hashes_exact=True, source_count=len(source_hashes),
            fit_sha256=_file_hash(out/name/'fit-frozen.json'))
        _write(out/(name+'-parity.json'), results[name])
        print(json.dumps(dict(case=name, stage='fresh_parity_checked', exact=results[name]['exact'])), flush=True)
        del result, case, source_case
        gc.collect()
    for path, digest in bound.items():
        if _file_hash(path) != digest:
            raise ValueError('old reference changed during parity run')
    for name, digest in producers.items():
        if _file_hash(ROOT/name) != digest or _file_hash(out/'producers'/name) != digest:
            raise ValueError('parity producer changed during fitting')
    if _file_hash(out/'design-frozen.json') != design_hash:
        raise ValueError('parity design changed during fitting')
    report = dict(status='complete', exact=all(row['exact'] for row in results.values()),
        cases=results, design_sha256=design_hash, producers=producers,
        source_hashes_checked_before_fitting=True, comparison_inputs=bound,
        prior_fitted_arrays_used_as_algorithm_input=False, truth_scoring=False,
        automatic_decomposition_claimed=False, quality_acceptance=False)
    _write(out/'report.json', report)
    print(json.dumps(dict(stage='parity_complete', exact=report['exact'], out=str(out))), flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    run(parser.parse_args().out)
