"""Rebuild each grain case's context group keys and check them against v3.

Stage one of the reconciliation Astra asked for. It does not claim a
per-occurrence background or ownership match, which needs a pixel membership
table the population does not carry. What it does establish is stronger than
comparing tallies: the population records `query_bits_sha256` and
`held_bits_sha256` per output frame, so an independent rebuild of those bitset
fields either reproduces all 121 hashes per side per case or it does not.

Three controls, each able to fail:

- Every bound input hashes to what the v3 report recorded, before and after.
- All 121 query and 121 held bitset hashes per case match the population's.
  A tally can agree while the field differs; a hash cannot.
- The rebuilt (key, occurrences) multiset equals the population's group list
  exactly, key for key and mass for mass, with no key present on one side only.

The full V3 independent review is PENDING while this runs, so nothing here is
trial or admission readiness. Nothing is rendered and nothing outside
`work/fable/` is written.

    OPENBLAS_NUM_THREADS=1 ./py -m probes.fable_grain_key_reconciliation \
      --out work/fable/grain-key-reconciliation-v1
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cadence.fable_grain_context import collect_context_tables, support_mask
from cadence.fable_grain_keys import context_bitsets, exterior_mask, group_rows, key_of
from probes.audit_occupancy_graph import array_sha
from probes.audit_v15_scenes import geometry
from probes.probe_v15_multiscene import source_only
from probes.v15_scene_pipeline import SceneStream, observation_hash

ROOT = Path(__file__).resolve().parents[1]
V3 = ROOT/'work/regression/source-diagnostics/moving-context-mean-validation-v3'
INDEPENDENT = ROOT/'work/regression/source-diagnostics/moving-context-mean-validation-v3-independent-v1'
GRAIN = ('coast-grain', 'courtyard-lift-grain', 'desk-grain', 'entry-grain', 'forest-scout-grain',
    'platform-grain')


def sha(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def independent_state():
    """The V3 independent replay's state, pinned rather than merely looked up.

    A bare status read would let a receipt appear mid-run and turn this into
    something it is not, so the marker is recorded explicitly and rechecked,
    and its absence is stated as PENDING rather than left implied.
    """
    report = INDEPENDENT/'report.json'
    if not report.exists():
        return dict(present=False, complete=False, approval='pending',
            note='V3 independent replay has produced no receipt; this run is preparation only')
    value = json.loads(report.read_text())
    complete = value.get('status') == 'complete'
    return dict(present=True, complete=complete, status=value.get('status'), sha256=sha(report),
        approval='present_but_not_relied_upon',
        note='a receipt exists; this run still claims preparation only')


def read_population(population, key):
    """Frames and groups, refusing a shape that would flatter the comparison.

    A dict comprehension over frames silently keeps the last row for a
    duplicated index, and a Counter silently sums duplicated group keys, so a
    122-frame or 242-group population would compare as 121 and 121 and pass.
    Both are validated as exact, ordered and unique before anything is read.
    """
    frames = population['frames']
    if len(frames) != 121:
        raise ValueError(key+': expected 121 frames, found '+str(len(frames)))
    indices = [int(row['output_index']) for row in frames]
    if indices != list(range(121)):
        raise ValueError(key+': frame indices are not 0 to 120 in order')
    groups = {}
    for row in population['groups']:
        entry = (int(row['output_index']), int(row['source_id']), str(row['drawing_id']),
            int(row['bits'][0]), int(row['bits'][1]),
            bool(row['exterior'][0]), bool(row['exterior'][1]))
        if entry in groups:
            raise ValueError(key+': duplicate group key '+repr(entry))
        if int(row['occurrences']) <= 0:
            raise ValueError(key+': non-positive occurrence mass')
        groups[entry] = int(row['occurrences'])
    return {index: row for index, row in zip(indices, frames)}, Counter(groups)


def dependency_graph(v3, specs):
    """Every file actually read, so a change during replay cannot go unnoticed.

    The population JSONs alone are not the closure: the canonical support
    archives, the v3 report that names them and this probe's own producers are
    all read, and any of them could move while the replay runs.
    """
    paths = {V3/'report.json'}
    for case in GRAIN:
        paths.add(Path(v3['population_cases'][case]['path']))
        for name in specs[case]['support_files'].values():
            paths.add(Path(name))
    for name in ('cadence/fable_grain_keys.py', 'cadence/fable_grain_context.py',
            'probes/fable_grain_key_reconciliation.py', 'eval/test_fable_grain_keys.py'):
        paths.add(ROOT/name)
    return {str(path): sha(path) for path in sorted(paths)}


def reconcile_case(task):
    """Rebuild one case's bitsets and keys, and compare with the population."""
    import cv2
    from eval.regression_fixture import make_regression_case
    population_path, output = task
    cv2.setNumThreads(1)
    started = time.time()
    output.mkdir(parents=True, exist_ok=False)
    population = json.loads(Path(population_path).read_text())
    # v3's OWN spec, so any difference is my code path rather than my inputs.
    spec = population['spec']
    expected_frames, expected_groups = read_population(population, spec['key'])

    case = make_regression_case(**spec['fixture_kwargs'])
    facade = source_only(case)
    stream = SceneStream(facade)
    stream.freeze()
    if {str(i): value for i, value in stream.expected.items()} != spec['source_hashes']:
        raise ValueError('original source fingerprints differ: '+spec['key'])
    supported = {}
    for identity in ('a', 'b'):
        with np.load(spec['support_files'][identity], allow_pickle=False) as archive:
            supported[identity] = archive['supported'].copy()
    tables = {identity: collect_context_tables(stream(identity), case.local_shape,
        fingerprints=stream.expected) for identity in case.drawing_ids}
    stream.verify()

    matrices = [case.source_local_to_screen(index) for index in range(49)]
    identities = [case.drawing_id_at_source(index) for index in range(49)]
    front_a = np.asarray(case.truth._occluder[1])
    visible = front_a == 0
    screen_shape = tuple(case.screen_shape)
    rebuilt = Counter()
    query_hash_matches = held_hash_matches = 0
    held_id, held_side = None, None
    for index in range(121):
        source_id, identity, position = geometry(index, matrices, identities)
        outside = spec['outside_known'][identity]
        if source_id != held_id:
            held_id = source_id
            source = case.source_observation(source_id)
            if observation_hash(source) != spec['source_hashes'][str(source_id)]:
                raise ValueError('held original changed during the rebuild: '+spec['key'])
            translation = matrices[source_id][:2, 2]
            bits, censored = context_bitsets(tables[identity], source.background, translation,
                unoccluded=source.unoccluded)
            known, inside, _ = support_mask(supported[identity], translation, screen_shape,
                front_a, outside)
            held_side = dict(known=known, bits=bits, censored=censored,
                exterior=exterior_mask(inside, source.unoccluded, outside), hash=array_sha(bits))
        background = case.truth.background_at(index/60)
        bits, censored = context_bitsets(tables[identity], background, position, unoccluded=visible)
        known, inside, _ = support_mask(supported[identity], position, screen_shape, front_a, outside)
        query = dict(known=known, bits=bits, censored=censored,
            exterior=exterior_mask(inside, visible, outside))
        rows, masses, _counts, _unknown = group_rows(query, held_side, visible)
        expected = expected_frames[index]
        query_hash_matches += array_sha(bits) == expected['query_bits_sha256']
        held_hash_matches += held_side['hash'] == expected['held_bits_sha256']
        for row, mass in zip(rows, masses):
            key = key_of(row)
            rebuilt[(index, int(source_id), identity, key[0], key[1], key[2], key[3])] += int(mass)

    only_population = {key: value for key, value in expected_groups.items() if rebuilt[key] != value}
    only_rebuilt = {key: value for key, value in rebuilt.items() if expected_groups[key] != value}
    controls = dict(
        query_bits_hash_frames=dict(expected=121, actual=query_hash_matches,
            passed=query_hash_matches == 121),
        held_bits_hash_frames=dict(expected=121, actual=held_hash_matches,
            passed=held_hash_matches == 121),
        group_keys_identical=dict(expected=0, actual=len(only_population)+len(only_rebuilt),
            passed=not only_population and not only_rebuilt),
        occurrence_mass_identical=dict(expected=sum(expected_groups.values()),
            actual=sum(rebuilt.values()), passed=sum(expected_groups.values()) == sum(rebuilt.values())))
    report = dict(key=spec['key'], elapsed_seconds=time.time()-started,
        population=str(population_path), population_sha256=sha(population_path),
        population_groups=len(expected_groups), rebuilt_groups=len(rebuilt),
        occurrences=sum(rebuilt.values()), controls=controls,
        controls_passed=all(entry['passed'] for entry in controls.values()),
        mismatched_keys=dict(only_population=len(only_population), only_rebuilt=len(only_rebuilt),
            examples=[dict(key=list(key), population=expected_groups.get(key, 0), rebuilt=rebuilt.get(key, 0))
                for key in list(only_population)[:8]+list(only_rebuilt)[:8]]),
        independent_reconstruction=True,
        spec_source='v3 population.json spec, used verbatim so any difference is code not inputs',
        supplied_query_context_accessed=['truth.background_at', 'truth._occluder'],
        target_artwork_accessed=False, error_maps_accessed=False)
    (output/'report.json').write_text(json.dumps(report, sort_keys=True, indent=1)+'\n')
    return report


def run(args):
    started = time.time()
    out = Path(args.out)
    out.mkdir(parents=True)
    v3 = json.loads((V3/'report.json').read_text())
    if v3.get('status') != 'complete':
        raise ValueError('v3 run is not complete')
    bound, specs = {}, {}
    for case in GRAIN:
        path = Path(v3['population_cases'][case]['path'])
        bound[str(path)] = dict(expected=v3['population_cases'][case]['sha256'], actual=sha(path))
        specs[case] = json.loads(path.read_text())['spec']
    mismatched = [name for name, entry in bound.items() if entry['actual'] != entry['expected']]
    if mismatched:
        # Refuse BEFORE any source is replayed. Recording a mismatch and
        # continuing would produce numbers that read as bound evidence.
        raise ValueError('population hashes differ from the v3 report: '+repr(mismatched))
    graph = dependency_graph(v3, specs)
    pending = independent_state()
    (out/'inputs-frozen.json').write_text(json.dumps(dict(v3=str(V3), bound=bound,
        dependency_graph=graph, v3_independent_review=pending, frozen_at=time.time()),
        sort_keys=True, indent=1)+'\n')

    cases = {}
    for case in GRAIN:
        report = reconcile_case((Path(v3['population_cases'][case]['path']), out/case))
        cases[case] = {key: value for key, value in report.items() if key != 'mismatched_keys'}
        cases[case]['mismatched_keys'] = report['mismatched_keys']
        print(case, 'groups', report['rebuilt_groups'], 'occurrences', report['occurrences'],
            'query hashes', report['controls']['query_bits_hash_frames']['actual'],
            'held hashes', report['controls']['held_bits_hash_frames']['actual'],
            'controls', report['controls_passed'], flush=True)

    recheck = {path: sha(Path(path)) for path in graph}
    after = independent_state()
    passed = dict(
        all_population_hashes_matched_before_any_replay=True,
        whole_dependency_graph_unchanged=recheck == graph,
        reviewer_state_unchanged=after == pending,
        every_case_reconciled=all(entry['controls_passed'] for entry in cases.values()))
    summary = dict(schema='fable_grain_key_reconciliation_v1', status='complete',
        elapsed_seconds=time.time()-started, v3=str(V3), bound_files=bound,
        dependency_graph=graph, recheck=recheck, v3_independent_review=pending,
        v3_independent_review_after=after, cases=cases, controls=passed,
        all_controls_passed=all(passed.values()),
        stage='group keys and masses only',
        limitations=['Per-occurrence background values and pixel ownership are NOT reconciled; the '
            'population carries no pixel membership table and none is inferred here.',
            'Equal stencils are not treated as equal composites.',
            'The full V3 independent review is PENDING, so this is preparation, not readiness, '
            'and no independent approval is claimed from the marker being present or absent.',
            'Key and bitset equality does not establish per-pixel background agreement, full '
            'stencil or operator identity, or V26 support eligibility.'])
    (out/'report.json').write_text(json.dumps(summary, sort_keys=True, indent=1)+'\n')
    for name, value in sorted(passed.items()):
        print('control', name, value)
    print('all controls passed:', summary['all_controls_passed'],
        'elapsed', round(summary['elapsed_seconds'], 1))
    return 0 if summary['all_controls_passed'] else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True)
    return run(parser.parse_args())


if __name__ == '__main__':
    raise SystemExit(main())
