"""Show, per frame, that v3's algebraic class is exactly V26's anchor additions.

The aggregate agreement between v3's exact-cancellation mass and V26's
5,686,274 original-anchor additions is suggestive and proves nothing on its
own: two populations can share a total and disagree everywhere. This
demonstrates the membership instead, at the finest granularity both sides
record, and it is arranged so a membership swap cannot hide inside a matching
sum.

For every grain case and every one of the 121 output frames:

- v3's exact-cancellation occurrence mass at that frame must equal V26's
  `added_pixels` at that frame.
- All exact mass must sit at frames V26 marks `coincident_original`, and none
  anywhere else.
- No empirically scored mass may sit at a coincident-original frame, which is
  the swap the frame-by-frame equality alone would not catch.

Whole-case totals must then agree with V26's own accounting, including that it
added zero intermediate occurrences.

This establishes class membership by output frame. It does NOT establish
per-pixel background agreement or operator identity, and the remaining
unavailable occurrences stay explicit and get no fallback.

    OPENBLAS_NUM_THREADS=1 ./py -m probes.fable_grain_v26_join \
      --out work/fable/grain-v26-join-v1
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cadence.fable_grain_calibration import EXACT, INSUFFICIENT, SCORED, stream_groups, summarize_group
from probes.fable_grain_key_reconciliation import GRAIN, read_population

ROOT = Path(__file__).resolve().parents[1]
V3 = ROOT/'work/regression/source-diagnostics/moving-context-mean-validation-v3'
V26 = ROOT/'work/regression/runs/v26-composite-identity-v1/review'
PRODUCERS = ('cadence/fable_grain_calibration.py', 'probes/fable_grain_v26_join.py',
    'probes/fable_grain_key_reconciliation.py')


def sha(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def case_masses(population_path, validation_path):
    """Occurrence mass per output frame, split by v3's paired status.

    The validation scores are positional against the population groups, so the
    lengths are checked before the zip rather than after: a short read would
    otherwise silently drop the tail of the population into no class at all.
    """
    population = json.loads(Path(population_path).read_text())
    read_population(population, population['spec']['key'])
    statuses = [summarize_group(group)['modes']['paired']['status']
        for group in stream_groups(validation_path)]
    if len(statuses) != len(population['groups']):
        raise ValueError('validation scores and population groups differ in length')
    masses = {status: Counter() for status in (EXACT, SCORED, INSUFFICIENT)}
    for row, status in zip(population['groups'], statuses):
        masses[status][int(row['output_index'])] += int(row['occurrences'])
    return masses


def join_case(case):
    """One case's per-frame comparison against V26's accepted report."""
    population_path = V3/case/'population.json'
    validation_path = V3/case/'validation.json'
    report = json.loads((V26/case/'report.json').read_text())
    masses = case_masses(population_path, validation_path)
    frames = report['frames']
    if len(frames) != 121 or [row['output_index'] for row in frames] != list(range(121)):
        raise ValueError(case+': V26 report does not carry 121 ordered frames')

    equal_frames = coincident_frames = 0
    exact_at_coincident = exact_elsewhere = scored_at_coincident = 0
    disagreements = []
    for row in frames:
        index = int(row['output_index'])
        exact, scored = masses[EXACT][index], masses[SCORED][index]
        added = int(row['added_pixels'])
        if exact == added:
            equal_frames += 1
        elif len(disagreements) < 8:
            disagreements.append(dict(output_index=index, v3_exact=exact, v26_added=added,
                coincident_original=bool(row['coincident_original'])))
        if row['coincident_original']:
            coincident_frames += 1
            exact_at_coincident += exact
            scored_at_coincident += scored
        else:
            exact_elsewhere += exact
    controls = dict(
        per_frame_exact_equals_v26_added=dict(expected=121, actual=equal_frames,
            passed=equal_frames == 121),
        no_exact_mass_away_from_a_coincident_original=dict(expected=0, actual=exact_elsewhere,
            passed=exact_elsewhere == 0),
        no_scored_mass_at_a_coincident_original=dict(expected=0, actual=scored_at_coincident,
            passed=scored_at_coincident == 0),
        exact_total_matches_v26_anchor_additions=dict(
            expected=int(report['added_source_anchor_occurrences']), actual=exact_at_coincident,
            passed=exact_at_coincident == int(report['added_source_anchor_occurrences'])),
        v26_added_no_intermediate_occurrences=dict(expected=0,
            actual=int(report['added_intermediate_occurrences']),
            passed=int(report['added_intermediate_occurrences']) == 0),
        no_insufficient_mass=dict(expected=0, actual=sum(masses[INSUFFICIENT].values()),
            passed=not sum(masses[INSUFFICIENT].values())))
    return dict(key=case, coincident_frames=coincident_frames,
        exact_occurrences=sum(masses[EXACT].values()),
        scored_occurrences=sum(masses[SCORED].values()),
        v26_added_source_anchor=int(report['added_source_anchor_occurrences']),
        v26_added_intermediate=int(report['added_intermediate_occurrences']),
        v26_regression_detected=bool(report['regression_detected']),
        controls=controls, controls_passed=all(entry['passed'] for entry in controls.values()),
        disagreements=disagreements)


def run(args):
    started = time.time()
    out = Path(args.out)
    out.mkdir(parents=True)
    graph = {}
    for case in GRAIN:
        for path in (V3/case/'population.json', V3/case/'validation.json', V26/case/'report.json'):
            graph[str(path)] = sha(path)
    for name in PRODUCERS:
        graph[str(ROOT/name)] = sha(ROOT/name)
    (out/'inputs-frozen.json').write_text(json.dumps(dict(v3=str(V3), v26=str(V26),
        dependency_graph=graph, frozen_at=time.time()), sort_keys=True, indent=1)+'\n')

    cases, exact_total, scored_total = {}, 0, 0
    for case in GRAIN:
        report = join_case(case)
        cases[case] = report
        exact_total += report['exact_occurrences']
        scored_total += report['scored_occurrences']
        print(case, 'exact', report['exact_occurrences'], 'scored', report['scored_occurrences'],
            'coincident frames', report['coincident_frames'],
            'controls', report['controls_passed'], flush=True)

    recheck = {path: sha(Path(path)) for path in graph}
    passed = dict(every_case_joined=all(entry['controls_passed'] for entry in cases.values()),
        dependency_graph_unchanged=recheck == graph,
        no_case_regressed_in_v26=not any(entry['v26_regression_detected'] for entry in cases.values()))
    summary = dict(schema='fable_grain_v26_join_v1', status='complete',
        elapsed_seconds=time.time()-started, v3=str(V3), v26=str(V26),
        dependency_graph=graph, recheck=recheck, cases=cases,
        exact_occurrences=exact_total, scored_occurrences=scored_total,
        pack_occurrences=exact_total+scored_total, controls=passed,
        all_controls_passed=all(passed.values()),
        establishes='class membership by output frame between v3 and accepted V26',
        limitations=['Per-pixel background agreement and operator identity are NOT established.',
            'Frame-level membership does not license any threshold or native run.',
            'The occurrences outside both classes stay unavailable and get no fit fallback.'])
    (out/'report.json').write_text(json.dumps(summary, sort_keys=True, indent=1)+'\n')
    for name, value in sorted(passed.items()):
        print('control', name, value)
    print('exact', exact_total, 'scored', scored_total, 'pack', exact_total+scored_total)
    print('all controls passed:', summary['all_controls_passed'],
        'elapsed', round(summary['elapsed_seconds'], 1))
    return 0 if summary['all_controls_passed'] else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True)
    return run(parser.parse_args())


if __name__ == '__main__':
    raise SystemExit(main())
