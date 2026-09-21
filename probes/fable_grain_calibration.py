"""Run the frozen calibration protocol and publish two heuristic thresholds.

Implements `work/fable/GRAIN_CALIBRATION_PROTOCOL.md`. The output is a
HEURISTIC for the native ground-truth audit to test. It is not admission, not
a bound and not a probability guarantee, and no threshold here authorizes a
render.

Every gate below is an explicit comparison against a value pinned in this file,
because the previous revision documented a protocol pin it never implemented
and accepted a receipt on a bare status string. The rule now is that nothing
is trusted for being present: it is trusted for matching a digest written down
in advance.

- The protocol, the v3 root report and the V3 independent receipt must each
  hash to the constant pinned here.
- The receipt's own bindings, every source, null, contrast, geometry and
  archived producer it recorded, become the dependency closure. They are
  verified before the first score and again at the end, a conflicting hash for
  any file is a refusal, and every summary consumed must appear in them.
- The receipt must carry its own case roster, bindings and exact-replay flags,
  not merely `status: complete`.
- The case and population rosters must match EXACTLY, so an unexpected extra
  case is refused rather than ignored.
- Every score row is bound to its population group by ordered id and exact
  occurrence mass, and every mode's per-status group and occurrence counts are
  checked against the producer's own totals.
- Thresholds are searched on the even partition only. The odd partition and
  the whole pack are evaluated at the chosen pair and never searched.
- A failed control produces a named failure state, never a limitation that
  blames something else.

What the receipt does and does not establish, stated because the gate could
otherwise read as more: it proves the archive reconstructs, not that the
originals and contexts were regenerated, and not that exterior anchor evidence
transfers to interior artwork.

    OPENBLAS_NUM_THREADS=1 ./py -m probes.fable_grain_calibration \
      --out work/fable/grain-calibration-v2
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cadence.fable_grain_calibration import (Document, EXACT, GATE, GroupColumns, INSUFFICIENT,
    MODES, SCORED, chebyshev_sigma, column_headroom_threshold, column_tail, column_totals,
    prediction_matches_training_moment, separation, summarize_group)
from probes.fable_grain_key_reconciliation import GRAIN, read_population

ROOT = Path(__file__).resolve().parents[1]
V3 = ROOT/'work/regression/source-diagnostics/moving-context-mean-validation-v3'
INDEPENDENT = ROOT/'work/regression/source-diagnostics/moving-context-mean-validation-v3-independent-v1'
PROTOCOL = ROOT/'work/fable/GRAIN_CALIBRATION_PROTOCOL.md'

# Pinned in advance. A mismatch is a refusal, not a note in the report.
PINNED = {
    'v3_report': '1249a80310b87edd5e80502c5c8fff2f583812d14d6e1a72df68081c9566f30b',
    'independent_receipt': 'f64e5fb8f1f75ce21ac7ba1448f20fe9e519d290fc08239671b79457c195b631',
    'protocol': '2d7c21ac77aa5cdee82cd51fa3b26ffcb797644c4e66f2cd4e138f241b94a862',
}
# Everything this driver actually imports and reads, transitively.
PRODUCERS = ('cadence/fable_grain_calibration.py', 'cadence/fable_grain_keys.py',
    'cadence/fable_grain_context.py', 'probes/fable_grain_calibration.py',
    'probes/fable_grain_key_reconciliation.py', 'eval/test_fable_grain_calibration.py',
    'eval/test_fable_grain_calibration_driver.py', 'eval/test_fable_grain_keys.py')
SCENES = ('coast', 'courtyard-lift', 'desk', 'entry', 'forest-scout', 'platform')
CASES = tuple(sorted(scene+'-'+condition for scene in SCENES for condition in ('clean', 'grain')))
GRID = tuple(round(.30+.02*step, 2) for step in range(66))
CONSERVATIVE, PERMISSIVE = 2., 1.
BUDGET = 1e-3


class Refused(Exception):
    """A pinned gate did not match. Nothing is read past this point."""


def sha(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def pinned(path, name):
    """Hash a file and require the constant written down here."""
    if not Path(path).exists():
        raise Refused(name+' is absent: '+str(path))
    actual = sha(path)
    if actual != PINNED[name]:
        raise Refused(name+' does not match its pin: expected '+PINNED[name]+' got '+actual)
    return actual


def authenticated_receipt():
    """The V3 independent receipt, by digest and by content.

    A bare `{"status": "complete"}` satisfied the previous revision. The digest
    pin already makes that impossible, and these checks make the requirement
    legible rather than implicit in a hash.
    """
    path = INDEPENDENT/'report.json'
    digest = pinned(path, 'independent_receipt')
    value = json.loads(path.read_text())
    required = dict(status='complete', all_bound_files_unchanged=True,
        all_contrasts_byte_exact=True, no_native_candidate_or_admission_threshold=True)
    for key, expected in required.items():
        if value.get(key) != expected:
            raise Refused('independent receipt '+key+' is '+repr(value.get(key)))
    cases = value.get('cases') or {}
    if set(cases) != set(CASES):
        raise Refused('independent receipt case roster differs from the twelve expected')
    if Path(value.get('run', '')).resolve() != V3.resolve():
        raise Refused('independent receipt does not describe this v3 run')
    bindings = value.get('bindings')
    if not isinstance(bindings, dict) or not bindings:
        raise Refused('independent receipt carries no bindings')
    return dict(sha256=digest, cases=len(cases), status=value['status'],
        bindings=bindings, binding_count=len(bindings),
        all_bound_files_unchanged=True, all_contrasts_byte_exact=True,
        establishes='archived reconstruction of the v3 run',
        does_not_establish=['fresh regeneration of originals or contexts',
            'transfer of exterior anchor evidence to interior artwork',
            'any independent-sample risk guarantee'])


def merge(graph, path, digest):
    """Merge one file into the closure, refusing a conflicting hash.

    In a quiet run this cannot fire: the receipt's leaves are verified against
    disk before anything is merged, so a second hash of an unchanged file
    agrees by construction. It is a guard against the file moving BETWEEN the
    two reads, which no full-run control can stage, so it is exercised
    directly instead.
    """
    key = str(path)
    if key in graph and graph[key] != digest:
        raise Refused('conflicting hash for '+key+': receipt has '+graph[key]
            +', this run read '+digest)
    graph[key] = digest
    return graph


def bind():
    """Pin and hash everything before a single score is consumed."""
    protocol_digest = pinned(PROTOCOL, 'protocol')
    v3_digest = pinned(V3/'report.json', 'v3_report')
    report = json.loads((V3/'report.json').read_text())
    if report.get('status') != 'complete':
        raise Refused('v3 run is not complete')
    if set(report.get('cases', {})) != set(CASES):
        raise Refused('v3 case roster is not exactly the twelve expected')
    if set(report.get('population_cases', {})) != set(CASES):
        raise Refused('v3 population roster is not exactly the twelve expected')
    receipt = authenticated_receipt()
    # The receipt's own bindings are the real closure: sources, nulls,
    # contrasts, geometry and archived producers. Hashing two dozen summary
    # files and a short live producer list leaves every one of those invisible
    # to a before-and-after comparison, which is what finding 2 was about.
    graph = dict(receipt['bindings'])
    missing = [name for name in graph if not Path(name).exists()]
    if missing:
        raise Refused('bound leaf is absent: '+repr(sorted(missing)[:4]))
    changed = [name for name, digest in graph.items() if sha(name) != digest]
    if changed:
        raise Refused('bound leaf changed since the independent replay: '
            +repr(sorted(changed)[:4]))

    def add(path, digest):
        merge(graph, path, digest)

    add(V3/'report.json', v3_digest)
    add(PROTOCOL, protocol_digest)
    add(INDEPENDENT/'report.json', receipt['sha256'])
    for kind in ('cases', 'population_cases'):
        for case in CASES:
            path = Path(report[kind][case]['path'])
            actual = sha(path)
            if actual != report[kind][case]['sha256']:
                raise Refused(kind+' file changed since the v3 run: '+case)
            # Every summary consumed must carry the same expected binding in
            # the receipt, so a file the replay never saw cannot slip in.
            if str(path) not in receipt['bindings']:
                raise Refused(kind+' file is not in the independent receipt: '+case)
            add(path, actual)
    for name in PRODUCERS:
        path = ROOT/name
        if not path.exists():
            raise Refused('declared producer is absent: '+name)
        add(path, sha(path))
    return report, graph, receipt


def bind_rows(case, population, records):
    """Bind every score row to its population group, not just the totals.

    Aggregate counts accepted duplicate ids, out-of-range ids and swapped
    per-group masses. The rows are positional in the producer, so the binding
    is: ids exactly `0..G-1` in order, and each row's occurrence mass equal to
    its population group's.
    """
    groups = population['groups']
    if len(records) != len(groups):
        raise Refused(case+': score rows and population groups differ in count')
    ids = [record['group'] for record in records]
    if ids != list(range(len(groups))):
        raise Refused(case+': score ids are not 0..G-1 in order')
    mismatched = [index for index, (record, row) in enumerate(zip(records, groups))
        if record['occurrences'] != int(row['occurrences'])]
    if mismatched:
        raise Refused(case+': occurrence mass differs at rows '+repr(mismatched[:8]))
    return len(records)


def status_totals(records):
    """Per-mode group and occurrence counts by status, from the score rows."""
    result = {}
    for mode in MODES:
        counts = {}
        for record in records:
            status = record['modes'][mode]['status']
            entry = counts.setdefault(status, dict(group_counts=0, occurrence_counts=0))
            entry['group_counts'] += 1
            entry['occurrence_counts'] += record['occurrences']
        result[mode] = counts
    return result


def check_producer_totals(case, stated, counted):
    """Every mode's per-status counts must equal the producer's own totals.

    Both directions matter: a status the producer declares and the rows do not
    contain is as wrong as the reverse, so the comparison is on the union of
    the two key sets rather than on one side's.
    """
    problems = []
    for mode in MODES:
        declared = stated.get(mode) or {}
        groups = declared.get('group_counts', {})
        masses = declared.get('occurrence_counts', {})
        for status in set(groups) | set(masses) | set(counted[mode]):
            entry = counted[mode].get(status, dict(group_counts=0, occurrence_counts=0))
            if int(groups.get(status, -1)) != entry['group_counts']:
                problems.append((mode, status, 'groups', groups.get(status), entry['group_counts']))
            if int(masses.get(status, -1)) != entry['occurrence_counts']:
                problems.append((mode, status, 'occurrences', masses.get(status),
                    entry['occurrence_counts']))
    if problems:
        raise Refused(case+': producer per-mode status totals disagree '+repr(problems[:6]))


def read_case(case, report):
    """Stream one case, bind its rows, and keep every declared population.

    Every one of the twelve is recounted and bound the same way. A clean case
    is the zero-noise control and carries real score rows, so treating it as
    empty would have refused the actual v3 tree; whether it feeds threshold
    selection is the caller's decision, not this reader's.
    """
    validation = Path(report['cases'][case]['path'])
    document = Document(validation, collect=('totals', 'key', 'status'))
    records, store, violations = [], GroupColumns(), 0
    for group in document.scores():
        record = summarize_group(group)
        if not prediction_matches_training_moment(record):
            violations += 1
        records.append(record)
        store.add(record)
    if document.collected['key'] != case:
        raise Refused(case+': validation report identity differs')
    if document.collected['status'] != 'complete':
        raise Refused(case+': validation report status is '+repr(document.collected['status']))
    counted = status_totals(records)
    check_producer_totals(case, document.collected['totals'], counted)
    result = dict(case=case, groups=len(records), training_moment_violations=violations,
        status_totals={mode: {status: dict(entry) for status, entry in counts.items()}
            for mode, counts in counted.items()},
        totals=column_totals(store),
        separation={mode: separation(records, mode) for mode in MODES if mode != 'paired'},
        ineligible={mode: dict(
            groups=sum(1 for record in records
                if record['modes'][mode]['status'] == INSUFFICIENT),
            occurrences=sum(record['occurrences'] for record in records
                if record['modes'][mode]['status'] == INSUFFICIENT)) for mode in MODES},
        exact_primary_target={mode: column_totals(store)[mode]['exact_primary_target']
            for mode in MODES})
    population = json.loads(Path(report['population_cases'][case]['path']).read_text())
    if population.get('key') != case:
        raise Refused(case+': population identity differs')
    if population.get('status') != 'all_patterns_and_anchor_geometry_frozen':
        raise Refused(case+': population status differs')
    if Path(report['cases'][case]['path']).parent != Path(
            report['population_cases'][case]['path']).parent:
        raise Refused(case+': validation and population are not the same case directory')
    frames, groups = read_population(population, case)
    bind_rows(case, population, records)
    eligible = int(population['totals'].get('eligible', -1))
    if eligible != sum(groups.values()):
        raise Refused(case+': population eligible total differs from its group masses')
    result.update(frames=len(frames), population_groups=len(groups), eligible=eligible,
        occurrences=sum(groups.values()), rows_bound=len(records),
        feeds_threshold_selection=case in GRAIN)
    return store, result


def run(args):
    started = time.time()
    out = Path(args.out)
    out.mkdir(parents=True)
    failures = []
    try:
        report, graph, receipt = bind()
    except Refused as error:
        summary = dict(schema='fable_grain_calibration_v2', status='refused_before_reading',
            reason=str(error), published=False, candidate_rendered=False,
            elapsed_seconds=time.time()-started)
        (out/'report.json').write_text(json.dumps(summary, sort_keys=True, indent=1)+'\n')
        print('refused before reading any score:', error)
        return 1
    (out/'inputs-frozen.json').write_text(json.dumps(dict(v3=str(V3), protocol=str(PROTOCOL),
        pinned=PINNED, dependency_graph=graph, v3_independent_receipt=receipt,
        frozen_at=time.time()), sort_keys=True, indent=1)+'\n')

    pack, cases = GroupColumns(), {}
    for case in CASES:
        try:
            store, result = read_case(case, report)
        except Refused as error:
            failures.append(str(error))
            cases[case] = dict(case=case, refused=str(error))
            print('refused', case, error, flush=True)
            continue
        cases[case] = result
        # Only the grain cohort feeds selection; the clean control is
        # authenticated and reported, never mixed into the pack.
        if case in GRAIN:
            pack.extend(store)
        print(case, 'groups', result['groups'], 'violations',
            result['training_moment_violations'],
            'selection cohort' if case in GRAIN else 'control', flush=True)
        del store

    selection, held_out = pack.parity(0), pack.parity(1)
    # Searched on the even partition ONLY. The odd partition and the whole pack
    # are evaluated at the chosen pair and are never searched.
    chosen = {}
    for name, headroom in (('conservative', CONSERVATIVE), ('permissive', PERMISSIVE)):
        picked = column_headroom_threshold(pack, GRID, headroom, indices=selection)
        if picked is None:
            chosen[name] = None
            failures.append('no threshold satisfies the '+name+' headroom on the selection half')
            continue
        threshold = picked['threshold']
        chosen[name] = dict(threshold=threshold, required_headroom=headroom,
            selection=picked['selection'], eligible_thresholds=picked['eligible_thresholds'],
            held_out=column_tail(pack, threshold, indices=held_out),
            whole_pack=column_tail(pack, threshold),
            controls={mode: column_tail(pack, threshold, by=mode) for mode in MODES
                if mode != 'paired'})

    occurrences = sum(pack.occurrences)
    recheck = {path: sha(Path(path)) for path in graph}
    controls = dict(all_cases_read=not failures or all('refused' not in entry for entry in cases.values()),
        dependency_graph_unchanged=recheck == graph,
        receipt_unchanged=sha(INDEPENDENT/'report.json') == PINNED['independent_receipt'],
        no_training_moment_violations=all(entry.get('training_moment_violations', 0) == 0
            for entry in cases.values()),
        both_thresholds_found=all(chosen[name] for name in chosen))
    failed = [name for name, value in controls.items() if not value]+failures
    published = not failed
    limitations = ['Not admission, not a bound, not a probability guarantee.',
        'Both partitions are retrospective parts of a population already inspected as a whole, '
        'so neither is fresh validation and the held-out figure is not independent.',
        'The headroom margins are design choices informed by v1 calibration already seen.',
        'Anchors are certified exterior positions, not interior artwork occurrences, and their '
        'correlation is unquantified, so no count of them is a sample count.',
        'The independent receipt establishes archived reconstruction only.',
        'Native arithmetic, clipping and casting are not exercised here.']
    summary = dict(schema='fable_grain_calibration_v2',
        status='complete' if published else 'complete_but_not_published',
        published=published, failed_controls=failed,
        nonpublication_reason=None if published else
            'these named controls failed: '+', '.join(failed),
        elapsed_seconds=time.time()-started, protocol=str(PROTOCOL), pinned=PINNED,
        dependency_graph=graph, recheck=recheck, v3_independent_receipt=receipt,
        cases=cases, pack_groups=len(pack), pack_occurrences=occurrences, grid=list(GRID),
        selection_groups=len(selection), held_out_groups=len(held_out),
        thresholds=chosen, controls=controls, candidate_rendered=False,
        threshold_search='even parity partition only; odd parity and the whole pack are '
            'evaluated at the chosen thresholds and never searched',
        chebyshev_requirement=dict(budget=BUDGET, occurrences=occurrences,
            sigma=chebyshev_sigma(occurrences, BUDGET) if occurrences else None,
            note='conditional: it needs a bound on the TRUE second moment, and an empirical RMS '
                'is not one, so this is the size of the gap and not a certificate'),
        claim='heuristic thresholds for a native ground-truth audit to test',
        limitations=limitations)
    (out/'report.json').write_text(json.dumps(summary, sort_keys=True, indent=1)+'\n')
    for name, value in sorted(controls.items()):
        print('control', name, value)
    for name, value in sorted(chosen.items()):
        if value:
            print(name, 'threshold', value['threshold'], 'selection admits',
                value['selection']['occurrences'], 'held out admits',
                value['held_out']['occurrences'], 'bad', value['held_out']['bad'])
    print('published:', published, ('| failed: '+', '.join(failed)) if failed else '',
        'elapsed', round(summary['elapsed_seconds'], 1))
    return 0 if published else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True)
    return run(parser.parse_args())


if __name__ == '__main__':
    raise SystemExit(main())
