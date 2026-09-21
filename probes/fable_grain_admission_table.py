"""Emit the per-group admission table a grain renderer would consume.

The admission analysis fixes two thresholds on the paired model's predicted
RMS. A renderer cannot use a threshold on its own: it needs, for the context
group it is about to fill, whether that group is admitted. A v3 group is keyed
by the pair of source-id bitmasks observed on the query and held sides, their
exterior flags and the drawing, all of which a renderer recomputes from
geometry alone, so the key is reproducible at render time.

This joins each case's population groups to its validation scores and writes
that table. It decides nothing new; the thresholds come from the admission
report and are copied, not recomputed.

The join is by position, so the control that matters is alignment: every
group's occurrence count must agree between the two files, element for
element, and the totals must agree with the admission report. A silent
off-by-one here would label the wrong groups admitted, which is exactly the
failure that would survive every downstream check.

    OPENBLAS_NUM_THREADS=1 ./py -m probes.fable_grain_admission_table \
      --out work/fable/grain-admission-table-v1
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cadence.fable_grain_admission import SCORED, stream_groups, summarize_group

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT/'work/regression/source-diagnostics/moving-context-mean-validation-v3'
ADMISSION = ROOT/'work/fable/grain-admission-v1/report.json'
GRAIN = ('coast-grain', 'courtyard-lift-grain', 'desk-grain', 'entry-grain', 'forest-scout-grain',
    'platform-grain')


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def thresholds(report):
    """The bounded and measured thresholds, copied from the admission report."""
    bounded = report['thresholds'][repr(1e-3)]
    measured = report['measured_rule']
    if measured is None:
        raise ValueError('admission report found no measured rule')
    if not report['all_controls_passed']:
        raise ValueError('admission report did not pass its controls')
    return dict(bounded=float(bounded['threshold']), measured=float(measured['threshold']))


def case_table(case, population_path, validation_path, limits):
    """One case's groups, joined and labelled, with the alignment control."""
    population = json.loads(Path(population_path).read_text())['groups']
    scores = [summarize_group(group) for group in stream_groups(validation_path)]
    if len(population) != len(scores):
        raise ValueError(case+': population and validation disagree on group count')
    aligned = all(int(row['occurrences']) == record['occurrences']
        for row, record in zip(population, scores))
    columns = dict(group=np.arange(len(scores), dtype=np.int64),
        occurrences=np.array([record['occurrences'] for record in scores], np.int64),
        query_bits=np.array([int(row['bits'][0]) for row in population], np.uint64),
        held_bits=np.array([int(row['bits'][1]) for row in population], np.uint64),
        query_exterior=np.array([bool(row['exterior'][0]) for row in population]),
        held_exterior=np.array([bool(row['exterior'][1]) for row in population]),
        source_id=np.array([int(row['source_id']) for row in population], np.int64),
        output_index=np.array([int(row['output_index']) for row in population], np.int64),
        query=np.array([[int(value) for value in row['query']] for row in population], np.int64),
        held=np.array([[int(value) for value in row['held']] for row in population], np.int64),
        scored=np.array([record['modes']['paired']['status'] == SCORED for record in scores]),
        predicted=np.array([record['modes']['paired']['predicted']
            if record['modes']['paired']['status'] == SCORED else np.inf for record in scores]))
    # An exactly cancelling group carries no estimator error at all, so it is
    # admitted by either rule; a scored one must sit under the threshold.
    exact = ~columns['scored']
    for name, limit in limits.items():
        columns['admitted_'+name] = exact | (columns['predicted'] <= limit)
    drawings = sorted({str(row['drawing_id']) for row in population})
    summary = dict(groups=len(scores), occurrences=int(columns['occurrences'].sum()),
        aligned=aligned, exact_groups=int(exact.sum()),
        exact_occurrences=int(columns['occurrences'][exact].sum()), drawings=drawings)
    for name in limits:
        admitted = columns['admitted_'+name]
        summary['admitted_'+name] = dict(groups=int(admitted.sum()),
            occurrences=int(columns['occurrences'][admitted].sum()))
    return columns, summary


def run(args):
    started = time.time()
    out = Path(args.out)
    out.mkdir(parents=True)
    report = json.loads(ADMISSION.read_text())
    limits = thresholds(report)
    v3 = json.loads((RUN/'report.json').read_text())

    bound, cases, totals = {}, {}, {name: dict(groups=0, occurrences=0) for name in limits}
    for case in GRAIN:
        population = Path(v3['population_cases'][case]['path'])
        validation = Path(v3['cases'][case]['path'])
        for path, expected in ((population, v3['population_cases'][case]['sha256']),
                (validation, v3['cases'][case]['sha256'])):
            actual = sha256(path)
            bound[str(path)] = dict(expected=expected, actual=actual, unchanged=actual == expected)
        columns, summary = case_table(case, population, validation, limits)
        np.savez_compressed(out/(case+'.npz'), **columns)
        summary['sha256'] = sha256(out/(case+'.npz'))
        cases[case] = summary
        for name in limits:
            totals[name]['groups'] += summary['admitted_'+name]['groups']
            totals[name]['occurrences'] += summary['admitted_'+name]['occurrences']
        print(case, 'groups', summary['groups'], 'aligned', summary['aligned'],
            'admitted bounded', summary['admitted_bounded']['occurrences'],
            'measured', summary['admitted_measured']['occurrences'], flush=True)

    expected = {name: (report['thresholds'][repr(1e-3)]['admitted']['occurrences'] if name == 'bounded'
        else report['measured_rule']['admitted']['occurrences']) for name in limits}
    # The report counts only groups an empirical score admitted; the table also
    # carries the exactly cancelling ones, so the table is the larger of the two.
    passed = dict(all_bound_files_unchanged=all(entry['unchanged'] for entry in bound.values()),
        every_case_aligned=all(entry['aligned'] for entry in cases.values()),
        totals_cover_the_report={name: totals[name]['occurrences'] >= expected[name]
            for name in limits} == {name: True for name in limits},
        pack_occurrences_match=sum(entry['occurrences'] for entry in cases.values())
            == report['grain_occurrences'])
    summary = dict(schema='fable_grain_admission_table_v1', status='complete',
        elapsed_seconds=time.time()-started, run=str(RUN), admission=str(ADMISSION),
        admission_sha256=sha256(ADMISSION), thresholds=limits, bound_files=bound,
        cases=cases, totals=totals, report_admitted=expected, controls=passed,
        all_controls_passed=all(passed.values()),
        key='a group is (query_bits, held_bits, query_exterior, held_exterior) over source ids '
            'for one drawing, recomputable at render time from geometry alone',
        limitations=['Admission labels a context group, not an occurrence; a renderer must still '
            'refuse an occurrence whose own support or censoring fails.',
            'Exactly cancelling groups are admitted because their stencil is empty, which is an '
            'algebraic fact about the contrast, not an accuracy measurement.'])
    (out/'report.json').write_text(json.dumps(summary, sort_keys=True, indent=1)+'\n')
    for name, value in sorted(passed.items()):
        print('control', name, value)
    for name in sorted(limits):
        print(name, 'threshold', round(limits[name], 5), 'admits', totals[name]['occurrences'],
            'occurrences in', totals[name]['groups'], 'groups')
    print('all controls passed:', summary['all_controls_passed'],
        'elapsed', round(summary['elapsed_seconds'], 1))
    return 0 if summary['all_controls_passed'] else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True)
    return run(parser.parse_args())


if __name__ == '__main__':
    raise SystemExit(main())
