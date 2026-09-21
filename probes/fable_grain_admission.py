"""Fix the grain admission threshold from the completed moving-context run.

Read-only over `moving-context-mean-validation-v3`. For every case it streams
the scored groups, checks that each model's predicted RMS was fixed from
training anchors alone, and then sets one global threshold from a Gaussian
union bound over every occurrence and channel in the pack, inflated by the
worst calibration error the paired model shows anywhere.

Three controls decide whether the run means anything, and any failure exits 1:

- Every bound validation report must still hash to what the v3 report recorded,
  so the numbers come from the reviewed bytes.
- Every scored group's predicted RMS must equal the root of its training second
  moment, so admission never reads a held-out anchor.
- Admitting by a WRONG model's prediction instead must let real errors through.
  A rule that admits the same thing either way is not doing any work, and this
  is the check that can fail.

Nothing is rendered and nothing under `work/regression/` is written.

    OPENBLAS_NUM_THREADS=1 ./py -m probes.fable_grain_admission \
      --out work/fable/grain-admission-v1
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cadence.fable_grain_admission import (GATE, GroupStore, MODES, admitted_tail,
    prediction_is_training_only, rule_of_three, store_calibration, store_sweep, store_totals,
    stream_groups, summarize_group, union_bound_sigma)


ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT/'work/regression/source-diagnostics/moving-context-mean-validation-v3'
CENSUS = ROOT/'work/fable/grain-context-census-v1/report.json'
GRAIN = ('coast-grain', 'courtyard-lift-grain', 'desk-grain', 'entry-grain', 'forest-scout-grain',
    'platform-grain')
BUDGETS = (1e-2, 1e-3, 1e-4)
THRESHOLDS = (.05, .1, .15, .2, .25, .3, .4, .5, .6, .8, 1., 1.5, 2., 3.)
GRID = tuple(round(.30+.02*step, 2) for step in range(66))
# A group only enters the measured rule with a full code of headroom left
# below the auditor's gate, and only while the held-out set it rests on still
# implies under one expected exceedance across everything it would admit.
MARGIN = 3.
EXPECTED = 1.
# The measured rule is reported across a ladder of budgets rather than at one
# tuned constant, because where it lands is a finding about the estimator and
# not something a control should be adjusted until it passes.
EXPECTED_LADDER = (.5, 1., 2., 5., 10.)


def measured_rule(pack, grid, *, margin=MARGIN, expected=EXPECTED, confidence=.95):
    """Largest threshold the held-out anchors themselves support.

    Unlike the Gaussian bound this reads no tail assumption: it asks for zero
    observed exceedances, a worst observed error under `margin`, and a rule of
    three over the actual validation count that keeps the expected number of
    exceedances across the admitted occurrences under `expected`.
    """
    best = None
    for threshold in grid:
        tail = admitted_tail(pack, threshold)
        if not tail['samples'] or tail['bad'] or tail['maximum'] > margin:
            continue
        rate = rule_of_three(tail['samples'], confidence)
        if rate*tail['occurrences'] > expected:
            continue
        best = dict(threshold=threshold, admitted=tail, rate_bound=rate,
            expected_exceedances=rate*tail['occurrences'], margin=margin,
            confidence=confidence, headroom=GATE-tail['maximum'])
    return best


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def bind(run):
    """Pin the v3 report and prove every case file still hashes to its record."""
    report = json.loads((run/'report.json').read_text())
    if report.get('status') != 'complete':
        raise ValueError('v3 run is not complete')
    if report.get('native_candidate_rendered'):
        raise ValueError('v3 run claims a rendered candidate')
    cases = {}
    for key, entry in sorted(report['cases'].items()):
        path = Path(entry['path'])
        actual = sha256(path)
        cases[key] = dict(path=str(path), expected=entry['sha256'], actual=actual,
            unchanged=actual == entry['sha256'])
    return report, cases


def read_case(path):
    """Stream one case into a GroupStore, checking the training-only rule."""
    store, offenders = GroupStore(), 0
    for group in stream_groups(path):
        record = summarize_group(group)
        if not prediction_is_training_only(record):
            offenders += 1
        store.add(record)
    return store, offenders


def run(args):
    started = time.time()
    out = Path(args.out)
    out.mkdir(parents=True)
    report, cases = bind(RUN)
    unchanged = all(entry['unchanged'] for entry in cases.values())
    (out/'inputs-frozen.json').write_text(json.dumps(dict(run=str(RUN), cases=cases,
        census=str(CENSUS), census_sha256=sha256(CENSUS) if CENSUS.exists() else None,
        v3_elapsed_seconds=report.get('elapsed_seconds')), sort_keys=True, indent=1)+'\n')

    per_case, offenders, pack = {}, 0, GroupStore()
    for key in sorted(cases):
        store, bad_predictions = read_case(Path(cases[key]['path']))
        offenders += bad_predictions
        per_case[key] = dict(totals=store_totals(store),
            calibration={mode: store_calibration(store, mode) for mode in MODES},
            training_only_violations=bad_predictions)
        print(key, 'groups', len(store), 'occurrences', per_case[key]['totals']['occurrences'],
            'violations', bad_predictions, flush=True)
        if key in GRAIN:
            pack.extend(store)
        del store

    # One global rule over the grain pack. The union bound counts every
    # occurrence in the pack, not only the admitted ones, so shrinking the
    # admitted set can never invalidate the threshold it was chosen with.
    occurrences = sum(pack.occurrences)
    ratios = store_calibration(pack, 'paired')
    inflation = max(1., ratios.get('worst', 1.))
    thresholds = {}
    for budget in BUDGETS:
        sigma = union_bound_sigma(occurrences*3, budget)
        threshold = sigma/inflation
        tail = admitted_tail(pack, threshold)
        thresholds[repr(budget)] = dict(budget=budget, sigma=sigma, inflation=inflation,
            threshold=threshold, admitted=tail,
            guarantee_holds=tail['worst_realized_rmse'] <= sigma,
            no_admitted_sample_over_gate=tail['bad'] == 0,
            controls={mode: admitted_tail(pack, threshold, by=mode, report='paired')
                for mode in MODES if mode != 'paired'})

    ladder = {}
    for budget in EXPECTED_LADDER:
        found = measured_rule(pack, GRID, expected=budget)
        if found:
            found['controls'] = {mode: admitted_tail(pack, found['threshold'], by=mode, report='paired')
                for mode in MODES if mode != 'paired'}
        ladder[repr(budget)] = found
    measured = ladder[repr(EXPECTED)] or next((ladder[repr(budget)] for budget in EXPECTED_LADDER
        if ladder[repr(budget)]), None)
    measured_controls = (measured or {}).get('controls', {})
    operative = thresholds[repr(1e-3)]
    control_separates = any(entry['bad'] > 0 for entry in operative['controls'].values())
    passed = dict(all_case_files_unchanged=unchanged, no_training_only_violations=offenders == 0,
        guarantee_holds=operative['guarantee_holds'],
        no_admitted_sample_over_gate=operative['no_admitted_sample_over_gate'],
        wrong_model_admission_lets_errors_through=control_separates,
        wrong_model_fails_the_measured_rule=measured is None or any(entry['bad'] > 0
            for entry in measured_controls.values()))
    summary = dict(schema='fable_grain_admission_v1', status='complete',
        elapsed_seconds=time.time()-started, run=str(RUN), grain_cases=list(GRAIN),
        grain_occurrences=occurrences, grain_groups=len(pack), paired_calibration=ratios,
        control_calibration={mode: store_calibration(pack, mode)
            for mode in MODES if mode != 'paired'},
        thresholds=thresholds, measured_rule=measured, measured_rule_ladder=ladder,
        measured_rule_found_at_operative_budget=ladder[repr(EXPECTED)] is not None,
        sweep=store_sweep(pack, THRESHOLDS), cases=per_case,
        realized_statistics_target='every mode reports the PRIMARY paired contrast at its own '
            'certified validation anchors; only predicted_rmse differs between modes '
            '(probes/moving_context_validation.py score_contrasts(model, reference))',
        controls=passed, all_controls_passed=all(passed.values()), candidate_rendered=False,
        limitations=['Admission is calibrated on certified exterior anchors, not on interior '
            'occurrences; the union bound carries that extrapolation.',
            'Occurrence counts come from the v3 populations, not from a native render.',
            'A Gaussian tail on a bounded quantized contrast is an assumption, not a proof.'])
    (out/'report.json').write_text(json.dumps(summary, sort_keys=True, indent=1)+'\n')
    for name, value in sorted(passed.items()):
        print('control', name, value)
    print('grain occurrences', occurrences, 'inflation', round(inflation, 4))
    print('gaussian threshold', round(operative['threshold'], 5), 'admits',
        operative['admitted']['occurrences'], 'occurrences in', operative['admitted']['groups'], 'groups')
    for budget in EXPECTED_LADDER:
        found = ladder[repr(budget)]
        print('measured rule at expected <=', budget,
            ('tau %.2f admits %d occurrences' % (found['threshold'], found['admitted']['occurrences']))
            if found else 'none')
    if measured:
        tail = measured['admitted']
        print('measured threshold', measured['threshold'], 'admits', tail['occurrences'],
            'occurrences in', tail['groups'], 'groups on', tail['samples'],
            'held-out samples, worst error', round(tail['maximum'], 3),
            'expected exceedances', round(measured['expected_exceedances'], 3))
    print('all controls passed:', summary['all_controls_passed'],
        'elapsed', round(summary['elapsed_seconds'], 1))
    return 0 if summary['all_controls_passed'] else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True)
    return run(parser.parse_args())


if __name__ == '__main__':
    raise SystemExit(main())
