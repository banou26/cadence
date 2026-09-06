"""Interpret completed V17 reports without changing the frozen trial."""
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[4]
OUT = Path(__file__).resolve().parent
RUNS = ROOT / 'work/regression/runs'
SCENES = ('entry', 'platform', 'desk', 'coast', 'forest-scout', 'courtyard-lift')


def sha(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def main():
    marker = RUNS / 'v17-profile-v1/all-fits-frozen.json'
    assert json.loads(marker.read_text())['status'] == 'complete'
    bindings = {str(marker): sha(marker), str(Path(__file__)): sha(Path(__file__))}
    rows = {}
    for scene in SCENES:
        key = scene + '-grain'
        paths = [RUNS / name / 'review' / key / 'report.json'
                 for name in ('v16-context-v2-gates', 'v17-profile-v1')]
        prior, current = [json.loads(path.read_text()) for path in paths]
        for path in paths:
            bindings[str(path)] = sha(path)
        assert prior['status'] == current['status'] == 'complete'
        previous_leaking = sum(item['true_opaque_leaking'] for item in prior['canonical_risks'].values())
        current_leaking = sum(item['true_opaque_leaking'] for item in current['canonical_risks'].values())
        comparison = current['reference_comparison']
        rows[key] = dict(
            previous_bad=comparison['previous_bad'], current_bad=comparison['current_bad'],
            newly_bad=comparison['common_newly_bad'], resolved=comparison['common_resolved'],
            amplified=comparison['common_already_bad_amplified'],
            previous_true_opaque_leaking=previous_leaking,
            current_true_opaque_leaking=current_leaking,
            added_true_opaque_leaking=current_leaking - previous_leaking,
            previous_absolute_canonical_risks=prior['canonical_risks'],
            current_absolute_canonical_risks=current['canonical_risks'],
        )
    result = dict(
        status='complete', input_bindings=bindings, cases=rows,
        totals={field: sum(row[field] for row in rows.values()) for field in (
            'previous_bad', 'current_bad', 'newly_bad', 'resolved', 'amplified',
            'previous_true_opaque_leaking', 'current_true_opaque_leaking', 'added_true_opaque_leaking')},
        label_clarification=(
            'The independent case reports copy reference_canonical_risks under the label '
            'previous_candidate_truth_risks. That field is CURRENT absolute risks with transition '
            'comparisons against the previous candidate, not the previous absolute risk counts. '
            'This supplement reads each actual prior canonical_risks field for the correct comparison. '
            'Full-map recounts and canonical byte checks are unaffected.'),
        interpretation=[
            'The trial decreases total supported errors over four codes but fails the fixed no-regression gate.',
            'Newly leaky opaque counts are canonical texels; error counts are 121-query screen-pixel instances.',
            'Reported bounded detail causes are not full-frame cause frequencies.',
            'Energy minimization and unchanged support do not certify recovered artwork.',
        ],
    )
    for path, digest in bindings.items():
        assert sha(Path(path)) == digest
    with (OUT / 'interpretation.json').open('x') as target:
        json.dump(result, target, indent=2, allow_nan=False)
        target.write('\n')
    print(json.dumps(result['totals']))


if __name__ == '__main__':
    main()
