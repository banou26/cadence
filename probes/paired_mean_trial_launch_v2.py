"""Launch unchanged native trials with explicitly reviewed input-scope correction."""
import argparse
from functools import partial
from pathlib import Path

from probes import paired_mean_trial_inputs_v2 as corrected
from probes import paired_mean_trial_launch as previous
from probes.regression_profile_stage import read, sha
from probes.run_bucket_regression import verify_files
from probes.run_null_component_regression import merge_bindings
from probes.run_paired_mean_trial import run


ROOT = Path(__file__).resolve().parents[1]
INPUT_PRODUCERS = {'probes/paired_mean_trial_inputs_v2.py',
    'eval/test_paired_mean_trial_inputs_v2.py', 'probes/paired_mean_trial_inputs_v2_protocol.md'}
NEW_PRODUCERS = {'probes/paired_mean_trial_launch_v2.py',
    'eval/test_paired_mean_trial_launch_v2.py', 'probes/paired_mean_trial_launch_v2_protocol.md'}


def load(pins, *, readiness_path, readiness_sha256):
    """Retain every earlier proof and add the explicit corrected-loader review."""
    path = Path(readiness_path).resolve()
    verify_files({str(path): readiness_sha256})
    review = read(path)
    if (review['status'] != 'complete_paired_mean_input_v2_readiness'
            or review['findings'] != [] or review['all_reviewed_files_unchanged'] is not True
            or review['checkpoint_payloads_not_numerical_inputs'] is not True
            or not review['bindings']):
        raise ValueError('complete explicit input V2 readiness required')
    expected = {str(ROOT/name): sha(ROOT/name) for name in INPUT_PRODUCERS}
    if any(review['bindings'].get(name) != digest for name, digest in expected.items()):
        raise ValueError('readiness must bind this exact corrected input loader, tests and protocol')
    bindings = merge_bindings(review['bindings'], {str(path): readiness_sha256})
    verify_files(bindings)
    inputs = previous.load(pins, base_loader=corrected.load_trial_inputs)
    producers = merge_bindings(inputs['producers'], {name: sha(ROOT/name) for name in NEW_PRODUCERS})
    bindings = merge_bindings(inputs['bindings'], bindings,
        {str(ROOT/name): digest for name, digest in producers.items()})
    verify_files(bindings)
    return dict(inputs, producers=producers, bindings=bindings)


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument('--pins', type=Path, required=True)
    result.add_argument('--out', type=Path, required=True)
    result.add_argument('--input-readiness', type=Path, required=True)
    result.add_argument('--input-readiness-sha256', required=True)
    return result


if __name__ == '__main__':
    args = parser().parse_args()
    run(args, input_loader=partial(load, readiness_path=args.input_readiness,
        readiness_sha256=args.input_readiness_sha256))
