"""Training-only HD spatial-prior fit; no holdout scoring or target-truth access."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from cadence.inverse_drawing import CompositeObservation
from cadence.noise_calibration import calibrate_noise
from cadence.spatial_integer_drawing import SpatialIntegerConfig, fit_spatial_integer_drawing
from eval.hd_drawing_fixture import make_hd_drawing_case
from probes.probe_hd_drawing import _observation_hash


def run(output, noise_sigma=1.7):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    case = make_hd_drawing_case(noise_sigma=noise_sigma)
    training = set(case.training_source_ids)
    fingerprints, reports = {}, {}
    started = time.monotonic()
    for identity in case.drawing_ids:
        def observations():
            for observation in case.input_observations(identity):
                if observation.source_id not in training or observation.drawing_id != identity:
                    raise ValueError('nontraining observation rejected')
                fingerprint = _observation_hash(observation)
                if fingerprints.setdefault(observation.source_id, fingerprint) != fingerprint:
                    raise ValueError('training pixels changed between calibration and fitting')
                yield CompositeObservation(**vars(observation))

        calibration = calibrate_noise(observations())
        print(f'{identity}: calibration sigma={calibration.pooled_sigma:.6f}, reliable={calibration.reliable}', flush=True)
        drawing = fit_spatial_integer_drawing(observations(), case.local_shape,
                                             noise_calibration=calibration, outside_known=True)
        np.savez_compressed(output / f'drawing-{identity}.npz', premultiplied=drawing.premultiplied,
                            alpha=drawing.alpha, supported=drawing.supported,
                            observation_count=drawing.observation_count,
                            information_ratio=drawing.information_ratio)
        reports[identity] = drawing.report
        print(f'{identity}: {drawing.report["solver"]}', flush=True)
    if set(fingerprints) != training:
        raise ValueError('not every training source was consumed')
    producers = ('cadence/spatial_integer_drawing.py', 'cadence/integer_drawing.py',
                 'cadence/noise_calibration.py', 'eval/hd_drawing_fixture.py', __file__)
    report = dict(complete=True, elapsed_seconds=time.monotonic() - started,
                  scope='training-only fit; no target truth or heldout evaluation',
                  fixture_noise_sigma=noise_sigma, noise_parameter_used_for_inference=False,
                  screen_shape=case.screen_shape, local_shape=case.local_shape,
                  settings=vars(SpatialIntegerConfig()), training_fingerprints=fingerprints, drawings=reports,
                  producers={name: hashlib.sha256(Path(name).read_bytes()).hexdigest() for name in producers})
    (output / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True)
    parser.add_argument('--noise-sigma', type=float, default=1.7)
    args = parser.parse_args()
    run(args.out, args.noise_sigma)
