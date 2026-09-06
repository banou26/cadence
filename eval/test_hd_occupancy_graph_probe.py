import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from cadence.inverse_drawing import CompositeObservation
from cadence.noise_calibration import NoiseCalibration
from probes import probe_hd_occupancy_graph as probe


class OccupancyProbeTests(unittest.TestCase):
    def test_calibration_round_trip_is_exact_and_immutable(self):
        original = NoiseCalibration(np.eye(3)*1.7, np.full(3, np.sqrt(1.7)),
            np.sqrt(1.7), True, 'test', {}, {}, {'source_ids': [0, 1, 2]})
        summary = json.loads(json.dumps(original.summary()))
        recovered = probe.calibration_from_summary(summary)
        self.assertEqual(recovered.summary(), summary)
        self.assertEqual(recovered.bgr_covariance.dtype, np.float64)
        self.assertFalse(recovered.bgr_covariance.flags.writeable)
        self.assertFalse(recovered.bgr_sigma.flags.writeable)
        summary['covariance_units'] = 'normalized'
        with self.assertRaisesRegex(ValueError, 'exactly'):
            probe.calibration_from_summary(summary)

    def test_replayed_observations_remain_whole_hash_bound(self):
        image = np.full((4, 5, 3), 20, np.float32)
        background = np.zeros_like(image)
        visible = np.ones((4, 5), bool)

        def observation(value):
            return CompositeObservation(source_id=0, drawing_id='a', time=0., image=value,
                background=background, local_to_screen=np.eye(3), unoccluded=visible)

        original = observation(image)
        source = [original]
        stream = probe.BoundObservations(
            SimpleNamespace(input_observations=lambda identity: iter(source)), 'a',
            {0: probe._observation_hash(original)})
        self.assertEqual(list(stream()), [original])
        self.assertEqual(list(stream()), [original])
        source[0] = SimpleNamespace(**vars(original))
        converted = next(stream())
        self.assertIsInstance(converted, CompositeObservation)
        self.assertEqual(probe._observation_hash(converted), probe._observation_hash(original))
        changed = image.copy()
        changed[0, 0, 0] += 1
        source[0] = observation(changed)
        with self.assertRaisesRegex(ValueError, 'observation changed'):
            list(stream())

    def test_both_candidates_freeze_before_any_target_evaluation(self):
        events = []

        def freeze(archive, out):
            out.mkdir()
            events.append(('freeze', out.name))
            frozen = dict(files={}, imported_baseline={'files': {}}, source_hashes={},
                supplied_context='test', config={}, drawings={})
            return out.name, {}, frozen, 'frozen-hash'

        def render(case, drawings, binding, out, **kwargs):
            self.assertEqual(events[:2], [('freeze', 'clean'), ('freeze', 'grain')])
            self.assertEqual(binding['label'], 'OCCUPANCY GRAPH')
            events.append(('evaluate', case))
            return dict(evaluation={'summaries': {}, 'signal_leakage': {}}, totals={})

        with tempfile.TemporaryDirectory() as directory, \
                patch.object(probe, 'PRODUCERS', ()), \
                patch.object(probe, 'freeze_case', side_effect=freeze), \
                patch.object(probe, 'render_residual_case', side_effect=render), \
                patch.object(probe, 'all_canonical_scores', return_value={}), \
                patch.object(probe, 'verify_case') as verify:
            out = Path(directory)/'new'
            report = probe.run(out, Path(directory)/'baseline')
            self.assertTrue(report['all_fits_frozen_before_any_oracle'])
            self.assertEqual(verify.call_count, 2)
            self.assertEqual(events, [('freeze', 'clean'), ('freeze', 'grain'),
                                      ('evaluate', 'clean'), ('evaluate', 'grain')])
            with self.assertRaises(FileExistsError):
                probe.run(out, Path(directory)/'baseline')

    def test_post_fit_mutation_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            candidate = out/'candidate.npz'
            candidate.write_bytes(b'frozen fitted arrays')
            frozen = dict(files={'a': dict(path=candidate.name, sha256=probe._hash_file(candidate))},
                          imported_baseline={'files': {}})
            probe.write_json(out/'fit-frozen.json', frozen)
            digest = probe._hash_file(out/'fit-frozen.json')
            probe.verify_case(out, frozen, digest)
            candidate.write_bytes(b'changed fitted arrays')
            with self.assertRaisesRegex(ValueError, 'candidate arrays changed'):
                probe.verify_case(out, frozen, digest)


if __name__ == '__main__':
    unittest.main()
