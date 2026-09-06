"""Tiny orchestration controls for the frozen spatial-nuisance experiment."""
from contextlib import ExitStack, redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from cadence.inverse_drawing import CompositeObservation
from cadence.screen_grain_conditioning import ConditionedObservation
from cadence.spatial_screen_grain import SpatialGrainPrediction
from probes.probe_hd_drawing import _observation_hash
from probes.probe_v11_conditioned_grain import OriginalStream
from probes import probe_v12_spatial_grain as probe


class SpatialGrainProbeTests(unittest.TestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.reference = self.root/'reference'
        self.reference.mkdir()
        self.producer = self.root/'producer.py'
        self.producer.write_bytes(b'frozen spatial producer\n')
        self.evidence = self.reference/'evidence.bin'
        self.evidence.write_bytes(b'unchanged imported evidence\n')
        self.observations = [CompositeObservation(i, 'a' if (i//6) % 2 == 0 else 'b', i/24,
            np.full((2, 3, 3), 100+i, np.float32), np.full((2, 3, 3), 80, np.float32),
            np.eye(3), np.ones((2, 3), bool)) for i in range(49)]
        self.hashes = {o.source_id: _observation_hash(o) for o in self.observations}
        self.case = SimpleNamespace(source_ids=tuple(range(49)), drawing_ids=('a', 'b'),
            local_shape=(2, 3), drawing_id_at_source=lambda i: self.observations[i].drawing_id,
            source_observation=lambda i: self.observations[i])
        self.baselines = {}
        for identity in self.case.drawing_ids:
            self.baselines[identity] = SimpleNamespace(
                premultiplied=np.full((2, 3, 3), 40, np.float32),
                alpha=np.full((2, 3), .5, np.float32), supported=np.ones((2, 3), bool),
                observation_count=np.full((2, 3), sum(o.drawing_id == identity
                    for o in self.observations), np.int64), information_ratio=np.ones((2, 3)),
                report={'drawing_id': identity})
        self.precision = np.eye(3)
        self.accepted = False
        self.mismatch = None
        self.fit_partitions = []
        self.fit_packets = []
        self.old_packets = []
        self.replay_partitions = []
        self.model_partitions = []

        def old_prediction(obs):
            packet = ConditionedObservation(obs, np.full((2, 3, 3), .125, np.float32),
                np.full((2, 3), .75, np.float64), self.precision)
            self.old_packets.append(packet)
            return packet

        def imported(directory):
            return SimpleNamespace(case=self.case,
                original=OriginalStream(self.case, {'source_hashes': self.hashes}),
                baseline=self.baselines, calibration=object(),
                temporal=SimpleNamespace(precision=self.precision,
                    report={'original_noise_energy': 3.}, predict=old_prediction),
                binding={'source_hashes': self.hashes},
                imported_files={str(self.evidence): probe._hash_file(self.evidence)},
                conditioned_directory=self.reference/'conditioned',
                reference_directory=directory, supplied_context='tiny supplied geometry control')

        def result(baseline):
            return SimpleNamespace(drawing=deepcopy(baseline), baseline=deepcopy(baseline),
                state=np.full((2, 3), 2, np.int8), diagnostics={}, report={'fixed_artwork_prior': True})

        def replay(inputs):
            self.replay_partitions.append([o.source_id for o in inputs.original()])
            return {key: result(value) for key, value in inputs.baseline.items()}

        def fit_spatial(factory, local_shape, **kwargs):
            self.assertEqual(local_shape, (2, 3))
            self.assertTrue(kwargs['outside_known'])
            np.testing.assert_array_equal(kwargs['precision'], self.precision)
            self.model_partitions.append([o.source_id for o in factory()])
            accepted = np.zeros((49, 2, 3), bool)
            if self.accepted:
                accepted[:, 0, 0] = True

            def predict(obs):
                return SpatialGrainPrediction(obs, np.full((2, 3, 3), 77, np.float32),
                    np.full((2, 3), 999, np.float64), self.precision, accepted[obs.source_id])

            queries = [dict(spatial_accepted=True, query_pixels=49,
                spatial_validation_energy=.1, temporal_validation_energy=.5)] if self.accepted else []
            return SimpleNamespace(predictions=np.full((49, 2, 3, 3), 77, np.float32),
                spatial_accepted=accepted, pattern_ids=np.zeros((2, 3), np.int32),
                energy_by_pattern=np.full((1, 49), 999.), mean=np.zeros(3), covariance=np.eye(3),
                report=dict(patterns=[dict(queries=queries)], covariance_shape=[3, 3],
                    spatial_accepted_pixels=int(accepted.sum())), predict=predict)

        def fit_conditioned(factory, baseline, calibration):
            packets = list(factory())
            self.fit_packets.extend(packets)
            self.fit_partitions.append([p.original.source_id for p in packets])
            fitted = result(baseline)
            if self.mismatch:
                array = getattr(fitted.drawing, self.mismatch)
                array.flat[0] = not array.flat[0] if array.dtype == bool else array.flat[0]+.25
                if array.dtype.kind in 'iu':
                    array.flat[0] += 1
            return fitted

        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(redirect_stdout(io.StringIO()))
        self.stack.enter_context(patch.object(probe, 'ROOT', self.root))
        self.stack.enter_context(patch.object(probe, 'PRODUCERS', ('producer.py',)))
        self.stack.enter_context(patch.object(probe, 'import_reference', side_effect=imported))
        self.stack.enter_context(patch.object(probe, 'replay_reference', side_effect=replay))
        self.stack.enter_context(patch.object(probe, 'fit_spatial_screen_grain', side_effect=fit_spatial))
        self.stack.enter_context(patch.object(probe, 'fit_conditioned_drawing', side_effect=fit_conditioned))
        self.stack.enter_context(patch.object(probe, 'fit_endpoint_complexity_prior', side_effect=lambda r: r))
        self.render = self.stack.enter_context(patch.object(probe, 'render_case', return_value={
            'evaluation': {'summaries': {}, 'signal_leakage': {}}, 'totals': {}}))

    def test_rejected_spatial_packets_and_all49_prior_arrays_are_exact(self):
        out = self.root/'rejected'
        _, drawings, frozen, digest = probe.freeze_case(self.reference/'clean', out)
        self.assertEqual(self.replay_partitions, [list(range(49))])
        self.assertEqual(self.model_partitions, [list(range(49))])
        self.assertEqual(self.fit_partitions, [[o.source_id for o in self.observations
            if o.drawing_id == identity] for identity in self.case.drawing_ids])
        self.assertEqual(len(self.fit_packets), 49)
        for old, fitted in zip(self.old_packets, self.fit_packets):
            self.assertIs(fitted, old)
            self.assertEqual(fitted.mean.dtype, np.float32)
            self.assertEqual(fitted.noise_energy.dtype, np.float64)
        self.assertEqual(frozen['source_hashes'], self.hashes)
        self.assertTrue(frozen['all49_fit_inputs'])
        self.assertEqual(frozen['heldout_source_ids'], [])
        self.assertTrue(frozen['nuisance_predictions_unchanged'])
        for identity, drawing in drawings.items():
            self.assertTrue(frozen['drawings'][identity]['original_best_arrays_exact'])
            with np.load(out/(identity+'.npz'), allow_pickle=False) as archive:
                for key in probe.ARRAYS:
                    np.testing.assert_array_equal(getattr(drawing, key), getattr(self.baselines[identity], key))
                    np.testing.assert_array_equal(archive[key], getattr(self.baselines[identity], key))
        self.assertEqual(digest, probe._hash_file(out/'fit-frozen.json'))
        self.render.assert_not_called()

    def test_rejected_predictions_cannot_silently_change_artwork(self):
        self.mismatch = 'alpha'
        out = self.root/'changed-art'
        with self.assertRaisesRegex(ValueError, 'all-rejected spatial predictions did not preserve exact prior output'):
            probe.freeze_case(self.reference/'clean', out)
        self.assertFalse((out/'fit-frozen.json').exists())
        self.render.assert_not_called()

    def test_accepted_spatial_predictions_cannot_promote_original_support(self):
        self.accepted = True
        for key in ('supported', 'observation_count', 'information_ratio'):
            with self.subTest(array=key):
                self.mismatch = key
                out = self.root/('changed-'+key)
                with self.assertRaisesRegex(ValueError, 'spatial conditioning changed original measured support'):
                    probe.freeze_case(self.reference/'clean', out)
                self.assertFalse((out/'fit-frozen.json').exists())
        self.render.assert_not_called()

    def test_both_case_freezes_precede_every_render_and_preserve_source_scope(self):
        out = self.root/'ordered'
        events = []
        freeze = probe.freeze_case

        def freezing(reference, destination):
            result = freeze(reference, destination)
            events.append('frozen-'+reference.name)
            return result

        def render(case, drawings, binding, destination, video=False):
            self.assertEqual(events[:2], ['frozen-clean', 'frozen-grain'])
            marker = json.loads((out/'all-fits-frozen.json').read_text())
            self.assertTrue(marker['all_candidates_fixed_before_any_oracle_scoring'])
            self.assertEqual(set(marker['cases']), {'clean', 'grain'})
            for name, record in marker['cases'].items():
                self.assertEqual(record['fit_sha256'], probe._hash_file(out/name/'fit-frozen.json'))
            self.assertEqual(binding['fitting_source_ids'], list(range(49)))
            self.assertEqual(binding['residual_source_ids'], list(range(49)))
            self.assertEqual(binding['heldout_source_ids'], [])
            self.assertEqual(binding['source_hashes'], self.hashes)
            events.append('render-'+destination.parent.name)
            return {'evaluation': {'summaries': {}, 'signal_leakage': {}}, 'totals': {}}

        self.render.side_effect = render
        with patch.object(probe, 'freeze_case', side_effect=freezing):
            probe.run(out, self.reference)
        self.assertEqual(events, ['frozen-clean', 'frozen-grain', 'render-clean', 'render-grain'])
        report = json.loads((out/'report.json').read_text())
        self.assertEqual(report['status'], 'complete')
        self.assertFalse(report['automatic_decomposition'])

    def test_mutated_import_or_producer_refuses_completion(self):
        for name, target, message in (
                ('import', self.evidence, 'frozen candidate or imported evidence changed'),
                ('producer', self.producer, 'producer changed during native experiment')):
            with self.subTest(changed=name):
                original = target.read_bytes()
                out = self.root/('mutated-'+name)

                def render(*args, **kwargs):
                    self.assertTrue((out/'all-fits-frozen.json').exists())
                    target.write_bytes(original+b'changed after freeze')
                    return {'evaluation': {'summaries': {}, 'signal_leakage': {}}, 'totals': {}}

                self.render.side_effect = render
                try:
                    with self.assertRaisesRegex(ValueError, message):
                        probe.run(out, self.reference)
                    self.assertFalse((out/'report.json').exists())
                finally:
                    target.write_bytes(original)


if __name__ == '__main__':
    unittest.main()
