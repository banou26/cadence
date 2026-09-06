"""Tiny replay/provenance controls for the frozen native complexity runner."""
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
from probes.probe_hd_drawing import _observation_hash
from probes import probe_v11_endpoint_complexity as probe


class EndpointComplexityProbeTests(unittest.TestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.imported = self.root/'imported'
        self.imported.mkdir()
        self.producer = self.root/'producer.py'
        self.producer.write_bytes(b'frozen producer\n')
        archived = self.imported/'producers'/'producer.py'
        archived.parent.mkdir()
        archived.write_bytes(self.producer.read_bytes())
        baseline_dir = self.root/'baseline'
        baseline_dir.mkdir()
        evidence = baseline_dir/'evidence.bin'
        evidence.write_bytes(b'bound source evidence\n')
        self.observations = []
        self.baselines = {}
        for i in range(49):
            identity = 'a' if (i//6) % 2 == 0 else 'b'
            self.observations.append(CompositeObservation(i, identity, i/24,
                np.full((2, 3, 3), 100+i, np.float32), np.full((2, 3, 3), 80, np.float32),
                np.eye(3), np.ones((2, 3), bool)))
        for identity in ('a', 'b'):
            self.baselines[identity] = SimpleNamespace(
                premultiplied=np.full((2, 3, 3), 40., np.float32), alpha=np.full((2, 3), .5, np.float32),
                supported=np.ones((2, 3), bool), observation_count=np.full((2, 3),
                    sum(o.drawing_id == identity for o in self.observations), np.int64),
                information_ratio=np.ones((2, 3)),
                report={'drawing_id': identity, 'covariance_metric': {'precision': np.eye(3).tolist()}})
        self.hashes = {o.source_id: _observation_hash(o) for o in self.observations}
        self.binding = dict(source_hashes=self.hashes, files={str(evidence): probe._hash_file(evidence)})
        self.case = SimpleNamespace(source_ids=tuple(range(49)), drawing_ids=('a', 'b'),
            drawing_id_at_source=lambda i: self.observations[i].drawing_id,
            source_observation=lambda i: self.observations[i])
        marker = {'cases': {}, 'producers': {'producer.py': probe._hash_file(self.producer)}}
        for name in ('clean', 'grain'):
            path = self.imported/name
            path.mkdir()
            np.savez(path/'grain-model.npz', predictions=np.zeros((49, 2, 3, 3), np.float32),
                pattern_ids=np.zeros((2, 3), int), energy_by_pattern=np.ones((1, 49)))
            files = {'model': {'path': 'grain-model.npz', 'sha256': probe._hash_file(path/'grain-model.npz')}}
            for identity, drawing in self.baselines.items():
                for prefix in ('drawing', 'independent'):
                    filename = f'{prefix}-{identity}.npz'
                    np.savez(path/filename, **{key: getattr(drawing, key) for key in probe.ARRAYS})
                    files[prefix+'-'+identity] = {'path': filename, 'sha256': probe._hash_file(path/filename)}
            previous = dict(files=files, imported_baseline={'directory': str(baseline_dir)},
                calibration={}, supplied_context='tiny fixed supplied controls')
            probe.write_json(path/'fit-frozen.json', previous)
            marker['cases'][name] = {'fit_sha256': probe._hash_file(path/'fit-frozen.json')}
        probe.write_json(self.imported/'all-fits-frozen.json', marker)
        probe.write_json(self.imported/'report.json', {'status': 'complete'})
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(redirect_stdout(io.StringIO()))
        self.stack.enter_context(patch.object(probe, 'ROOT', self.root))
        self.stack.enter_context(patch.object(probe, 'PRODUCERS', ('producer.py',)))
        self.loader = self.stack.enter_context(patch.object(probe, 'load_imported_fit', return_value=(
            self.baselines, {'noise_sigma': 0, 'native_shape': [2, 3], 'local_shape': [2, 3]}, self.binding)))
        self.stack.enter_context(patch.object(probe, 'calibration_from_summary', return_value=object()))
        self.stack.enter_context(patch.object(probe, 'make_hd_entry_case', return_value=self.case))
        self.seen_partitions = []
        self.mismatch = None

        def replay(factory, baseline, calibration):
            packets = list(factory())
            self.seen_partitions.append([p.original.source_id for p in packets])
            for p in packets:
                np.testing.assert_array_equal(p.mean, np.zeros((2, 3, 3), np.float32))
                np.testing.assert_array_equal(p.noise_energy, np.ones((2, 3)))
            result = SimpleNamespace(drawing=deepcopy(baseline), baseline=deepcopy(baseline),
                diagnostics={'state': np.full((2, 3), 2, np.int8)}, report={'fixed_complexity_factor': 2})
            if self.mismatch:
                getattr(result, self.mismatch).alpha[0, 0] = .25
            return result

        self.fit = self.stack.enter_context(patch.object(probe, 'fit_conditioned_drawing', side_effect=replay))
        self.prior = self.stack.enter_context(patch.object(probe, 'fit_endpoint_complexity_prior', side_effect=lambda result: result))
        self.render = self.stack.enter_context(patch.object(probe, 'render_case', return_value={
            'evaluation': {'summaries': {}, 'signal_leakage': {}}, 'totals': {}}))
        self.oracle = self.stack.enter_context(patch.object(probe, 'all_canonical_scores', return_value={}))

    def test_valid_replay_consumes_all49_identity_partitions_before_prior(self):
        _, _, frozen, digest = probe.freeze_case(self.imported/'clean', self.root/'candidate')
        self.assertEqual(frozen['source_hashes'], self.hashes)
        self.assertTrue(frozen['all49_fit_inputs'])
        self.assertEqual(frozen['heldout_source_ids'], [])
        self.assertTrue(frozen['conditioned_replay_all_arrays_exact'])
        self.assertEqual(self.seen_partitions, [[o.source_id for o in self.observations if o.drawing_id == identity]
                                              for identity in ('a', 'b')])
        self.assertEqual(sorted(i for part in self.seen_partitions for i in part), list(range(49)))
        self.assertEqual(self.prior.call_count, 2)
        self.assertEqual(digest, probe._hash_file(self.root/'candidate'/'fit-frozen.json'))
        self.render.assert_not_called()
        self.oracle.assert_not_called()

    def test_either_original_occupancy_or_independent_array_mismatch_rejects_before_prior(self):
        for name in ('drawing', 'baseline'):
            with self.subTest(replayed_result=name):
                self.mismatch = name
                self.prior.reset_mock()
                with self.assertRaisesRegex(ValueError, 'original conditioned GLS/occupancy replay differs'):
                    probe.freeze_case(self.imported/'clean', self.root/('bad-'+name))
                self.prior.assert_not_called()
        self.render.assert_not_called()
        self.oracle.assert_not_called()

    def test_changed_imported_arrays_or_current_archived_producer_reject_before_replay(self):
        paths = (self.imported/'clean'/'grain-model.npz', self.producer,
                 self.imported/'producers'/'producer.py')
        for i, path in enumerate(paths):
            with self.subTest(path=path):
                original = path.read_bytes()
                path.write_bytes(original+b'modified')
                try:
                    self.loader.reset_mock()
                    with self.assertRaisesRegex(ValueError, 'changed'):
                        probe.freeze_case(self.imported/'clean', self.root/f'corrupt-{i}')
                    self.loader.assert_not_called()
                finally:
                    path.write_bytes(original)
        self.fit.assert_not_called()
        self.prior.assert_not_called()

    def test_both_cases_and_global_marker_precede_every_oracle_or_render(self):
        output = self.root/'ordered'
        events = []
        freeze = probe.freeze_case

        def freezing(imported, out):
            result = freeze(imported, out)
            events.append('frozen-'+imported.name)
            return result

        def check_marker(kind):
            self.assertEqual(events[:2], ['frozen-clean', 'frozen-grain'])
            marker = json.loads((output/'all-fits-frozen.json').read_text())
            self.assertEqual(set(marker['cases']), {'clean', 'grain'})
            self.assertTrue(marker['all_candidates_fixed_before_any_oracle_scoring'])
            events.append(kind)

        def rendering(case, drawings, binding, out, video=False):
            check_marker('render')
            self.assertEqual(binding['fitting_source_ids'], list(range(49)))
            self.assertEqual(binding['residual_source_ids'], list(range(49)))
            self.assertEqual(binding['heldout_source_ids'], [])
            return {'evaluation': {'summaries': {}, 'signal_leakage': {}}, 'totals': {}}

        self.render.side_effect = rendering
        self.oracle.side_effect = lambda *args: check_marker('oracle') or {}
        with patch.object(probe, 'freeze_case', side_effect=freezing):
            probe.run(output, self.imported)
        self.assertEqual(events, ['frozen-clean', 'frozen-grain', 'render', 'oracle', 'render', 'oracle'])
        self.assertEqual(json.loads((output/'report.json').read_text())['status'], 'complete')

    def test_post_freeze_import_or_producer_mutation_is_detected(self):
        for target, message in ((self.imported/'clean'/'drawing-a.npz', 'frozen candidate or imported evidence changed'),
                                (self.producer, 'producer changed during the experiment')):
            with self.subTest(target=target):
                original = target.read_bytes()
                output = self.root/('mutated-import' if target.suffix == '.npz' else 'mutated-producer')

                def rendering(*args, **kwargs):
                    self.assertTrue((output/'all-fits-frozen.json').is_file())
                    target.write_bytes(original+b'changed after freeze')
                    return {'evaluation': {'summaries': {}, 'signal_leakage': {}}, 'totals': {}}

                self.render.side_effect = rendering
                try:
                    with self.assertRaisesRegex(ValueError, message):
                        probe.run(output, self.imported)
                    self.assertFalse((output/'report.json').exists())
                finally:
                    target.write_bytes(original)


if __name__ == '__main__':
    unittest.main()
