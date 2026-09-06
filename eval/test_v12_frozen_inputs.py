"""Reference replay must not silently change the evidence for a new candidate."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from cadence.inverse_drawing import CompositeObservation
from cadence.occupancy_graph import _fingerprint
from probes import v12_frozen_inputs as module


class FrozenV12InputsTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def test_frozen_temporal_packet_preserves_exact_values_and_source_identity(self):
        obs = CompositeObservation(7, 'a', 0, np.full((2, 3, 3), 80, np.float32),
            np.full((2, 3, 3), 50, np.float32), np.eye(3), np.ones((2, 3), bool))
        (self.root/'grain-model.json').write_text(json.dumps({'sources': [
            {'source_id': 7, 'sha256': _fingerprint(obs)}]}))
        mean = np.arange(18, dtype=np.float32).reshape(1, 2, 3, 3)/10
        np.savez(self.root/'grain-model.npz', predictions=mean, pattern_ids=np.zeros((2, 3), int),
            energy_by_pattern=np.array([[.3]]), available_by_pattern=np.ones((1, 1), bool),
            mean=np.zeros(3), covariance=np.eye(3))
        model = module.FrozenTemporalModel(self.root, np.eye(3))
        packet = model.predict(obs)
        self.assertIs(packet.original, obs)
        np.testing.assert_array_equal(packet.mean, mean[0])
        np.testing.assert_array_equal(packet.noise_energy, np.full((2, 3), .3))
        for array in (packet.mean, packet.noise_energy, model.covariance):
            with self.assertRaises(ValueError):
                array.setflags(write=True)
        changed = CompositeObservation(7, 'a', 0, obs.image+1, obs.background,
            obs.local_to_screen, obs.unoccluded)
        with self.assertRaisesRegex(ValueError, 'original source bytes'):
            model.predict(changed)

    def test_global_reference_binding_rejects_unfinished_changed_producer_or_fit(self):
        directory = self.root/'run'
        for name in ('clean', 'grain', 'producers'):
            (directory/name).mkdir(parents=True)
        source = self.root/'source.py'
        source.write_bytes(b'frozen source\n')
        (directory/'producers/source.py').write_bytes(source.read_bytes())
        marker = dict(all_candidates_fixed_before_any_oracle_scoring=True,
            producers={'source.py': module._hash_file(source)}, cases={})
        for name in ('clean', 'grain'):
            path = directory/name/'fit-frozen.json'
            path.write_text('{}')
            marker['cases'][name] = dict(fit_sha256=module._hash_file(path))
        (directory/'all-fits-frozen.json').write_text(json.dumps(marker))
        (directory/'report.json').write_text('{"status":"complete"}')
        with patch.object(module, 'ROOT', self.root):
            self.assertEqual(module.checked_run(directory)[0], marker)
            for path in (source, directory/'producers/source.py', directory/'grain/fit-frozen.json'):
                before = path.read_bytes()
                path.write_bytes(before+b'changed')
                with self.assertRaisesRegex(ValueError, 'changed'):
                    module.checked_run(directory)
                path.write_bytes(before)
            (directory/'report.json').write_text('{"status":"running"}')
            with self.assertRaisesRegex(ValueError, 'completed'):
                module.checked_run(directory)

    def test_all_three_replayed_array_sets_must_match_before_candidate_work(self):
        temporal, best = self.root/'temporal', self.root/'best'
        temporal.mkdir()
        best.mkdir()
        drawing = SimpleNamespace(premultiplied=np.ones((2, 3, 3)), alpha=np.ones((2, 3)),
            supported=np.ones((2, 3), bool), observation_count=np.ones((2, 3), int),
            information_ratio=np.ones((2, 3)))
        files = {}
        for identity in ('a', 'b'):
            for path in (temporal/f'independent-{identity}.npz', temporal/f'drawing-{identity}.npz', best/f'{identity}.npz'):
                np.savez(path, **{key: getattr(drawing, key) for key in module.ARRAYS})
            files[identity] = {'path': f'{identity}.npz'}
        (best/'fit-frozen.json').write_text(json.dumps({'files': files}))
        hashes = {i: str(i) for i in range(49)}
        original = SimpleNamespace(seen=hashes)
        inputs = SimpleNamespace(reference_directory=best, conditioned_directory=temporal,
            case=SimpleNamespace(drawing_ids=('a', 'b')), original=original,
            baseline={'a': drawing, 'b': drawing}, calibration=None, binding={'source_hashes': hashes})
        fitted = SimpleNamespace(baseline=drawing, drawing=drawing)
        with patch.object(module, 'fit_conditioned_drawing', return_value=fitted), \
                patch.object(module, 'fit_endpoint_complexity_prior', side_effect=lambda value: value):
            self.assertEqual(set(module.replay_reference(inputs)), {'a', 'b'})
            for path in (temporal/'independent-a.npz', temporal/'drawing-a.npz', best/'a.npz'):
                arrays = {key: getattr(drawing, key).copy() for key in module.ARRAYS}
                arrays['alpha'][0, 0] = .5
                np.savez(path, **arrays)
                with self.assertRaisesRegex(ValueError, 'replay differs'):
                    module.replay_reference(inputs)
                np.savez(path, **{key: getattr(drawing, key) for key in module.ARRAYS})
            original.seen = {0: '0'}
            with self.assertRaisesRegex(ValueError, 'all49'):
                module.replay_reference(inputs)

    def test_post_freeze_input_change_is_rejected(self):
        path = self.root/'input'
        path.write_bytes(b'original')
        inputs = SimpleNamespace(imported_files={str(path): module._hash_file(path)})
        module.verify_inputs(inputs)
        path.write_bytes(b'modified')
        with self.assertRaisesRegex(ValueError, 'changed during experiment'):
            module.verify_inputs(inputs)


if __name__ == '__main__':
    unittest.main()
