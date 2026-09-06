import tempfile
from pathlib import Path
import unittest

import numpy as np

from eval.test_v15_scene_pipeline import SourceFacade
from probes.probe_v15_pipeline_parity import check_source_hashes, compare_arrays, facade
from probes.v15_scene_pipeline import SceneStream


class PipelineParityTests(unittest.TestCase):
    def test_all_source_hashes_must_match_before_fit(self):
        case = facade(SourceFacade())
        stream = SceneStream(case)
        stream.freeze()
        expected = {str(key): value for key, value in stream.expected.items()}
        self.assertEqual(check_source_hashes(case, expected), dict(stream.expected))
        expected['0'] = '0'*64
        with self.assertRaisesRegex(ValueError, 'before any fresh fitting'):
            check_source_hashes(case, expected)
        self.assertFalse(hasattr(case, 'truth'))

    def test_signed_zero_change_fails_byte_parity(self):
        with tempfile.TemporaryDirectory() as temporary:
            first, second = Path(temporary)/'one.npz', Path(temporary)/'two.npz'
            np.savez(first, alpha=np.array([0.], np.float32))
            np.savez(second, alpha=np.array([-0.], np.float32))
            self.assertFalse(compare_arrays(first, second)['exact'])
            self.assertEqual(compare_arrays(first, second)['fields']['alpha']['unequal_values'], 0)

    def test_empty_clean_diagnostics_only_allow_explicit_state_addition(self):
        with tempfile.TemporaryDirectory() as temporary:
            first, second = Path(temporary)/'one.npz', Path(temporary)/'two.npz'
            np.savez(first, state=np.zeros((2, 2), np.int8))
            np.savez(second)
            self.assertFalse(compare_arrays(first, second)['exact'])
            self.assertTrue(compare_arrays(first, second, allow_added_state=True)['exact'])
            np.savez(first, state=np.zeros((2, 2), np.int8), extra=np.zeros(1))
            self.assertFalse(compare_arrays(first, second, allow_added_state=True)['exact'])


if __name__ == '__main__':
    unittest.main()
