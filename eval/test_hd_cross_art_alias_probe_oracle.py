"""Independent small integration check of the native runner's source contract."""
from contextlib import redirect_stdout
import io
import unittest

import numpy as np

from cadence.covariance_integer_drawing import CovarianceIntegerConfig
from cadence.inverse_drawing import InverseConfig
from eval.hd_entry_fixture import make_hd_entry_case
from probes.probe_hd_covariance_recovery import fit_training
from probes.probe_hd_cross_art_alias import DRAWING_ARRAYS, fit_inputs
from probes.probe_v8_full_input_covariance import FullInputObservations


class NativeAliasProbeOracleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        case=make_hd_entry_case(noise_sigma=1.7,screen_shape=(216,384))
        inputs=FullInputObservations(case)
        with redirect_stdout(io.StringIO()):
            cls.variants,cls.hashes,cls.calibration=fit_inputs(inputs)
            cls.original,cls.original_hashes,cls.original_calibration=fit_training(
                FullInputObservations(case),InverseConfig(),CovarianceIntegerConfig())

    def test_all_input_baseline_arrays_and_calibration_match_previous_producer(self):
        self.assertEqual(self.hashes,self.original_hashes)
        self.assertEqual(set(self.hashes),set(range(49)))
        self.assertEqual(self.calibration,self.original_calibration)
        for result in self.variants.values():
            for identity,original in self.original.items():
                baseline=result.baseline_drawings[identity]
                for name in DRAWING_ARRAYS:
                    self.assertEqual(getattr(baseline,name).tobytes(),getattr(original,name).tobytes(),
                                     f'{identity} baseline changed {name}')
                self.assertEqual(baseline.report,original.report)

    def test_both_budgets_preserve_all_original_support_and_information(self):
        self.assertEqual(set(self.variants),{'budget-0.25','budget-1'})
        strict,relaxed=self.variants['budget-0.25'],self.variants['budget-1']
        self.assertIs(strict.joint_drawing,relaxed.joint_drawing)
        for result in self.variants.values():
            for identity,original in self.original.items():
                selected=result.drawings[identity]
                for name in ('supported','observation_count','information_ratio'):
                    np.testing.assert_array_equal(getattr(selected,name),getattr(original,name))
                self.assertEqual(selected.outside_known,original.outside_known)
                self.assertEqual(selected.report['global_observability'],original.report['global_observability'])
                self.assertEqual(selected.report['independent_solver'],original.report['solver'])
                self.assertFalse(selected.report['solver']['is_original_per_drawing_objective_minimizer'])


if __name__=='__main__':
    unittest.main()
