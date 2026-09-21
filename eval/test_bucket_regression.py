"""Native bucket candidate boundary and source-only integration controls."""
from pathlib import Path
from types import SimpleNamespace
import tempfile
import sys
import unittest
from unittest.mock import patch

import numpy as np

from cadence.contextual_composite import ContextualCompositeResult
from cadence.inverse_drawing import CompositeObservation
from probes.audit_bucket_regression import apply_exact_bucket_fill, verify_suite, verify_bucket_contract
from probes.regression_profile_stage import read, sha
from probes.run_bucket_regression import fit_case, POLICY, NEW_PRODUCERS, _frozen_suite
from probes.run_regression import atomic_json, specs
from probes.v15_scene_pipeline import observation_hash


def packet(image, supported):
    return ContextualCompositeResult(image, supported, supported,
        dict(scope='explicit synthetic clean evidence'))


def tiny_case():
    images = []
    for index, bg in enumerate((10., 20., 10., 30., 40., 30.)):
        identity = 'a' if index < 3 else 'b'
        background = np.full((3, 4, 3), bg, np.float32)
        image = np.float32(100. if identity == 'a' else 60.)+.5*background
        images.append(CompositeObservation(index, identity, index/24, image,
            background, np.eye(3), np.ones((3, 4), bool)))
    return SimpleNamespace(source_ids=tuple(range(6)), drawing_ids=('a', 'b'),
        screen_shape=(3, 4), local_shape=(3, 4), source_observation=images.__getitem__,
        drawing_id_at_source=lambda index: images[index].drawing_id)


class BucketRegressionTests(unittest.TestCase):
    def test_archived_verifier_cannot_poison_spawned_worker_import_paths(self):
        paths = sys.path.copy()
        def archived(directory):
            sys.path.insert(0, '/old-snapshot/without-new-modules')
            return 'verified'
        with patch('probes.run_bucket_regression._archived_suite', side_effect=archived):
            self.assertEqual(_frozen_suite(Path('unused')), 'verified')
        self.assertEqual(sys.path, paths)
        def failure(directory):
            archived(directory)
            raise ValueError('broken archive')
        with patch('probes.run_bucket_regression._archived_suite', side_effect=failure), \
                self.assertRaisesRegex(ValueError, 'broken archive'):
            _frozen_suite(Path('unused'))
        self.assertEqual(sys.path, paths)

    def test_fill_preserves_old_supported_pixels_exactly(self):
        original = np.arange(18, dtype=np.float32).reshape(2, 3, 3)
        supported = np.array([[True, False, False], [True, True, False]])
        exact = np.full_like(original, 112.)
        visible = np.array([[True, True, False], [True, False, True]])
        source = np.full_like(original, 201.)
        result, known, applied = apply_exact_bucket_fill(original, supported, source,
            packet(exact, visible), clean_confirmed=True)
        np.testing.assert_array_equal(applied, [[False, True, False], [False, False, True]])
        self.assertEqual(result[supported].tobytes(), original[supported].tobytes())
        np.testing.assert_array_equal(result[applied], exact[applied])
        np.testing.assert_array_equal(known, supported | applied)
        np.testing.assert_array_equal(original, np.arange(18, dtype=np.float32).reshape(2, 3, 3))

    def test_exact_query_is_not_combined_with_approximate_held_fit(self):
        original = np.full((1, 1, 3), 80., np.float32)
        source = np.full_like(original, 100.)
        exact = np.full_like(original, 112.)
        result, supported, _ = apply_exact_bucket_fill(original, np.zeros((1, 1), bool),
            source, packet(exact, np.ones((1, 1), bool)), clean_confirmed=True)
        np.testing.assert_array_equal(result, exact)
        self.assertTrue(supported.all())
        # Reusing an approximate donor=20 would instead emit192, a new error.
        self.assertFalse(np.array_equal(result, exact+(source-20)))

    def test_grain_abstains_without_copying_or_changing_support(self):
        original = np.full((2, 3, 3), 99., np.float32)
        supported = np.zeros((2, 3), bool)
        result, known, applied = apply_exact_bucket_fill(original, supported, original,
            packet(np.full_like(original, 150.), np.ones_like(supported)), clean_confirmed=False)
        self.assertIs(result, original)
        self.assertIs(known, supported)
        self.assertFalse(applied.any())

    def test_empty_and_fully_supported_updates_are_noops(self):
        original = np.zeros((2, 3, 3), np.float32)
        for known, available in ((np.ones((2, 3), bool), np.ones((2, 3), bool)),
                                 (np.zeros((2, 3), bool), np.zeros((2, 3), bool))):
            result, supported, applied = apply_exact_bucket_fill(original, known, original,
                packet(np.ones_like(original), available), clean_confirmed=True)
            self.assertIs(result, original)
            self.assertIs(supported, known)
            self.assertFalse(applied.any())

    def test_invalid_inputs_fail_before_changing_base(self):
        original = np.zeros((2, 3, 3), np.float32)
        known = np.zeros((2, 3), bool)
        for flag in (1, np.bool_(True), 'clean'):
            with self.assertRaises(ValueError):
                apply_exact_bucket_fill(original, known, original,
                    packet(original, known), clean_confirmed=flag)
        invalid = original.copy()
        invalid[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            apply_exact_bucket_fill(original, known, original,
                packet(invalid, known), clean_confirmed=True)
        self.assertFalse(original.any())

    def test_source_only_fit_replays_originals_and_archives_buckets(self):
        case = tiny_case()
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            fit = dict(fixture_kwargs={}, source_hashes={str(i): observation_hash(case.source_observation(i))
                for i in case.source_ids}, files={})
            for identity in ('a', 'b'):
                target = directory/('current-'+identity+'.npz')
                supported = np.zeros((3, 4), bool)
                supported[0, 0] = True
                np.savez_compressed(target, supported=supported)
                fit['files']['current-'+identity] = dict(path=target.name, sha256=sha(target))
            base = directory/'base.json'
            atomic_json(base, fit)
            with patch('eval.regression_fixture.make_regression_case', return_value=case), \
                    patch('probes.run_bucket_regression.case_contract', return_value=(True, 'explicit test clean contract')):
                key, record = fit_case(('tiny-clean', base, fit, directory/'candidate'))
            self.assertEqual(key, 'tiny-clean')
            result = read(record['fit_path'])
            self.assertEqual(result['policy'], POLICY)
            self.assertEqual(result['source_hashes'], fit['source_hashes'])
            for identity in ('a', 'b'):
                self.assertEqual(result['reports'][identity]['eligible_candidate_pixels'], 11)
                self.assertEqual(result['reports'][identity]['eligible_buckets'], 11)
                self.assertEqual(len(result['reports'][identity]['source_ids']), 3)

    def test_source_only_fit_rejects_changed_original_hashes(self):
        case = tiny_case()
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            fit = dict(fixture_kwargs={}, source_hashes={str(i): '0'*64 for i in case.source_ids})
            with patch('eval.regression_fixture.make_regression_case', return_value=case), \
                    self.assertRaisesRegex(ValueError, 'original sources'):
                fit_case(('tiny-clean', directory/'unused.json', fit, directory/'candidate'))

    def test_incomplete_pack_is_rejected_before_candidate_or_oracle_access(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            atomic_json(directory/'all-fits-frozen.json', dict(cases={'entry-clean': {}}, status='complete'))
            atomic_json(directory/'suite-design.json', dict(cases=['entry-clean']))
            with self.assertRaisesRegex(ValueError, 'all six'):
                verify_suite(directory)

    def test_new_helpers_and_their_controls_are_bound(self):
        for name in ('cadence/contextual_buckets.py', 'eval/test_contextual_buckets.py',
                     'probes/run_bucket_regression.py', 'probes/audit_bucket_regression.py',
                     'eval/test_bucket_regression.py', 'tools/layered.py'):
            self.assertIn(name, NEW_PRODUCERS)

    def test_saved_evidence_must_match_original_clean_contract_and_policy(self):
        report = dict(minimum_views=2, zero_noise_confirmed=True,
                      zero_noise_provenance='independent original contract')
        verify_bucket_contract(report, True, report['zero_noise_provenance'])
        for changes in (dict(minimum_views=3), dict(minimum_views=2.),
                        dict(zero_noise_confirmed=1), dict(zero_noise_confirmed=False),
                        dict(zero_noise_provenance='rewritten provenance')):
            with self.assertRaisesRegex(ValueError, 'frozen repeat or clean-source contract'):
                verify_bucket_contract(report | changes, True, report['zero_noise_provenance'])

    def test_joint_manifest_omission_cannot_remove_required_producers(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            keys = [row['key'] for row in specs()]
            design = dict(cases=keys, policy=POLICY, producers={}, base=str(directory/'base'))
            atomic_json(directory/'suite-design.json', design)
            marker = dict(cases={key: {} for key in keys}, policy=POLICY, producers={}, status='complete',
                all_candidates_fixed_before_any_oracle_scoring=True,
                suite_design_sha256=sha(directory/'suite-design.json'))
            atomic_json(directory/'all-fits-frozen.json', marker)
            with patch('probes.audit_bucket_regression._frozen_suite',
                    return_value=(dict(producers={'old.py': '0'*64}), {}, {})), \
                    self.assertRaisesRegex(ValueError, 'required original and bucket producers'):
                verify_suite(directory)

    def test_base_input_subset_cannot_replace_verified_original_closure(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            keys = [row['key'] for row in specs()]
            producers = {name: '0'*64 for name in NEW_PRODUCERS}
            design = dict(cases=keys, policy=POLICY, producers=producers, base=str(directory/'base'),
                base_files={}, corpus_sha256='corpus', reference=str(directory/'base/review'))
            atomic_json(directory/'suite-design.json', design)
            marker = dict(cases={key: {} for key in keys}, policy=POLICY, producers=producers,
                status='complete', all_candidates_fixed_before_any_oracle_scoring=True,
                suite_design_sha256=sha(directory/'suite-design.json'))
            atomic_json(directory/'all-fits-frozen.json', marker)
            with patch('probes.audit_bucket_regression._frozen_suite',
                    return_value=(dict(producers={}, corpus_sha256='corpus'), {}, {'required-original': 'a'*64})), \
                    self.assertRaisesRegex(ValueError, 'accepted source archive'):
                verify_suite(directory)


if __name__ == '__main__':
    unittest.main()
