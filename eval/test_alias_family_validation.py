"""Independent training/holdout, close-motion and alias-chain controls."""
from copy import deepcopy
import json
import unittest

import numpy as np

from cadence.alias_family_validation import (AliasFamilyConfig, form_training_families,
                                              validate_frozen_discovery)


SHAPE = (640, 960)


def points():
    yy, xx = np.mgrid[0:10, 0:12]
    return np.column_stack((80 + 24 * xx.ravel(), 80 + 24 * yy.ravel())).astype(float)


def matrix(dx=0., dy=0., scale=1.):
    result = np.eye(3)
    result[0, 0] = result[1, 1] = scale
    result[:2, 2] = dx, dy
    return result


def proposal(transform, rows, model='translation'):
    return dict(model=model, matrix=transform, training_rows=list(rows))


def frozen(source, target, transforms, *, pool=None):
    train = np.floor(source / 24).sum(axis=1).astype(int) % 2 == 0
    return dict(source_points=source.tolist(), target_points=target.tolist(),
        hypotheses=[dict(model='translation', matrix=m.tolist(), validated=False,
                         support_indices=[], training_indices=[], validation_indices=[],
                         validation={'reason': 'original_rejection'}) for m in transforms],
        diagnostics=dict(training_indices=np.flatnonzero(train).tolist(), test_indices=np.flatnonzero(~train).tolist(),
            minimum_training_inliers=8, minimum_validation_inliers=4, ransac_threshold=1.5,
            validation_block_size=24, model_comparison_margin=.25,
            minimum_holdout_to_training_density_ratio=.5, minimum_distinct_support_fraction=.5,
            candidate_pool_size=len(transforms) if pool is None else pool))


class AliasFamilyValidationTests(unittest.TestCase):
    def test_translation_and_weak_affine_alias_choose_training_parsimony(self):
        p = points()
        t = matrix(5.)
        weak = matrix(5., scale=1.0003)
        rows = range(len(p))
        plan = form_training_families(p, p + [5., 0.],
            [proposal(weak, rows, 'affine'), proposal(t, rows)], SHAPE)
        self.assertEqual(len(plan['families']), 1)
        self.assertEqual(plan['families'][0]['representative'], 1)
        self.assertTrue(plan['families'][0]['unresolved'])
        self.assertFalse(plan['unique_material_or_motion_inferred'])

    def test_equal_motion_disjoint_associations_are_not_merged(self):
        p = points()
        split = len(p) // 2
        plan = form_training_families(p, p + [5., 0.],
            [proposal(matrix(5.), range(split)), proposal(matrix(5.), range(split, len(p)))], SHAPE)
        self.assertEqual(len(plan['families']), 2)
        self.assertEqual(plan['relations'][0]['status'], 'no_shared_training_identity')

    def test_two_close_real_motions_with_overlapping_ransac_support_stay_separate(self):
        p = points()
        q = p.copy()
        q[len(p) // 2:, 0] += .6
        # Both hypotheses geometrically support every row under the1.5px gate.
        plan = form_training_families(p, q,
            [proposal(matrix(), range(len(p))), proposal(matrix(.6), range(len(p)))], SHAPE)
        self.assertEqual(len(plan['families']), 2)
        self.assertEqual(plan['relations'][0]['status'], 'two_distinct_training_branches')
        self.assertEqual(plan['relations'][0]['preferred_branch_supported'], [True, True])

    def test_unresolvable_close_real_motions_remain_explicitly_unresolved(self):
        p = points()
        q = p.copy()
        q[len(p) // 2:, 0] += .1
        result = validate_frozen_discovery(frozen(p, q, [matrix(), matrix(.1)]), SHAPE)
        self.assertEqual(len(result['families']), 1)
        family = result['families'][0]
        self.assertEqual(family['status'], 'heldout_supported_unresolved_parameter_family')
        self.assertFalse(family['unique_motion_certified'])

    def test_two_separated_real_motions_with_disjoint_support_stay_separate(self):
        p = points()
        q = p.copy()
        split = len(p) // 2
        q[split:, 0] += 4.
        plan = form_training_families(p, q,
            [proposal(matrix(), range(split)), proposal(matrix(4.), range(split, len(p)))], SHAPE)
        self.assertEqual(len(plan['families']), 2)
        self.assertEqual(plan['relations'][0]['status'], 'no_shared_training_identity')

    def test_complete_link_prevents_transitive_alias_chain(self):
        p = points()
        plan = form_training_families(p, p + [.6, 0.],
            [proposal(matrix(offset), range(len(p))) for offset in (0., .6, 1.2)], SHAPE)
        self.assertEqual(len(plan['families']), 2)
        self.assertTrue(all(not {0, 2} <= set(f['members']) for f in plan['families']))
        compatible = {(r['first'], r['second']) for r in plan['relations']
                      if r['status'] == 'compatible_unresolved_parameter_alias'}
        self.assertEqual(compatible, {(0, 1), (1, 2)})

    def test_holdout_targets_and_original_support_do_not_change_families(self):
        p = points()
        original = frozen(p, p + [5., 0.], [matrix(5.), matrix(5.5)])
        before = deepcopy(original)
        first = validate_frozen_discovery(original, SHAPE)
        changed = deepcopy(original)
        for row in changed['diagnostics']['test_indices']:
            changed['target_points'][row][0] += 8.
        for h in changed['hypotheses']:
            h.update(support_indices=['unused'], training_indices=['unused'],
                     validation_indices=['unused'], validated=True,
                     validation={'tested_count': -12345, 'reason': 'unused'})
        second = validate_frozen_discovery(changed, SHAPE)
        self.assertEqual(first['training_plan'], second['training_plan'])
        self.assertTrue(first['families'][0]['representative_geometry_supported'])
        self.assertFalse(second['families'][0]['representative_geometry_supported'])
        self.assertEqual(original, before)

    def test_heldout_source_positions_do_not_select_representative(self):
        p = points()
        original = frozen(p, p + [5., 0.], [matrix(5.), matrix(5.5)])
        first = validate_frozen_discovery(original, SHAPE)
        changed = deepcopy(original)
        for row in changed['diagnostics']['test_indices']:
            changed['source_points'][row][1] += 1.
        second = validate_frozen_discovery(changed, SHAPE)
        self.assertEqual(first['training_plan'], second['training_plan'])

    def test_missing_original_rivals_prevent_support_certification(self):
        p = points()
        result = validate_frozen_discovery(frozen(p, p + [5., 0.], [matrix(5.), matrix(5.5)], pool=3), SHAPE)
        family = result['families'][0]
        self.assertFalse(family['representative_geometry_supported'])
        self.assertEqual(family['status'], 'unavailable_original_rivals_not_serialized')

    def test_original_flags_and_matrices_are_preserved(self):
        p = points()
        d = frozen(p, p + [5., 0.], [matrix(5.), matrix(5.5)])
        result = validate_frozen_discovery(d, SHAPE)
        self.assertEqual(result['original_validated'], [False, False])
        self.assertEqual(result['original_matrices'], [h['matrix'] for h in d['hypotheses']])
        self.assertFalse(result['original_flags_overwritten'])

    def test_empty_input_and_invalid_associations(self):
        result = form_training_families(np.empty((0, 2)), np.empty((0, 2)), [], SHAPE)
        self.assertEqual(result['families'], [])
        p = points()
        for rows in ([0, 0], [len(p)], [-1], [1.5]):
            with self.assertRaises(ValueError):
                form_training_families(p, p, [proposal(matrix(), rows)], SHAPE)
        with self.assertRaises(ValueError):
            form_training_families(p, p, [proposal(matrix(8.), range(len(p)))], SHAPE)
        with self.assertRaises(ValueError):
            AliasFamilyConfig(prediction_maximum=.1)
        with self.assertRaises(ValueError):
            AliasFamilyConfig(minimum_shared=True)

    def test_shared_points_in_one_cell_do_not_form_a_family(self):
        p = np.column_stack((80 + np.arange(12) * .1, np.full(12, 80.)))
        plan = form_training_families(p, p, [proposal(matrix(), range(12)), proposal(matrix(.1), range(12))], SHAPE)
        self.assertEqual(len(plan['families']), 2)
        self.assertEqual(plan['relations'][0]['status'], 'insufficient_shared_training_support')

    def test_model_tags_cannot_claim_an_incorrect_parameter_penalty(self):
        p = points()
        shear = matrix()
        shear[0, 1] = .001
        for transform, model in ((matrix(.1), 'identity'), (matrix(scale=1.001), 'translation'),
                                 (shear, 'similarity'), (matrix(scale=0.), 'affine')):
            with self.assertRaises(ValueError):
                form_training_families(p, p, [proposal(transform, range(len(p)), model)], SHAPE)

    def test_frozen_adapter_rejects_nonempty_malformed_coordinate_shapes(self):
        p = points()
        for key in ('source_points', 'target_points'):
            for malformed in (p.reshape(-1).tolist(), p[:, None, :].tolist()):
                d = frozen(p, p, [matrix()])
                d[key] = malformed
                with self.assertRaises(ValueError):
                    validate_frozen_discovery(d, SHAPE)

    def test_accepted_numpy_float_configuration_remains_json_serializable(self):
        p = points()
        config = AliasFamilyConfig(prediction_p90=np.float32(.75), minimum_overlap=np.float32(.8))
        result = form_training_families(p, p, [proposal(matrix(), range(len(p)))], SHAPE, config=config)
        json.dumps(result, allow_nan=False)
        self.assertIsInstance(result['config']['prediction_p90'], float)


if __name__ == '__main__':
    unittest.main()
