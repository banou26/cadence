"""Independent partition, geometry and provenance controls for alias overlays."""
from copy import deepcopy
import json
import unittest

import numpy as np

from cadence.alias_family_validation import AliasFamilyConfig, form_training_families, validate_frozen_discovery


SHAPE=(768,1024)


def grid():
    x,y=np.meshgrid(np.linspace(80,640,12),np.linspace(80,480,10))
    return np.column_stack((x.ravel(),y.ravel()))


def translation(dx):
    result=np.eye(3)
    result[0,2]=dx
    return result


def proposal(matrix,rows,model='translation'):
    return dict(matrix=matrix.tolist(),training_rows=list(rows),model=model)


def discovery(source,target,matrices,models=None):
    heldout=np.arange(len(source))%3==1
    models=['translation']*len(matrices) if models is None else models
    return dict(source_points=source.tolist(),target_points=target.tolist(),hypotheses=[
        dict(matrix=matrix.tolist(),model=model,validated=(index%2==0),support_indices=['not consulted'])
        for index,(matrix,model) in enumerate(zip(matrices,models))],diagnostics=dict(
        training_indices=np.flatnonzero(~heldout).tolist(),test_indices=np.flatnonzero(heldout).tolist(),
        ransac_threshold=1.5,validation_block_size=24,model_comparison_margin=.25,
        minimum_training_inliers=8,minimum_validation_inliers=4,
        minimum_holdout_to_training_density_ratio=.5,minimum_distinct_support_fraction=.5,
        candidate_pool_size=len(matrices)))


class AliasFamilyOracleTests(unittest.TestCase):
    def test_arbitrary_heldout_targets_cannot_choose_family_or_representative(self):
        source=grid()
        weak=translation(5.)
        weak[0,0]=weak[1,1]=1.0002
        original=discovery(source,source+[5.,0.],[weak,translation(5.)],['affine','translation'])
        first=validate_frozen_discovery(original,SHAPE)
        changed=deepcopy(original)
        rng=np.random.default_rng(75012)
        for row in changed['diagnostics']['test_indices']:
            changed['target_points'][row]=rng.uniform([600,550],[900,700]).tolist()
        for hypothesis in changed['hypotheses']:
            hypothesis.update(validated=False,score=-1e9,support=100000,
                              validation={'heldout_error':-100},training_indices=['ignored'])
        second=validate_frozen_discovery(changed,SHAPE)
        self.assertEqual(first['training_plan'],second['training_plan'])
        self.assertEqual(first['training_plan']['families'][0]['representative'],1)
        self.assertTrue(first['families'][0]['representative_geometry_supported'])
        self.assertFalse(second['families'][0]['representative_geometry_supported'])

    def test_heldout_footprint_changes_validation_not_the_training_plan(self):
        source=grid()
        original=discovery(source,source+[5.,0.],[translation(5),translation(5.5)])
        before=validate_frozen_discovery(original,SHAPE)
        moved=deepcopy(original)
        for row in moved['diagnostics']['test_indices']:
            moved['source_points'][row]=[900.,650.]
            moved['target_points'][row]=[905.,650.]
        after=validate_frozen_discovery(moved,SHAPE)
        self.assertEqual(before['training_plan'],after['training_plan'])
        self.assertEqual(after['families'][0]['eligible_heldout_rows'],[])
        self.assertFalse(after['families'][0]['representative_geometry_supported'])

    def test_random_translation_families_are_complete_link_not_connected_components(self):
        source=grid()
        rng=np.random.default_rng(78041)
        for _ in range(30):
            offsets=rng.uniform(-.65,.65,7)
            proposals=[proposal(translation(value),range(len(source))) for value in offsets]
            plan=form_training_families(source,source+[.1,0.],proposals,SHAPE)
            members=[index for family in plan['families'] for index in family['members']]
            self.assertEqual(sorted(members),list(range(len(offsets))))
            for family in plan['families']:
                for first in family['members']:
                    for second in family['members']:
                        self.assertLessEqual(abs(offsets[first]-offsets[second]),.75)
                expected=min(family['members'],key=lambda index:(abs(offsets[index]-.1),index))
                self.assertEqual(family['representative'],expected)

    def test_resolvable_close_true_motions_are_two_supported_geometry_families(self):
        source=grid()
        target=source.copy()
        target[len(source)//2:,0]+=.6
        result=validate_frozen_discovery(discovery(source,target,[translation(0),translation(.6)]),SHAPE)
        self.assertEqual(len(result['families']),2)
        self.assertEqual(result['training_plan']['relations'][0]['status'],'two_distinct_training_branches')
        for family in result['families']:
            self.assertEqual(family['status'],'heldout_supported_singleton')
            self.assertFalse(family['unique_motion_certified'])

    def test_below_margin_true_motion_difference_is_not_certified_unique(self):
        source=grid()
        target=source.copy()
        target[len(source)//2:,0]+=.1
        result=validate_frozen_discovery(discovery(source,target,[translation(0),translation(.1)]),SHAPE)
        self.assertEqual(len(result['families']),1)
        family=result['families'][0]
        self.assertEqual(family['status'],'heldout_supported_unresolved_parameter_family')
        self.assertFalse(family['unique_motion_certified'])
        self.assertFalse(family['material_identity_claimed'])

    def test_same_matrix_disjoint_row_identity_is_not_material_alias_evidence(self):
        source=grid()
        split=len(source)//2
        plan=form_training_families(source,source,[proposal(np.eye(3),range(split),'identity'),
            proposal(np.eye(3),range(split,len(source)),'identity')],SHAPE)
        self.assertEqual(len(plan['families']),2)
        self.assertEqual(plan['relations'][0]['status'],'no_shared_training_identity')
        self.assertFalse(plan['unique_material_or_motion_inferred'])

    def test_identity_and_zero_translation_are_parameter_aliases_only(self):
        source=grid()
        result=validate_frozen_discovery(discovery(source,source,[np.eye(3),np.eye(3)],
                                                   ['translation','identity']),SHAPE)
        family=result['families'][0]
        self.assertEqual(family['representative'],1)
        self.assertTrue(family['unresolved'])
        self.assertFalse(family['material_identity_claimed'])
        self.assertFalse(family['unique_motion_certified'])

    def test_missing_competitor_count_blocks_certification_without_mutating_original(self):
        source=grid()
        original=discovery(source,source+[5.,0.],[translation(5),translation(5.5)])
        for pool in (None,3,1):
            candidate=deepcopy(original)
            if pool is None:
                del candidate['diagnostics']['candidate_pool_size']
            else:
                candidate['diagnostics']['candidate_pool_size']=pool
            before=deepcopy(candidate)
            result=validate_frozen_discovery(candidate,SHAPE)
            self.assertEqual(candidate,before)
            self.assertEqual(result['original_validated'],[True,False])
            self.assertFalse(result['complete_original_candidate_pool'])
            for family in result['families']:
                self.assertFalse(family['representative_geometry_supported'])
                self.assertEqual(family['status'],'unavailable_original_rivals_not_serialized')

    def test_malformed_nonempty_frozen_point_arrays_are_not_silently_reinterpreted(self):
        source=grid()
        original=discovery(source,source+[5.,0.],[translation(5)])
        for key in ('source_points','target_points'):
            for shape in ((-1,),(-1,1,2)):
                changed=deepcopy(original)
                changed[key]=np.asarray(changed[key]).reshape(shape).tolist()
                with self.subTest(key=key,shape=shape),self.assertRaises(ValueError):
                    validate_frozen_discovery(changed,SHAPE)

    def test_invalid_partitions_nonfinite_and_outside_points_are_rejected(self):
        source=grid()
        original=discovery(source,source+[5.,0.],[translation(5)])
        for bad in ('duplicate','overlap','missing','nonfinite','outside'):
            changed=deepcopy(original)
            train=changed['diagnostics']['training_indices']
            test=changed['diagnostics']['test_indices']
            if bad=='duplicate': train.append(train[0])
            elif bad=='overlap': test[0]=train[0]
            elif bad=='missing': train.pop()
            elif bad=='nonfinite': changed['source_points'][0][0]=float('nan')
            else: changed['target_points'][0][0]=SHAPE[1]
            with self.subTest(bad=bad),self.assertRaises(ValueError):
                validate_frozen_discovery(changed,SHAPE)

    def test_accepted_numpy_float_config_can_be_written_in_json_report(self):
        source=grid()
        config=AliasFamilyConfig(minimum_overlap=np.float32(.8),prediction_p90=np.float32(.75))
        result=form_training_families(source,source,[proposal(np.eye(3),range(len(source)),'identity')],
                                     SHAPE,config=config)
        json.dumps(result,allow_nan=False)


if __name__=='__main__':
    unittest.main()
