import copy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from probes import audit_v14_candidate as audit


def drawing():
    return dict(premultiplied=np.full((2, 3, 3), 50, np.float32),
        alpha=np.full((2, 3), .5, np.float32), supported=np.ones((2, 3), bool),
        observation_count=np.full((2, 3), 7, np.int32), information_ratio=np.ones((2, 3), np.float32))


class V14AuditTests(unittest.TestCase):
    def test_both_screenshot_schemas_remain_fixed_and_disjoint(self):
        older = dict(records=dict(tree=dict(output_index=71, screen_xy=[12, 23], screenshot_region_xywh=[10, 20, 8, 9])))
        recent = dict(records=dict(tree=dict(output_index=84, worst_screen_xy=[31, 42], crop_xywh=[30, 40, 5, 6])))
        before = copy.deepcopy((older, recent))
        merged = audit.merged_regions(older, recent)
        self.assertEqual(set(merged['records']), {'old_tree', 'new_tree'})
        self.assertEqual(merged['records']['new_tree']['screenshot_region_xywh'], [30, 40, 5, 6])
        self.assertEqual((older, recent), before)
        recent['records']['tree']['worst_screen_xy'] = [35, 42]
        with self.assertRaises(ValueError):
            audit.merged_regions(older, recent)

    def test_all_five_arrays_reported_and_metadata_cannot_change(self):
        old = drawing()
        state = np.zeros((2, 3), np.int8)
        result = audit.array_summary(copy.deepcopy(old), old, state, state, clean=False)
        self.assertEqual(set(result['fields']), set(audit.FIELDS))
        for key in ('supported', 'observation_count', 'information_ratio'):
            changed = copy.deepcopy(old)
            changed[key][0, 0] = 0
            with self.subTest(field=key), self.assertRaises(ValueError):
                audit.array_summary(changed, old, state, state, clean=False)

    def test_clean_bypass_and_state3_color_alpha_state_are_protected(self):
        old = drawing()
        state = np.zeros((2, 3), np.int8)
        state[0, 0] = 3
        for key in ('alpha', 'premultiplied'):
            changed = copy.deepcopy(old)
            changed[key][0, 0] = 0
            with self.subTest(field=key), self.assertRaises(ValueError):
                audit.array_summary(changed, old, state, state, clean=False)
        modified_state = state.copy()
        modified_state[0, 0] = 0
        with self.assertRaises(ValueError):
            audit.array_summary(old, old, modified_state, state, clean=False)
        changed = copy.deepcopy(old)
        changed['alpha'][1, 2] = .25
        with self.assertRaises(ValueError):
            audit.array_summary(changed, old, state, state, clean=True)
        accepted = audit.array_summary(changed, old, state, state, clean=False)
        self.assertEqual(accepted['fields']['alpha']['changed_pixels'], 1)

    def test_missing_case_freeze_stops_before_array_or_oracle_access(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            args = SimpleNamespace(out=root/'audit', run=root/'candidate', baseline=root/'baseline')
            with patch.object(audit.original, 'verify_pair', side_effect=ValueError('unfrozen')), \
                 patch.object(audit, 'arrays') as arrays, patch.object(audit, 'fixture') as oracle:
                with self.assertRaisesRegex(ValueError, 'unfrozen'):
                    audit.prepare(args)
                arrays.assert_not_called()
                oracle.assert_not_called()
                self.assertFalse(args.out.exists())
                self.assertFalse(audit.inputs_path(args.out).exists())

    def test_existing_audit_is_never_overwritten(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            args = SimpleNamespace(out=root/'audit', run=root/'candidate', baseline=root/'baseline')
            audit.inputs_path(args.out).mkdir()
            with patch.object(audit.original, 'verify_pair') as verifier:
                with self.assertRaises(ValueError):
                    audit.prepare(args)
                verifier.assert_not_called()


if __name__ == '__main__':
    unittest.main()
