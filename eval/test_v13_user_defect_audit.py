import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from probes import audit_v13_user_defects as audit
from probes.select_v13_screenshot_points import brightest, coordinates


class SourcePointTests(unittest.TestCase):
    def test_query_rounds_after_interpolation_and_held_art_stays_original(self):
        matrices = [np.array([[1., 0., -520+22*i], [0., 1., 200.], [0., 0., 1.]]) for i in range(49)]
        identities = ['a' if (i//6) % 2 == 0 else 'b' for i in range(49)]
        row = coordinates(84, [249, 242], matrices, identities)
        self.assertEqual(row['source_id'], 33)
        self.assertEqual(row['drawing_id'], 'b')
        self.assertEqual(row['query_translation'], [219, 200])
        self.assertEqual(row['query_local_xy'], [30, 42])
        self.assertEqual(row['held_local_xy'], [43, 42])

    def test_source_anchor_has_identical_query_and_held_coordinates(self):
        matrices = [np.array([[1., 0., -520+22*i], [0., 1., 200.], [0., 0., 1.]]) for i in range(49)]
        row = coordinates(60, [120, 680], matrices, ['a']*49)
        self.assertEqual(row['query_local_xy'], row['held_local_xy'])

    def test_rgb_selection_preserves_screen_origin_and_first_tie(self):
        crop = np.zeros((5, 5, 3), np.uint8)
        crop[2, 2] = 200
        crop[2, 3] = 200
        xy, color = brightest(crop, (100, 200, 5, 5), (101, 201, 3, 3))
        self.assertEqual(xy, [102, 202])
        self.assertEqual(color, [200, 200, 200])
        with self.assertRaises(ValueError):
            brightest(crop, (100, 200, 5, 5), (99, 201, 3, 3))


class AuditBindingTests(unittest.TestCase):
    def test_mutated_matching_inputs_fail_before_fixture_or_oracle(self):
        base = dict(status='complete', producer_sha256='producer', video='video', video_sha256='video-hash',
                    matches={'sample': dict(screenshot='screenshot', screenshot_sha256='photo-hash')})
        for changed in ('producer', 'video', 'screenshot'):
            with self.subTest(changed=changed):
                def digest(path):
                    key = 'producer' if str(path) == audit.__file__ else str(path)
                    return 'mutated' if key == changed else {'producer': 'producer', 'video': 'video-hash', 'screenshot': 'photo-hash'}[key]
                with patch.object(audit, 'read', return_value=base), patch.object(audit, 'sha', side_effect=digest), \
                     patch('probes.audit_v11_complexity.fixture') as oracle, \
                     patch('probes.audit_v11_complexity.verify_run') as verify:
                    with self.assertRaises(AssertionError):
                        audit.measure(SimpleNamespace(out=Path('/unused'), run=Path('/unused')))
                    oracle.assert_not_called()
                    verify.assert_not_called()


if __name__ == '__main__':
    unittest.main()
