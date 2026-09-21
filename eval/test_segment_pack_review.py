"""Independent map gates, inherited clean support and native crop controls."""
from collections import Counter
from fractions import Fraction
import json
from pathlib import Path
import shutil
import tempfile
import unittest

import av
import numpy as np

from eval import test_bucket_pack_review as bucket_controls
from probes.hd_video import CheckedVideo
from probes.review_bucket_pack import Bindings, array_digest, digest, recount
from probes.review_segment_pack import change_location, crop_panel, export_crop, inspect_case


class SegmentPackReviewTests(unittest.TestCase):
    def _fixture(self, root):
        reference, v16 = bucket_controls.BucketPackReviewTests()._fixture(root)
        target = root/'segment'
        shutil.copytree(reference.parent, target)
        path = target/'report.json'
        report = json.loads(path.read_text())
        previous = json.loads(v16.read_text())
        total = Counter()
        for index, row in enumerate(report['frames']):
            with np.load(target/row['error_map']['path'], allow_pickle=False) as source:
                counts, _ = recount(source['error'], source['known'], source['error'], source['known'])
            row['v16_comparison'] = row['reference_comparison']
            row['inherited_clean_support_pixels'] = row['v16_comparison']['support_gained']
            row['reference_comparison'] = counts
            row['v16_sha256'] = previous['frames'][index]['current_sha256']
            row['v16_support_sha256'] = previous['frames'][index]['support_sha256']
            total.update(counts)
        report['v16_comparison'] = report['reference_comparison']
        report['accepted_clean_added_pixel_occurrences'] = report['v16_comparison']['support_gained']
        report['reference_comparison'] = dict(total)
        report['worst'] = dict(maximum=0., output_index=0, screen_xy=[0, 0])
        report['regression_detected'] = False
        report['regression_reasons'] = []
        path.write_text(json.dumps(report))
        return path, reference, v16

    def test_clean_support_gain_is_inherited_from_reference_not_misclassified(self):
        with tempfile.TemporaryDirectory() as temporary:
            path, reference, v16 = self._fixture(Path(temporary))
            result = inspect_case(path, reference, v16, Bindings())
            self.assertEqual(result['reference_counts']['support_gained'], 0)
            self.assertEqual(result['v16_counts']['support_gained'], 96)
            self.assertEqual(result['inherited_clean_support_occurrences'], 96)
            self.assertTrue(result['clean_errors_and_recorded_rgb_hashes_unchanged'])
            self.assertFalse(result['regression_detected'])

    def test_losing_inherited_support_rejects_even_with_refreshed_local_hash(self):
        with tempfile.TemporaryDirectory() as temporary:
            path, reference, v16 = self._fixture(Path(temporary))
            report = json.loads(path.read_text()); row = report['frames'][1]
            target = path.parent/row['error_map']['path']
            with np.load(target, allow_pickle=False) as source:
                error, known = source['error'], source['known']
            known[0, 1] = False
            np.savez_compressed(target, error=error, known=known)
            row['error_map']['sha256'] = digest(target)
            row['support_sha256'] = array_digest(known)
            path.write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError, 'accepted V21 support'):
                inspect_case(path, reference, v16, Bindings())

    def test_clean_rgb_hash_change_rejects_even_with_identical_error_maps(self):
        with tempfile.TemporaryDirectory() as temporary:
            path, reference, v16 = self._fixture(Path(temporary))
            report = json.loads(path.read_text()); report['frames'][1]['current_sha256'] = 'different'
            path.write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError, 'clean errors or recorded full-RGB'):
                inspect_case(path, reference, v16, Bindings())

    def test_grain_full_case_recounts_new_amplified_resolved_and_unknown(self):
        with tempfile.TemporaryDirectory() as temporary:
            path, reference, v16 = self._fixture(Path(temporary))
            locations = (path, reference, v16)
            reports = [json.loads(location.read_text()) for location in locations]
            old_error = np.array([[0., 5., 7., 3.], [9., 0., 2., 4.]], np.float32)
            new_error = np.array([[5., 5.01, 1., 3.], [9., 9., 2., 4.]], np.float32)
            known = np.array([[True, True, True, False], [True, False, True, True]])
            totals = {name: Counter() for name in ('baseline', 'reference', 'v16')}
            for index in range(121):
                current = new_error if index == 1 else old_error
                for side, (location, report) in enumerate(zip(locations, reports)):
                    row = report['frames'][index]
                    target = location.parent/row['error_map']['path']
                    np.savez_compressed(target, error=current if side == 0 else old_error, known=known)
                    row['error_map']['sha256'] = digest(target)
                    row['support_sha256'] = array_digest(known)
                    if side == 0:
                        row['v16_support_sha256'] = array_digest(known)
                        row['inherited_clean_support_pixels'] = 0
                        row['current_max'] = 9.
                        counts, _ = recount(current, known, old_error, known)
                        for name in totals:
                            row[name+'_comparison'] = counts
                            totals[name].update(counts)
            result_report = reports[0]
            result_report['worst'] = dict(maximum=9., output_index=0, screen_xy=[0, 1])
            result_report['accepted_clean_added_pixel_occurrences'] = 0
            result_report['regression_detected'] = True
            result_report['regression_reasons'] = [name+':'+reason for name in totals
                for reason in ('common_newly_bad', 'common_already_bad_amplified')]
            for name, values in totals.items():
                result_report[name+'_comparison'] = dict(values)
            for location, report in zip(locations, reports):
                report['condition'] = 'grain'
                location.write_text(json.dumps(report))
            result = inspect_case(path, reference, v16, Bindings())
            counts = result['reference_counts']
            self.assertEqual(counts['common_newly_bad'], 1)
            self.assertEqual(counts['common_already_bad_amplified'], 1)
            self.assertEqual(counts['common_resolved'], 1)
            self.assertEqual(counts['current_bad'], 363)
            self.assertEqual(counts['current_unknown'], 242)
            self.assertEqual(counts['unknown_current_over4'], 1)
            self.assertEqual(result['largest_supported_changes']['better']['screen_xy'], [2, 0])
            self.assertEqual(result['largest_supported_changes']['worse']['screen_xy'], [0, 0])
            self.assertTrue(result['regression_detected'])
            reports[1]['frames'][1]['current_sha256'] = 'not-v16'
            reference.write_text(json.dumps(reports[1]))
            with self.assertRaisesRegex(ValueError, 'grain accepted reference differs'):
                inspect_case(path, reference, v16, Bindings())

    def test_change_selection_ignores_unknown_pixels_and_uses_stable_ties(self):
        old = np.array([[4., 4., 0.], [10., 1., 2.]], np.float32)
        new = np.array([[8., 8., 200.], [1., 1., 2.]], np.float32)
        known = np.array([[True, True, False], [True, True, True]])
        worse = change_location(new, known, old, 'worse', 12)
        better = change_location(new, known, old, 'better', 12)
        self.assertEqual(worse['screen_xy'], [0, 0])
        self.assertEqual(worse['magnitude'], 4.)
        self.assertEqual(better['screen_xy'], [0, 1])
        self.assertEqual(better['magnitude'], 9.)
        self.assertIsNone(change_location(old, known, old, 'worse', 0))
        with self.assertRaises(ValueError):
            change_location(old, known, old, 'arbitrary', 0)

    def test_crop_copies_matching_source_current_regions_without_resampling(self):
        rng = np.random.default_rng(144)
        frame = rng.integers(0, 256, (60, 32, 3), dtype=np.uint8)
        panel, rectangle = crop_panel(frame, [15, 11], side=8)
        self.assertEqual(rectangle, [8, 4, 8, 8])
        self.assertEqual(panel[48:, :8].tobytes(), frame[52:60, 8:16].tobytes())
        self.assertEqual(panel[48:, 8:].tobytes(), frame[52:60, 24:32].tobytes())
        self.assertFalse(panel[:48].any())
        with self.assertRaises(ValueError):
            crop_panel(frame, [16, 0], side=8)

    def test_fresh_crop_video_preserves_all_native_body_pixels_and_timestamps(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); case = root/'review'/'tiny-grain'; case.mkdir(parents=True)
            master = case/'comparison-rgb8.mp4'
            with CheckedVideo(master, (56, 20), rate=60, expected_frames=121) as writer:
                for index in range(121):
                    frame = np.full((56, 20, 3), index, np.uint8)
                    frame[48:, 10:, 2] = 255-index
                    writer.write(frame)
            (case/'report.json').write_text(json.dumps(dict(exports={'comparison': writer.report})))
            event = dict(direction='worse', screen_xy=[9, 7], output_index=50, magnitude=8.)
            result = export_crop(root/'review', root/'crop', 'tiny-grain', event, Bindings())
            self.assertTrue(result['master']['decoded_pixels_exact'])
            self.assertEqual(result['screen_rectangle'], [2, 0, 8, 8])
            with av.open(result['master']['path']) as source:
                count = 0
                for index, frame in enumerate(source.decode(video=0)):
                    pixels = frame.to_ndarray(format='bgr24')
                    self.assertEqual(frame.pts*frame.time_base, Fraction(index, 60))
                    self.assertTrue((pixels[48:, :8] == index).all())
                    self.assertTrue((pixels[48:, 8:, :2] == index).all())
                    self.assertTrue((pixels[48:, 8:, 2] == 255-index).all())
                    count += 1
            self.assertEqual(count, 121)


if __name__ == '__main__':
    unittest.main()
