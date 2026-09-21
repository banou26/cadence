"""Controls for the independent post-render bucket pack recount."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from probes.review_bucket_pack import (Bindings, array_digest, digest, inside,
    inspect_case, recount, same_bytes)


class BucketPackReviewTests(unittest.TestCase):
    def test_scalar_reference_counts_include_new_bad_amplification_and_unknowns(self):
        old_error = np.array([[0., 5., 7., 3.], [9., 0., 2., 4.]], np.float32)
        error = np.array([[5., 5.01, 1., 6.], [1., 9., 2., 4.]], np.float32)
        old_known = np.array([[1, 1, 1, 0], [1, 0, 0, 1]], bool)
        known = np.array([[1, 1, 1, 1], [0, 0, 1, 1]], bool)
        counts, details = recount(error, known, old_error, old_known)
        self.assertEqual(counts, dict(current_bad=3, previous_bad=3, common_newly_bad=1,
            common_resolved=1, common_already_bad_amplified=1, common_supported=4,
            support_gained=2, support_lost=1, newly_supported_bad=1,
            lost_supported_previously_bad=1, current_supported=6, previous_supported=5,
            current_unknown=2, previous_unknown=3, unknown_current_over4=1, total_screen_pixels=8))
        self.assertEqual(details['added_max_error'], 6.)
        self.assertEqual(details['added_nonzero_error'], 2)
        self.assertFalse(details['errors_outside_added_support_byte_equal'])

    def test_only_added_pixels_may_change_and_exact_four_is_not_bad(self):
        old = np.array([[11., 0., 4.]], np.float32)
        old_known = np.array([[False, True, True]])
        error = np.array([[4., 0., 4.]], np.float32)
        counts, details = recount(error, np.ones_like(old_known), old, old_known)
        self.assertEqual(counts['newly_supported_bad'], 0)
        self.assertTrue(details['errors_outside_added_support_byte_equal'])
        changed = error.copy(); changed[0, 1] = -0.
        self.assertFalse(recount(changed, np.ones_like(old_known), old, old_known)[1]
            ['errors_outside_added_support_byte_equal'])
        self.assertFalse(same_bytes(changed, error))

    def test_invalid_maps_and_escaping_paths_fail_closed(self):
        error = np.zeros((2, 3), np.float32)
        known = np.ones((2, 3), bool)
        for value in (error.astype(float), np.full_like(error, np.nan), np.full_like(error, -1)):
            with self.assertRaises(ValueError):
                recount(value, known, error, known)
        with self.assertRaises(ValueError):
            recount(error, known.astype(np.uint8), error, known)
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaises(ValueError):
                inside(Path(temporary), '../escape')

    def test_file_bindings_detect_late_change_and_conflicting_hash(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)/'source'
            path.write_bytes(b'original')
            binding = Bindings()
            value = binding.bind(path)
            binding.verify()
            with self.assertRaises(ValueError):
                binding.bind(path, '0'*64)
            path.write_bytes(b'changed')
            self.assertNotEqual(digest(path), value)
            with self.assertRaises(ValueError):
                binding.verify()

    def _fixture(self, root):
        roots = [root/'current', root/'accepted']
        reports = []
        for directory in roots:
            directory.mkdir(); (directory/'maps').mkdir()
            fields = dict(premultiplied=np.ones((2, 2, 3), np.float32),
                alpha=np.ones((2, 2), np.float32), supported=np.ones((2, 2), bool),
                observation_count=np.ones((2, 2), np.int64), information_ratio=np.ones((2, 2), np.float32),
                state=np.ones((2, 2), np.uint8))
            files = {}
            for identity in ('a', 'b'):
                path = directory/(identity+'.npz'); np.savez_compressed(path, **fields)
                files[identity] = dict(path=path.name, sha256=digest(path))
            reports.append(dict(status='complete', scene_id='example', condition='clean',
                fixture_kwargs={}, fixture_spec={}, source_hashes={},
                clock=dict(source_fps=24, source_frames=49, output_fps=60, output_frames=121),
                regression_policy=dict(error_threshold=4, common_already_bad_amplification_allowance=1e-4),
                canonical_files=files, frames=[], source_anchors=[dict(source_id=i, original_exact=True)
                    for i in range(49)], bucket_added_pixel_occurrences=0))
        aggregate = None
        for index in range(121):
            known = np.array([[True, False], [True, True]])
            error = np.zeros((2, 2), np.float32)
            current_known = known.copy()
            if index % 5:
                current_known[0, 1] = True
            counts, _ = recount(error, current_known, error, known)
            if aggregate is None:
                aggregate = {key: 0 for key in counts}
            for key, value in counts.items():
                aggregate[key] += value
            for side, directory in enumerate(roots):
                mask = current_known if side == 0 else known
                path = directory/'maps'/f'{index:05d}.npz'
                np.savez_compressed(path, error=error, known=mask)
                reports[side]['frames'].append(dict(output_index=index, source_id=index*2//5,
                    drawing_id='a', query_translation=[0, 0], baseline_sha256='same',
                    baseline_support_sha256='same', current_sha256='same', support_sha256=array_digest(mask),
                    current_max=0., error_map=dict(path='maps/'+path.name, sha256=digest(path)),
                    reference_comparison=counts, baseline_comparison=counts,
                    bucket_added_pixels=counts['support_gained'], bucket_added_bad=0))
        for report, directory in zip(reports, roots):
            report.update(reference_comparison=aggregate, baseline_comparison=aggregate,
                bucket_added_pixel_occurrences=aggregate['support_gained'])
            (directory/'report.json').write_text(json.dumps(report))
        return [directory/'report.json' for directory in roots]

    def test_full_case_recount_and_refreshed_metadata_tamper(self):
        with tempfile.TemporaryDirectory() as temporary:
            path, old_path = self._fixture(Path(temporary))
            result = inspect_case(path, old_path, Bindings())
            self.assertEqual(result['reference_counts']['support_gained'], 96)
            self.assertEqual(result['added_max_error'], 0.)
            self.assertEqual(result['coincident_source_rgb_hashes_matched'], 25)
            report = json.loads(path.read_text())
            report['frames'][1]['bucket_added_pixels'] = 2
            path.write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError, 'bucket-added'):
                inspect_case(path, old_path, Bindings())

    def test_canonical_tamper_is_rejected_even_with_refreshed_npz_hash(self):
        with tempfile.TemporaryDirectory() as temporary:
            path, old_path = self._fixture(Path(temporary))
            report = json.loads(path.read_text())
            target = path.parent/report['canonical_files']['a']['path']
            with np.load(target, allow_pickle=False) as archive:
                arrays = {name: archive[name] for name in archive.files}
            arrays['premultiplied'][0, 0, 0] += 1
            np.savez_compressed(target, **arrays)
            report['canonical_files']['a']['sha256'] = digest(target)
            path.write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError, 'canonical field changed'):
                inspect_case(path, old_path, Bindings())


if __name__ == '__main__':
    unittest.main()
