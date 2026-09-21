import json
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from repair_plate import repair, run, sha, unknown_mask


class RepairPlateTests(unittest.TestCase):
    def setUp(self):
        yy, xx = np.indices((12, 16))
        self.plate = np.dstack([1000 + 73*xx, 30000 + 53*yy, 65000 - 17*xx - 29*yy]).astype(np.uint16)
        self.mask = np.zeros(self.plate.shape[:2], bool)
        self.mask[4:8, 6:10] = True

    def test_known_pixels_exact_at_16bit(self):
        result = repair(self.plate, self.mask)
        np.testing.assert_array_equal(result[~self.mask], self.plate[~self.mask])
        self.assertEqual(result.dtype, np.uint16)

    def test_unknown_rgb_has_no_influence(self):
        first, second = self.plate.copy(), self.plate.copy()
        first[self.mask], second[self.mask] = 0, 65535
        np.testing.assert_array_equal(repair(first, self.mask), repair(second, self.mask))

    def test_empty_mask_noop(self):
        np.testing.assert_array_equal(repair(self.plate, np.zeros_like(self.mask)), self.plate)

    def test_all_masked_refused(self):
        with self.assertRaisesRegex(ValueError, 'no valid context'):
            repair(self.plate, np.ones_like(self.mask))

    def test_only_measured_zero_contested_pixels(self):
        contested = np.array([[True, True, True, False]], bool)
        counts = np.array([[-1, 0, 3, 0]], np.int32)
        np.testing.assert_array_equal(unknown_mask(contested, counts), [[False, True, False, False]])
        counts[0, 0] = -2
        with self.assertRaisesRegex(ValueError, 'counts'):
            unknown_mask(contested, counts)

    def extraction(self, root, empty=False):
        source = root/'input'
        (source/'layer-1').mkdir(parents=True)
        cv2.imwrite(str(source/'layer-0-plate.png'), self.plate)
        state = np.dstack([self.plate[:4, :3], np.full((4, 3), 42123, np.uint16)])
        cv2.imwrite(str(source/'layer-1/state-000.png'), state)
        manifest = dict(shot='unit', frames=2, size=[16, 12],
            plate=dict(file='layer-0-plate.png', at=[[0., 0.], [.12, -.45]]),
            layers=[dict(layer=1, states=1, placements=[dict(frame=0, state=0, at=[1.2, 2.3])])])
        (source/'layers.json').write_text(json.dumps(manifest))
        counts = np.ones(self.mask.shape, np.int32)
        if not empty:
            counts[self.mask] = 0
        counts[0, 0] = -1
        np.savez_compressed(source/'plate-evidence.npz', contested=np.ones_like(self.mask),
            clear_seen=counts, recovered=np.zeros_like(self.mask),
            spots=np.array([[0., 0.], [.123, -.453]], np.float64))
        return source

    def test_copy_preserves_states_placements_and_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = self.extraction(root)
            before = {str(p.relative_to(source)): sha(p) for p in source.rglob('*') if p.is_file()}
            output = root/'repair'
            report = run(source, output)
            for name, digest in before.items():
                self.assertEqual(sha(source/name), digest)
                if name != 'layer-0-plate.png':
                    self.assertEqual(sha(output/name), digest)
            self.assertEqual(report['masked_pixels'], int(self.mask.sum()))
            repaired = cv2.imread(str(output/'layer-0-plate.png'), cv2.IMREAD_UNCHANGED)
            np.testing.assert_array_equal(repaired[~self.mask], self.plate[~self.mask])
            mask = cv2.imread(str(output/'plate-unknown-mask.png'), cv2.IMREAD_UNCHANGED)
            np.testing.assert_array_equal(mask > 0, self.mask)
            self.assertFalse(report['segmentation_feedback'])
            with self.assertRaisesRegex(ValueError, 'fresh'):
                run(source, output)
            with self.assertRaisesRegex(ValueError, 'outside'):
                run(source, source/'inside')

    def test_empty_mask_preserves_plate_file_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = self.extraction(root, empty=True)
            report = run(source, root/'repair')
            self.assertEqual(report['masked_pixels'], 0)
            self.assertEqual(sha(source/'layer-0-plate.png'), sha(root/'repair/layer-0-plate.png'))


if __name__ == '__main__':
    unittest.main()
