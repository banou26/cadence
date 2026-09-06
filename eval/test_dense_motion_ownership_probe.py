from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from probes.probe_v10_dense_motion_ownership import file_hash, overlay_video, pixel_hash


class OwnershipOverlayTests(unittest.TestCase):
    def test_overlay_annotation_uses_uint8_and_keeps_original_source(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            source = np.full((96, 160, 3), 120, np.float32)
            np.save(out/'source.npy', source)
            rows = [dict(path=str(out/'source.npy'), file_sha256=file_hash(out/'source.npy'), pixel_sha256=pixel_hash(source))]
            labels = np.full((96, 160), -1, np.int16)
            labels[30:60, 40:80] = 0
            np.savez_compressed(out/'pair.npz', labels=labels, measured_seed_labels=labels,
                                prior_filled=np.zeros_like(labels, bool))
            pair = dict(source=0, target=1, status='measured', arrays='pair.npz',
                        families=[dict(matrix=np.eye(3).tolist())])
            frames = []
            class Writer:
                report = {}
                def __init__(self, *args, **kwargs): pass
                def __enter__(self): return self
                def __exit__(self, *args): pass
                def write(self, frame): frames.append(frame)
            with patch('probes.probe_v10_dense_motion_ownership.CheckedVideo', Writer), \
                    patch('probes.probe_v10_dense_motion_ownership.compatible_preview', return_value={}):
                overlay_video(out, [pair], rows)
            self.assertEqual(frames[0].dtype, np.uint8)
            np.testing.assert_array_equal(np.load(out/'source.npy'), source)


if __name__ == '__main__':
    unittest.main()
