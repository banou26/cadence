"""Native camera-cache geometry validation without loading model weights."""
from pathlib import Path
import tempfile
import unittest

import numpy as np

from probes.probe_semantic import load_camera_cache


class CameraCacheTests(unittest.TestCase):
    def test_matching_native_geometry_preserves_camera_values(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'analysis.npz'
            matrices=np.repeat(np.eye(3)[None],3,axis=0)
            matrices[:,0,2]=[0,-11.5,-23]
            np.savez(path,camera=matrices,shape=[3,1080,1920])
            result=load_camera_cache(path,3,(1080,1920))
            np.testing.assert_array_equal(result,matrices)

    def test_same_count_lower_resolution_cache_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'analysis.npz'
            matrices=np.repeat(np.eye(3)[None],3,axis=0)
            matrices[:,0,2]=[0,-11.5/3,-23/3]
            np.savez(path,camera=matrices,shape=[3,360,640])
            with self.assertRaisesRegex(ValueError,'geometry'):
                load_camera_cache(path,3,(1080,1920))

    def test_missing_geometry_and_count_mismatch_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'analysis.npz'
            matrices=np.repeat(np.eye(3)[None],3,axis=0)
            np.savez(path,camera=matrices)
            with self.assertRaisesRegex(ValueError,'no source geometry'):
                load_camera_cache(path,3,(1080,1920))
            np.savez(path,camera=matrices[:2],shape=[3,1080,1920])
            with self.assertRaisesRegex(ValueError,'source count'):
                load_camera_cache(path,3,(1080,1920))


if __name__=='__main__':
    unittest.main()
