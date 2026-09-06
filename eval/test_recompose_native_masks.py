"""Mask interventions, source provenance, and a real native video round trip."""
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import av
import cv2
import numpy as np

from cadence.camera import CameraPath
from probes.recompose_native_masks import (apply_masks, candidate_context, sample_kind, validate_artifact,
                                          validate_candidate_manifest)
from tools.layered import load_frames

ROOT=Path(__file__).resolve().parents[1]


class MaskApplicationTests(unittest.TestCase):
    def test_artifact_hash_rejects_a_same_source_substitution(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'masks.npz'
            np.savez(path, masks=np.zeros((1, 8, 8), bool))
            declared = {'artifact_sha256': {path.name: hashlib.sha256(path.read_bytes()).hexdigest()}}
            self.assertTrue(validate_artifact(declared, path))
            self.assertFalse(validate_artifact({}, path))
            np.savez(path, masks=np.ones((1, 8, 8), bool))
            with self.assertRaisesRegex(ValueError, 'differs from its provenance'):
                validate_artifact(declared, path)

    def test_context_requires_all_donor_masks_only_when_requested(self):
        self.assertEqual(candidate_context(10, 1, 4, [1, 2, 3], complete=True), slice(1, 4))
        self.assertEqual(candidate_context(10, 0, None, [1]), slice(0, 10))
        with self.assertRaisesRegex(ValueError, 'every candidate context frame'):
            candidate_context(10, 1, 5, [1, 2, 3], complete=True)
        for start, stop in ((-1, 3), (3, 3), (2, 11), (0, 0)):
            with self.assertRaisesRegex(ValueError, 'invalid candidate context'):
                candidate_context(10, start, stop, [1])

    def test_endpoint_holds_are_not_reported_as_interpolation(self):
        self.assertEqual(sample_kind(.4, .4), 'interpolated')
        self.assertEqual(sample_kind(3, 3), 'source-anchor')
        self.assertEqual(sample_kind(3.2, 3), 'clamped-endpoint')

    def test_union_and_replace_preserve_unselected_frames_and_input_arrays(self):
        base=np.zeros((3,12,16),bool)
        base[:,2:5,3:7]=True
        masks=np.zeros((2,12,16),bool)
        masks[0,7:9,8:11]=True
        masks[1,1:3,9:12]=True
        original_base,original_masks=base.copy(),masks.copy()
        indices=np.array([2,0])
        union=apply_masks(base,masks,indices,'union-screen')
        replaced=apply_masks(base,masks,indices,'replace-screen')
        np.testing.assert_array_equal(union[2],base[2]|masks[0])
        np.testing.assert_array_equal(union[0],base[0]|masks[1])
        np.testing.assert_array_equal(replaced[2],masks[0])
        np.testing.assert_array_equal(replaced[0],masks[1])
        np.testing.assert_array_equal(union[1],base[1])
        np.testing.assert_array_equal(replaced[1],base[1])
        np.testing.assert_array_equal(base,original_base)
        np.testing.assert_array_equal(masks,original_masks)

    def test_scalar_empty_duplicate_and_invalid_indices_are_rejected(self):
        base=np.zeros((3,12,16),bool)
        for indices in (np.array(0),np.array([],int),np.array([1,1]),np.array([-1]),
                        np.array([3]),np.array([1.0]),np.array([[1]])):
            count=indices.size
            with self.subTest(indices=indices):
                with self.assertRaises(ValueError):
                    apply_masks(base,np.zeros((count,12,16),bool),indices,'union-screen')
        for masks in (np.zeros((1,6,8),bool),np.zeros((1,12,16),np.uint8)):
            with self.assertRaises(ValueError):
                apply_masks(base,masks,np.array([0]),'union-screen')
        with self.assertRaises(ValueError):
            apply_masks(base,np.zeros((1,12,16),bool),np.array([0]),'unknown')

    def test_candidate_manifest_covers_masks_and_matches_original_pixels(self):
        source=[dict(name=f'f{i:05d}.png',shape=[12,16,3],dtype='uint16',
                     pixel_sha256=str(i)*64) for i in range(3)]
        validate_candidate_manifest(source,source,[0,2])
        validate_candidate_manifest([source[2],source[0]],source,[0,2])
        changed=[dict(source[0],pixel_sha256='a'*64),source[2]]
        for candidate in (changed,[source[0]],[source[0],source[0],source[2]]):
            with self.subTest(candidate=candidate):
                with self.assertRaises(ValueError):
                    validate_candidate_manifest(candidate,source,[0,2])


class NativePreviewTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which('ffmpeg'),'ffmpeg is required for native video verification')
    def test_native_preview_outside_repository_preserves_pixels_and_timestamps(self):
        with tempfile.TemporaryDirectory() as directory:
            temporary=Path(directory)
            source,baseline=temporary/'source',temporary/'baseline'
            source.mkdir(); baseline.mkdir()
            rng=np.random.default_rng(42)
            texture=rng.integers(10000,40000,(24,32,3),dtype=np.uint16)
            for index in range(3):
                transform=np.array([[1,0,-2*index],[0,1,0]],np.float32)
                image=cv2.warpAffine(texture,transform,(32,24),borderMode=cv2.BORDER_REFLECT)
                image[7:17,10:21]=[50001,15003,35007]
                self.assertTrue(cv2.imwrite(str(source/f'f{index:05d}.png'),image))
            manifest=[]
            frames,_=load_frames(source,manifest=manifest)
            base=np.zeros(frames.shape[:3],bool)
            matrices=CameraPath.from_positions([[0,0],[-2,0],[-4,0]]).matrices
            np.savez(baseline/'analysis.npz',camera=matrices,screen=np.packbits(base,axis=-1),
                     shape=base.shape)
            (baseline/'report.json').write_text(json.dumps(dict(source_manifest=manifest,
                input_fps='24',output_fps='60')))
            masks=base.copy(); masks[:,7:17,10:21]=True
            mask_path=temporary/'masks.npz'
            np.savez(mask_path,masks=masks,source_indices=np.arange(3))
            provenance=temporary/'provenance.json'
            provenance.write_text(json.dumps(dict(source_manifest=manifest,
                artifact_sha256={'masks.npz': hashlib.sha256(mask_path.read_bytes()).hexdigest()},
                scope='synthetic screen mask control')))
            out=temporary/'out'
            command=[sys.executable,str(ROOT/'probes/recompose_native_masks.py'),str(source),
                     str(baseline),str(mask_path),'--provenance',str(provenance),
                     '--operation','union-screen','--stop','3','--crop','4','3','28','22',
                     '--out',str(out)]
            result=subprocess.run(command,cwd=temporary,capture_output=True,text=True,timeout=60)
            self.assertEqual(result.returncode,0,result.stdout+result.stderr)
            report=json.loads((out/'report.json').read_text())
            self.assertEqual(report['status'],'complete')
            self.assertTrue(report['decoded_video_bit_exact'])
            self.assertTrue(report['baseline_source_manifest_verified'])
            self.assertTrue(report['candidate_source_manifest_verified'])
            self.assertEqual(len(report['frame_reports']),8)
            self.assertEqual(report['candidate_context'],[0,3])
            self.assertEqual(report['frame_reports'][1]['sample_kind'],'interpolated')
            self.assertEqual(report['frame_reports'][-1]['sample_kind'],'clamped-endpoint')
            self.assertEqual(report['changed_mask_pixels'],[110,110,110])
            original=cv2.imread(str(source/'f00000.png'),cv2.IMREAD_UNCHANGED)
            exported=cv2.imread(str(out/'candidate-00000.png'),cv2.IMREAD_UNCHANGED)
            self.assertEqual(exported.dtype,np.uint16)
            np.testing.assert_array_equal(exported,original)
            before=cv2.imread(str(out/'classical-00001.png'),cv2.IMREAD_UNCHANGED)
            after=cv2.imread(str(out/'candidate-00001.png'),cv2.IMREAD_UNCHANGED)
            self.assertGreater(np.abs(before.astype(int)-after.astype(int)).max(),0)
            digest=hashlib.sha256()
            with av.open(str(out/'candidate-rgb8.mp4')) as container:
                decoded=list(container.decode(video=0))
                self.assertEqual(len(decoded),8)
                for number,frame in enumerate(decoded):
                    self.assertEqual(frame.pts*frame.time_base,Fraction(number,60))
                    pixels=frame.to_ndarray(format='bgr24')
                    self.assertEqual(pixels.shape,(24,32,3))
                    digest.update(pixels.tobytes())
                np.testing.assert_array_equal(decoded[0].to_ndarray(format='bgr24'),
                    np.rint(original.astype(np.float32)/257).astype(np.uint8))
            self.assertEqual(digest.hexdigest(),report['video_quantized_pixel_sha256'])

            partial_out=temporary/'partial-out'
            partial_command=command.copy()
            partial_command[partial_command.index('--stop')+1]='3'
            partial_command[partial_command.index('--out')+1]=str(partial_out)
            partial_command.extend(['--start','1','--candidate-context-start','1',
                                    '--candidate-context-stop','3','--require-complete-masks',
                                    '--save-all'])
            result=subprocess.run(partial_command,cwd=temporary,capture_output=True,text=True,timeout=60)
            self.assertEqual(result.returncode,0,result.stdout+result.stderr)
            partial=json.loads((partial_out/'report.json').read_text())
            self.assertEqual(partial['candidate_context'],[1,3])
            self.assertTrue(partial['complete_candidate_mask_coverage'])
            self.assertEqual(partial['frame_reports'][0]['frame'],1)
            self.assertEqual(partial['frame_reports'][0]['time'],1)
            self.assertEqual(len(list(partial_out.glob('candidate-*.png'))),5)
            np.testing.assert_array_equal(
                cv2.imread(str(partial_out/'candidate-00000.png'),cv2.IMREAD_UNCHANGED),
                cv2.imread(str(source/'f00001.png'),cv2.IMREAD_UNCHANGED))


if __name__=='__main__':
    unittest.main()
