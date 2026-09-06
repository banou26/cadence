"""Conditional shot audits must detect tears without certifying unknown pixels."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from cadence.camera import CameraPath
from probes.audit_shot_regions import (conditional_metrics, frame_timing, load_extra_witnesses, observed_witnesses,
                                      summarize_interpolated, verify_source_context)
from probes.verify_preceding_context import verify_overlap


class ShotAuditTests(unittest.TestCase):
    def test_recovered_context_must_overlap_original_source_pixels_exactly(self):
        frames = np.arange(3*16*24*3, dtype=np.uint16).reshape(3, 16, 24, 3)
        source = frames[1:].copy()
        self.assertEqual(verify_overlap(frames, source, 1), 2)
        source[1, 5, 6, 2] += 1
        with self.assertRaisesRegex(ValueError, 'source pixels'):
            verify_overlap(frames, source, 1)
        with self.assertRaises(ValueError):
            verify_overlap(frames, source, 0)

    def test_external_controls_require_exact_artifact_source_and_camera_binding(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            artifact = directory / 'witnesses.npz'
            manifest = [dict(name='f00000.png', shape=[12, 16, 3], dtype='uint16', pixel_sha256='a'*64)]
            camera = np.eye(3)[None]
            screen, world = np.zeros((1, 12, 16), bool), np.zeros((1, 12, 16), bool)
            screen[0, 3:6, 4:8] = True
            np.savez(artifact, source_indices=np.array([0]), screen=screen, world=world, camera=camera)
            report = dict(source_manifest=manifest, observation_count=1,
                          artifact_sha256={artifact.name: hashlib.sha256(artifact.read_bytes()).hexdigest()})
            (directory/'report.json').write_text(json.dumps(report))
            controls = load_extra_witnesses([f'previous={artifact}'], manifest, camera, (12, 16))
            self.assertEqual(controls[0]['screen'].sum(), 12)
            changed = camera.copy()
            changed[0, 0, 2] = 1
            with self.assertRaisesRegex(ValueError, 'camera'):
                load_extra_witnesses([f'previous={artifact}'], manifest, changed, (12, 16))
            screen[0, 0, 0] = True
            np.savez(artifact, source_indices=np.array([0]), screen=screen, world=world, camera=camera)
            with self.assertRaisesRegex(ValueError, 'artifact'):
                load_extra_witnesses([f'previous={artifact}'], manifest, camera, (12, 16))

    def test_exact_and_clamped_outputs_are_not_interpolation_success(self):
        report = dict(source_rate='24000/1001', output_rate='60', source_range=[0, 4],
                      frame_reports=[dict(output_index=0, time=0),
                                     dict(output_index=1, time=400/1001),
                                     dict(output_index=8, time=3)])
        self.assertEqual(frame_timing(report, 0)['kind'], 'exact_source')
        self.assertEqual(frame_timing(report, 1)['kind'], 'interpolated')
        self.assertEqual(frame_timing(report, 8)['kind'], 'clamped_source')
        with self.assertRaises(ValueError):
            frame_timing(report, 2)

    def test_empty_support_is_unknown_and_real_tearing_is_detected(self):
        source = np.full((32, 40, 3), 80, np.float32)
        support = np.zeros(source.shape[:2], bool)
        empty = conditional_metrics(source, source, support)
        self.assertIsNone(empty['mae'])
        self.assertIsNone(empty['severe_pixels'])
        support[5:25, 5:35] = True
        clean = conditional_metrics(source, source, support)
        self.assertEqual(clean['severe_pixels'], 0)
        torn = source.copy()
        torn[10:20, 15:18, 0] += 30
        bad = conditional_metrics(torn, source, support)
        self.assertEqual(bad['severe_pixels'], 30)
        self.assertEqual(bad['severe_components'], 1)
        self.assertGreater(bad['mae'], clean['mae'])

    def test_same_pair_witnesses_reject_redraw_and_distinguish_screen_world(self):
        rng = np.random.default_rng(47)
        texture = rng.uniform(20, 230, (96, 144, 3)).astype(np.float32)
        texture = cv2.GaussianBlur(texture, (0, 0), 1)
        drawing = rng.uniform(20, 230, (50, 60, 3)).astype(np.float32)
        drawing = cv2.GaussianBlur(drawing, (0, 0), 1)
        camera = CameraPath.from_positions([[0, 0], [-6, 0], [-12, 0], [-18, 0]])
        frames = []
        for matrix in camera.matrices:
            frame = cv2.warpAffine(texture, matrix[:2], (144, 96), borderMode=cv2.BORDER_REFLECT)
            frame[25:75, 40:100] = drawing
            frames.append(frame)
        frames = np.stack(frames)
        screen, world, _ = observed_witnesses(frames, camera.matrices, 1)
        self.assertGreater(screen[35:65, 52:87].mean(), .5)
        self.assertGreater(world[12:19, 40:105].mean(), .3)
        self.assertEqual(world[35:65, 52:87].sum(), 0)
        # Deliberately break the held drawing at the target, not its neighbors.
        frames[1, 25:75, 40:100] = 255 - drawing
        changed, _, _ = observed_witnesses(frames, camera.matrices, 1)
        self.assertEqual(changed[35:65, 52:87].sum(), 0)

    def test_one_matching_neighbor_cannot_certify_a_hold(self):
        rng = np.random.default_rng(41)
        frame = rng.uniform(0, 255, (32, 48, 3)).astype(np.float32)
        frames = np.stack([frame, frame])
        matrices = CameraPath.from_positions([[0, 0], [-5, 0]]).matrices
        screen, world, _ = observed_witnesses(frames, matrices, 0)
        self.assertFalse(screen.any())
        self.assertFalse(world.any())
        positive, _, _ = observed_witnesses(frames, matrices, 0, required_pairs=1)
        self.assertTrue(positive.any())

    def test_summary_does_not_count_exact_or_clamped_frames(self):
        source = np.zeros((10, 10, 3), np.float32)
        known, unknown = np.ones((10, 10), bool), np.zeros((10, 10), bool)
        good = conditional_metrics(source, source, known)
        bad = conditional_metrics(source + 20, source, known)
        empty = conditional_metrics(source, source, unknown)
        reports = [dict(kind=kind, metrics={'region': {'candidate': {'screen': metric, 'world': empty}}})
                   for kind, metric in [('exact_source', good), ('interpolated', bad),
                                        ('clamped_source', good), ('clamped_source', good)]]
        summary = summarize_interpolated(reports)['region']['candidate']
        self.assertEqual(summary['screen']['mae'], 20)
        self.assertEqual(summary['screen']['severe_fraction'], 1)
        self.assertEqual(summary['screen']['evaluated_frames'], 1)
        self.assertIsNone(summary['world']['mae'])
        self.assertIsNone(summary['world']['severe_pixels'])

    def test_source_provenance_cannot_silently_match_different_pixels(self):
        row = dict(name='f00000.png', shape=[12, 16, 3], dtype='uint16', pixel_sha256='a' * 64)
        self.assertTrue(verify_source_context([row], [row]))
        self.assertFalse(verify_source_context(None, [row]))
        for declared in ([], [dict(row, pixel_sha256='b' * 64)], [row, row]):
            with self.assertRaises(ValueError):
                verify_source_context(declared, [row])


if __name__ == '__main__':
    unittest.main()
