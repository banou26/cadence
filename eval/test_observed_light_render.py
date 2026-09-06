"""Sparse observed light rendering preserves anchors and unproven RGB16 pixels."""
import copy
from fractions import Fraction
import math
from pathlib import Path
import hashlib
import json
import shutil
import tempfile
from types import SimpleNamespace
import unittest

import cv2
import numpy as np

from probes.recompose_native_masks import sample_kind
from probes.render_observed_light import composite_observed, validate_timeline, verify_native_frame
from tools.layered import load_frames, output16


class ObservedLightRenderTests(unittest.TestCase):
    def setUp(self):
        self.background = np.random.default_rng(128).uniform(20, 100, (16, 24, 3)).astype(np.float32)
        self.target = self.background + np.array([7, -4, 3], np.float32)
        self.valid = np.ones((16, 24), bool)
        self.models = np.ones((16, 24), np.uint8)

    def test_additive_known_truth(self):
        source = self.background + 35
        result, active, clipped = composite_observed(source, self.background, self.target,
            self.valid, self.valid, output16(source), self.models)
        np.testing.assert_array_equal(result, output16(self.target + 35))
        self.assertTrue(active.all())
        self.assertEqual(clipped, 0)

    def test_screen_known_truth(self):
        light = np.array([15, 45, 130], np.float32)
        source = light + (1 - light / 255) * self.background
        result, _, _ = composite_observed(source, self.background, self.target,
            self.valid, self.valid, output16(source), self.models * 2)
        np.testing.assert_allclose(result.astype(int), output16(light + (1 - light / 255) * self.target), atol=1)

    def test_unknown_and_abstained_pixels_retain_all_sixteen_bits(self):
        source = self.background + 35
        baseline = output16(source) + np.uint16(1)
        current, target = self.valid.copy(), self.valid.copy()
        current[2, 3] = False
        target[4, 5] = False
        self.models[6, 7] = 0
        result, active, _ = composite_observed(source, self.background, self.target,
            current, target, baseline, self.models)
        self.assertFalse(active[2, 3])
        self.assertFalse(active[4, 5])
        self.assertFalse(active[6, 7])
        np.testing.assert_array_equal(result[~active], baseline[~active])
        self.assertTrue((result[active] != baseline[active]).any())

    def test_anchor_bypasses_models_and_wrong_baseline(self):
        source = self.background + 35
        result, active, clipped = composite_observed(source, self.background, self.target,
            self.valid, self.valid, output16(self.target), self.models, source_anchor=True)
        np.testing.assert_array_equal(result, output16(source))
        self.assertFalse(active.any())
        self.assertEqual(clipped, 0)

    def test_unknown_placeholder_values_cannot_change_output(self):
        source = self.background + 35
        current = self.valid.copy()
        current[3:7, 4:8] = False
        first, _, _ = composite_observed(source, self.background, self.target,
            current, self.valid, output16(source), self.models * 2)
        background = self.background.copy()
        background[~current] = 240
        second, _, _ = composite_observed(source, background, self.target,
            current, self.valid, output16(source), self.models * 2)
        np.testing.assert_array_equal(first, second)

    def test_native_baseline_low_bit_mutation_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'candidate-00002.png'
            raw = output16(self.background)
            cv2.imwrite(str(path), raw)
            np.testing.assert_array_equal(verify_native_frame(path, raw), raw)
            wrong = raw.copy()
            wrong[3, 4, 0] += 1
            with self.assertRaises(ValueError):
                verify_native_frame(path, wrong)

    def test_time_grid_rejects_substitution_and_counts_endpoint_holds(self):
        source_rate, output_rate, count = Fraction(24000, 1001), Fraction(60), 4
        rows = []
        for number in range(math.ceil(count * output_rate / source_rate)):
            requested = float(number * source_rate / output_rate)
            time = min(requested, count - 1)
            rows.append(dict(output_index=number, frame=math.floor(time), time=time,
                requested_time=requested, sample_kind=sample_kind(requested, time)))
        report = dict(source_rate=str(source_rate), output_rate=str(output_rate),
            source_range=[0, count], candidate_context=[0, count], frame_reports=rows)
        self.assertEqual(len(validate_timeline(report, count)[2]), 11)
        self.assertEqual(sum(r['sample_kind'] == 'clamped-endpoint' for r in rows), 3)
        wrong = copy.deepcopy(report)
        wrong['frame_reports'][2]['time'] = wrong['frame_reports'][1]['time']
        with self.assertRaises(ValueError):
            validate_timeline(wrong, count)
        wrong = copy.deepcopy(report)
        wrong['frame_reports'][-1]['sample_kind'] = 'interpolated'
        with self.assertRaises(ValueError):
            validate_timeline(wrong, count)

    @unittest.skipUnless(shutil.which('ffmpeg'), 'ffmpeg required for exact video round trip')
    def test_native_sequence_roundtrip_with_observed_screen_light(self):
        from cadence.camera import CameraPath
        from cadence.layers import LayeredRenderer, warp_image
        from probes.render_observed_light import run

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shot, baseline, masks_dir, plate_dir = [root / name for name in ('shot', 'baseline', 'masks', 'plate')]
            for path in (shot, baseline, masks_dir, plate_dir):
                path.mkdir()
            count, height, width = 4, 64, 96
            rng = np.random.default_rng(759)
            plate = cv2.GaussianBlur(rng.uniform(10, 130, (height, width, 3)).astype(np.float32), (3, 3), .7)
            camera = np.repeat(np.eye(3)[None], count, axis=0)
            camera[:, 0, 2] = -np.arange(count) * 4
            light = np.zeros_like(plate)
            light[10:54, 18:70] = [30, 75, 135]
            for index in range(count):
                background = warp_image(plate, camera[index])
                source = light + (1 - light / 255) * background
                cv2.imwrite(str(shot / f'f{index:05d}.png'), output16(source))
            manifest = []
            frames, _ = load_frames(shot, manifest=manifest)
            masks = np.zeros((count, height, width), bool)
            analysis = root / 'analysis.npz'
            np.savez_compressed(analysis, camera=camera, screen=np.packbits(masks, axis=-1))
            opaque_path = masks_dir / 'masks.npz'
            np.savez_compressed(opaque_path, masks=masks, source_indices=np.arange(count), camera=camera)
            opaque_hash = hashlib.sha256(opaque_path.read_bytes()).hexdigest()
            analysis_hash = hashlib.sha256(analysis.read_bytes()).hexdigest()
            (masks_dir / 'report.json').write_text(json.dumps(dict(source_manifest=manifest,
                artifact_sha256={'masks.npz': opaque_hash})))
            plate_path = plate_dir / 'observed-plate.npz'
            np.savez_compressed(plate_path, background=plate, known=np.ones((height, width), bool), camera=camera)
            (plate_dir / 'report.json').write_text(json.dumps(dict(
                status='diagnostic-complete-no-render', source_manifest=manifest, camera_sha256=analysis_hash,
                camera_matrices_sha256=hashlib.sha256(camera.tobytes()).hexdigest(),
                artifact_sha256={'observed-plate.npz': hashlib.sha256(plate_path.read_bytes()).hexdigest()})))
            source_rate, output_rate = Fraction(24000, 1001), Fraction(60)
            renderer = LayeredRenderer(frames, CameraPath.from_matrices(camera), masks)
            rows = []
            for number in range(math.ceil(count * output_rate / source_rate)):
                requested = float(number * source_rate / output_rate)
                time = min(requested, count - 1)
                rows.append(dict(output_index=number, frame=math.floor(time), time=time,
                    requested_time=requested, sample_kind=sample_kind(requested, time)))
                cv2.imwrite(str(baseline / f'candidate-{number:05d}.png'), output16(renderer.render(time)))
            (baseline / 'report.json').write_text(json.dumps(dict(status='complete',
                operation='union-screen', source_manifest=manifest, candidate_npz_sha256=opaque_hash,
                candidate_provenance={'analysis_sha256': analysis_hash},
                source_range=[0, count], candidate_context=[0, count], source_rate=str(source_rate),
                output_rate=str(output_rate), frame_reports=rows)))
            args = SimpleNamespace(shot=shot, baseline=baseline, analysis=analysis, opaque=opaque_path,
                plate=plate_path, previous_report=None, out=root / 'output')
            run(args)
            report = json.loads((args.out / 'report.json').read_text())
            self.assertEqual(report['status'], 'complete')
            self.assertTrue(report['decoded_video_bit_exact'])
            self.assertEqual(len(report['frame_reports']), 11)
            self.assertTrue(any(row['screen_blend_pixels'] > 0 for row in report['source_models']))
            self.assertTrue(any(row['changed_pixels'] > 0 for row in report['frame_reports']))
            for row in report['frame_reports']:
                if row['sample_kind'] != 'interpolated':
                    raw = cv2.imread(str(args.out / f"candidate-{row['output_index']:05d}.png"), cv2.IMREAD_UNCHANGED)
                    np.testing.assert_array_equal(raw, output16(frames[row['frame']]))
if __name__ == '__main__':
    unittest.main()
