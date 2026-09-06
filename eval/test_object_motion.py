"""Independent ownership controls and a source-only mask-correction harness.

Partial SCREEN masks can tear either a world-held or a screen-held object.
Seeing the tear alone cannot establish which whole-object correction is right.
These fixtures deliberately do not encode a production object classifier or
assume that a semantic SCREEN replacement or WORLD veto solves the problem.
"""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import unittest

import cv2
import numpy as np

from cadence.camera import CameraPath, estimate_camera
from cadence.layers import LayeredRenderer
from cadence.object_motion import measure_object_pair
from cadence.segmentation import segment_screen
from eval.bench_layered import _render_arm, camera_scores, mask_scores
from eval.layered_fixture import FixtureConfig, LayeredFixture, save_contact_sheet


class ObjectMotionFixture:
    """An opaque inked object, panning background, and known interior fragments.

    Source frames are float32 BGR on 0..255. The camera moves four pixels per
    source frame. ``hold_space`` controls the entire object's transport, while
    ``redraw_first`` makes its first drawing different from the later held cel.
    True geometry is available only to evaluation, never an automatic candidate.
    """

    def __init__(self, hold_space='world', redraw_first=False):
        if hold_space not in ('world', 'screen'):
            raise ValueError('hold_space must be world or screen')
        self.hold_space = hold_space
        self.redraw_first = redraw_first
        self.height, self.width, self.nframes = 128, 192, 5
        self.camera = CameraPath.from_positions([[4 * index, 0] for index in range(self.nframes)])
        yy, xx = np.mgrid[:self.height, :self.width]
        self.background = np.stack((70 + (xx % 31) * 2 + (yy % 13),
                                    100 + (yy % 23) * 2 + (xx % 17),
                                    130 + (xx % 19) + (yy % 29)), axis=2).astype(np.float32)
        support = np.zeros((self.height, self.width), np.uint8)
        cv2.ellipse(support, (96, 89), (34, 34), 0, 0, 360, 1, -1)
        cv2.line(support, (75, 66), (49, 24), 1, 18)
        cv2.circle(support, (48, 21), 10, 1, -1)
        cv2.line(support, (118, 70), (144, 47), 1, 16)
        cv2.ellipse(support, (96, 44), (24, 25), 0, 0, 360, 1, -1)
        self.support = support.astype(bool)
        drawing = np.full((self.height, self.width, 3), (116, 150, 175), np.float32)
        drawing[yy > 70] = (85, 112, 138)
        contours, _ = cv2.findContours(support, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(drawing, contours, -1, (22, 24, 26), 3)
        cv2.line(drawing, (80, 76), (115, 112), (25, 30, 35), 4)
        cv2.line(drawing, (71, 94), (120, 85), (38, 43, 48), 3)
        cv2.ellipse(drawing, (97, 48), (15, 11), 0, 0, 180, (38, 43, 48), 3)
        cv2.circle(drawing, (87, 38), 5, (225, 225, 225), -1)
        cv2.circle(drawing, (106, 38), 5, (225, 225, 225), -1)
        cv2.circle(drawing, (88, 39), 2, (12, 12, 12), -1)
        cv2.circle(drawing, (107, 39), 2, (12, 12, 12), -1)
        self.drawings = (255 - drawing, drawing) if redraw_first else (drawing, drawing)
        fragments = np.zeros(support.shape, np.uint8)
        fragments[37:57, 83:109] = 1
        fragments[81:98, 79:110] = 1
        fragments &= cv2.erode(support, np.ones((11, 11), np.uint8))
        self.fragments = fragments.astype(bool)
        self.frames = np.stack([self.render(index) for index in range(self.nframes)])
        self.object_masks = np.stack([self.object_mask(index) for index in range(self.nframes)])
        self.fragment_masks = np.stack([self.fragment_mask(index) for index in range(self.nframes)])

    def _transport(self, image, time, nearest=False):
        matrix = np.float32([[1, 0, 4 * time], [0, 1, 0]])
        return cv2.warpAffine(image, matrix, (self.width, self.height),
                              flags=cv2.INTER_NEAREST if nearest else cv2.INTER_CUBIC,
                              borderMode=cv2.BORDER_REFLECT_101)

    def object_mask(self, time):
        """Return known opaque-object support at a continuous source time."""
        if self.hold_space == 'screen':
            return self.support.copy()
        return self._transport(self.support.astype(np.uint8), time, nearest=True).astype(bool)

    def fragment_mask(self, time):
        """Return intentionally incomplete SCREEN labels inside the object."""
        if self.hold_space == 'screen':
            return self.fragments.copy()
        return self._transport(self.fragments.astype(np.uint8), time, nearest=True).astype(bool)

    def render(self, time):
        """Render continuous camera motion and a source-held discrete drawing."""
        drawing = self.drawings[0 if time < 1 else 1]
        background = self._transport(self.background, time)
        if self.hold_space == 'world':
            drawing = self._transport(drawing, time)
        return np.where(self.object_mask(time)[:, :, None], drawing, background).astype(np.float32)


def motion_pair_errors(left, right, target_scope, transform):
    """Measure whole-object pair fits without claiming either is trustworthy.

    ``target_scope`` is fixed independently of either prediction. Both errors
    can be high after a redraw, or both zero on a blank region. Neither case
    identifies hold space, even if a numerical argmin happens to exist.
    """
    scope = np.asarray(target_scope, bool)
    if left.shape != right.shape or scope.shape != left.shape[:2] or not scope.any():
        raise ValueError('pair images and a nonempty scope must share geometry')
    aligned = cv2.warpAffine(left, np.asarray(transform)[:2], left.shape[1::-1],
                             flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)
    return dict(screen_mae=float(np.abs(right - left)[scope].mean()),
                world_mae=float(np.abs(right - aligned)[scope].mean()))


def evaluate_layered_candidate(candidate, config=None, out=None):
    """Compare a source-only mask correction with the unchanged classical arm.

    ``candidate(source, camera, base_masks)`` returns ``(masks, diagnostics)``.
    It receives no fixture, true layer masks, or analytic camera. Both arms use
    the same automatically estimated camera and the existing renderer/metrics.
    This harness is neutral about the correction strategy. Optional ``out``
    persists masks, outputs, metrics, and a contact sheet for inspection.
    """
    config = config or FixtureConfig(nframes=18, seed=17, noise_sigma=0)
    fixture = LayeredFixture(config)
    source = fixture.source_frames.astype(np.float32) / 257
    digest = hashlib.sha256(source.tobytes()).hexdigest()
    root = Path(__file__).resolve().parents[1]
    code_files = ('cadence/camera.py', 'cadence/segmentation.py', 'cadence/layers.py',
                  'eval/layered_fixture.py', 'eval/bench_layered.py', 'eval/test_object_motion.py')
    code_hashes = {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in code_files}
    camera = estimate_camera(source)
    camera_before = camera.matrices.copy()
    classical, classical_rows = segment_screen(source, camera, max_width=source.shape[2])
    corrected, diagnostic = candidate(source, camera, classical.copy())
    corrected = np.asarray(corrected)
    if corrected.dtype != np.bool_ or corrected.shape != classical.shape:
        raise ValueError('candidate masks must be boolean and match all source images')
    if hashlib.sha256(source.tobytes()).hexdigest() != digest:
        raise ValueError('candidate mutated its supplied source images')
    if not np.array_equal(camera.matrices, camera_before):
        raise ValueError('mask correction candidate mutated the shared camera')
    variants, arms = {}, {}
    for name, masks, rows in (('classical', classical, classical_rows), ('candidate', corrected, diagnostic)):
        variants[name], arms[name] = _render_arm(fixture, source, camera, masks, rows)
        expected = np.stack([fixture.render(t).screen_alpha > .5 for t in fixture.source_times])
        arms[name]['mask'] = mask_scores(masks, expected)
    report = dict(config=asdict(config), source_sha256=digest, code_sha256=code_hashes, arms=arms,
                  camera=camera_scores(fixture, camera),
                  protocol='source-only mask correction; existing independent synthetic metrics')
    if out is not None:
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        (out / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
        np.savez_compressed(out / 'analysis.npz', camera=camera.matrices,
                            classical_masks=classical, candidate_masks=corrected,
                            output_times=fixture.output_times, **variants)
        save_contact_sheet(out / 'comparison.jpg', fixture, dict(truth=fixture.ground_truth(), **variants))
    return report


def save_object_controls(out):
    """Save exact synthetic tearing controls and their fixed-scope measurements."""
    from eval.real_layered import _image_strip, error_statistics

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    report = dict(protocol='known synthetic ownership; deliberately injected interior SCREEN fragments', cases={})
    for space in ('world', 'screen'):
        fixture = ObjectMotionFixture(space)
        truth = fixture.render(1.5)
        scope = fixture.object_mask(1.5)
        core = cv2.erode(scope.astype(np.uint8), np.ones((11, 11), np.uint8)).astype(bool)
        supports = dict(fragments=fixture.fragment_masks, whole_screen=fixture.object_masks,
                        whole_world=np.zeros_like(fixture.object_masks))
        variants, scores = {}, {}
        for name, masks in supports.items():
            renderer = LayeredRenderer(fixture.frames, fixture.camera, masks)
            variants[name] = renderer.render(1.5)
            error = np.abs(variants[name] - truth).mean(axis=2)
            scores[name] = dict(opaque_interior=error_statistics(error, core),
                               whole_object=error_statistics(error, scope),
                               source_identity=all(np.array_equal(renderer.render(i), frame)
                                                   for i, frame in enumerate(fixture.frames)))
        labels = ['Known truth', 'Partial SCREEN', 'Whole SCREEN', 'Whole WORLD']
        sheet = _image_strip([truth, *(variants[name] for name in supports)], labels)
        cv2.imwrite(str(out / (space + '-control.png')), sheet)
        np.savez_compressed(out / (space + '-control.npz'), truth=truth, source=fixture.frames,
                            camera=fixture.camera.matrices, object_masks=fixture.object_masks,
                            fragment_masks=fixture.fragment_masks, **variants)
        report['cases'][space] = scores
    redraw = ObjectMotionFixture('screen', redraw_first=True)
    scope = cv2.erode(redraw.support.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    transform = redraw.camera.matrices[1]
    report['redraw_pair'] = motion_pair_errors(redraw.frames[0], redraw.frames[1], scope, transform)
    report['later_held_pair'] = motion_pair_errors(redraw.frames[1], redraw.frames[2], scope, transform)
    sheet = _image_strip([redraw.frames[0], redraw.frames[1], redraw.frames[2]],
                        ['Different drawing 0', 'Held drawing 1', 'Held drawing 2'])
    cv2.imwrite(str(out / 'isolated-redraw.png'), sheet)
    (out / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    return report


class ObjectMotionTests(unittest.TestCase):
    def test_interior_screen_fragments_tear_a_world_object(self):
        fixture = ObjectMotionFixture('world')
        core = cv2.erode(fixture.object_mask(1.5).astype(np.uint8), np.ones((11, 11), np.uint8)).astype(bool)
        partial = LayeredRenderer(fixture.frames, fixture.camera, fixture.fragment_masks).render(1.5)
        world = LayeredRenderer(fixture.frames, fixture.camera, np.zeros_like(fixture.fragment_masks)).render(1.5)
        wrong_whole = LayeredRenderer(fixture.frames, fixture.camera, fixture.object_masks).render(1.5)
        truth = fixture.render(1.5)
        np.testing.assert_allclose(world[core], truth[core], atol=1e-5)
        self.assertGreater(float(np.abs(partial - truth)[core].mean()), 1)
        self.assertGreater(float(np.abs(wrong_whole - truth)[core].mean()), 1)
        self.assertGreater(float(np.abs(partial - truth)[core].max()), 20)

    def test_wholesale_world_veto_tears_the_matching_screen_object(self):
        fixture = ObjectMotionFixture('screen')
        core = cv2.erode(fixture.object_mask(1.5).astype(np.uint8), np.ones((11, 11), np.uint8)).astype(bool)
        partial = LayeredRenderer(fixture.frames, fixture.camera, fixture.fragment_masks).render(1.5)
        screen = LayeredRenderer(fixture.frames, fixture.camera, fixture.object_masks).render(1.5)
        wrong_world = LayeredRenderer(fixture.frames, fixture.camera, np.zeros_like(fixture.fragment_masks)).render(1.5)
        truth = fixture.render(1.5)
        np.testing.assert_allclose(screen[core], truth[core], atol=1e-4)
        self.assertGreater(float(np.abs(partial - truth)[core].mean()), 1)
        self.assertGreater(float(np.abs(wrong_world - truth)[core].mean()), 1)

    def test_unchanged_pairs_separate_world_and_screen_hold(self):
        for space in ('world', 'screen'):
            fixture = ObjectMotionFixture(space)
            scope = cv2.erode(fixture.object_mask(2).astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
            transform = fixture.camera.matrices[2] @ np.linalg.inv(fixture.camera.matrices[1])
            errors = motion_pair_errors(fixture.frames[1], fixture.frames[2], scope, transform)
            self.assertLess(errors[space + '_mae'], 1e-5)
            self.assertGreater(errors[('screen' if space == 'world' else 'world') + '_mae'], 5)

    def test_isolated_redraw_has_no_trustworthy_pair_fit(self):
        fixture = ObjectMotionFixture('screen', redraw_first=True)
        scope = cv2.erode(fixture.object_mask(1).astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
        transform = fixture.camera.matrices[1] @ np.linalg.inv(fixture.camera.matrices[0])
        redraw = motion_pair_errors(fixture.frames[0], fixture.frames[1], scope, transform)
        later = motion_pair_errors(fixture.frames[1], fixture.frames[2], scope, transform)
        self.assertGreater(redraw['screen_mae'], 20)
        self.assertGreater(redraw['world_mae'], 20)
        self.assertLess(redraw['world_mae'], redraw['screen_mae'])
        self.assertLess(later['screen_mae'], 1e-5)
        self.assertGreater(later['world_mae'], 5)

    def test_blank_regions_cannot_establish_hold_space(self):
        blank = np.full((48, 64, 3), 100, np.float32)
        scope = np.zeros((48, 64), bool)
        scope[8:40, 8:56] = True
        errors = motion_pair_errors(blank, blank, scope, np.float32([[1, 0, 4], [0, 1, 0]]))
        self.assertEqual(errors, dict(screen_mae=0.0, world_mae=0.0))

    def test_mixed_object_proposal_has_no_single_rigid_hold(self):
        world, screen = ObjectMotionFixture('world'), ObjectMotionFixture('screen')
        left = np.concatenate((world.frames[1], screen.frames[1]), axis=1)
        right = np.concatenate((world.frames[2], screen.frames[2]), axis=1)
        support = np.concatenate((world.object_mask(2), screen.object_mask(2)), axis=1)
        scope = cv2.erode(support.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
        errors = motion_pair_errors(left, right, scope, np.float32([[1, 0, 4], [0, 1, 0]]))
        self.assertGreater(errors['screen_mae'], 3)
        self.assertGreater(errors['world_mae'], 3)

    def test_injected_fragments_are_inside_opaque_objects(self):
        for space in ('world', 'screen'):
            fixture = ObjectMotionFixture(space)
            for masks, objects in zip(fixture.fragment_masks, fixture.object_masks):
                interior = cv2.erode(objects.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
                self.assertTrue(np.all(interior[masks]))
                self.assertGreater(int(masks.sum()), 100)

    def test_candidate_harness_preserves_controls_and_source_identity(self):
        config = FixtureConfig(width=128, height=80, nframes=4, seed=73, noise_sigma=0)
        expected = LayeredFixture(config).source_frames.astype(np.float32) / 257
        def identity(source, camera, base):
            np.testing.assert_array_equal(source, expected)
            self.assertEqual(len(camera.matrices), len(source))
            return base, []
        report = evaluate_layered_candidate(identity, config)
        for key in ('all_mae', 'boundary_mae', 'world_foreground_mae', 'screen_foreground_mae'):
            self.assertEqual(report['arms']['classical'][key], report['arms']['candidate'][key])
        self.assertTrue(report['arms']['candidate']['source_bit_identity'])
        self.assertEqual(report['arms']['candidate']['source_timestamps_checked'], 4)


class ObjectPairClassifierTests(unittest.TestCase):
    def test_symmetric_held_objects_and_reverse_pairs(self):
        for space in ('world', 'screen'):
            fixture = ObjectMotionFixture(space)
            for first, second in ((0, 1), (2, 1)):
                with self.subTest(space=space, pair=(first, second)):
                    matrix = fixture.camera.matrices[second] @ np.linalg.inv(fixture.camera.matrices[first])
                    row = measure_object_pair(fixture.frames[first], fixture.frames[second],
                                              fixture.object_masks[first], fixture.object_masks[second], matrix)
                    self.assertEqual(row['hold_space'], space)
                    self.assertEqual(row['models']['screen']['pixels'], row['models']['world']['pixels'])
                    self.assertGreaterEqual(row['textured_tiles'], 4)

    def test_redraw_abstains_even_after_a_later_held_pair(self):
        fixture = ObjectMotionFixture('screen', redraw_first=True)
        matrix = fixture.camera.matrices[1]
        stable = measure_object_pair(fixture.frames[1], fixture.frames[2],
                                     fixture.object_masks[1], fixture.object_masks[2], matrix)
        self.assertEqual(stable['hold_space'], 'screen')
        redraw = measure_object_pair(fixture.frames[0], fixture.frames[1],
                                     fixture.object_masks[0], fixture.object_masks[1], matrix)
        self.assertEqual(redraw['hold_space'], 'unknown')
        self.assertEqual(redraw['reason'], 'neither_model_fits')
        self.assertGreater(min(row['mae'] for row in redraw['models'].values()), 20)

    def test_mixed_world_and_screen_proposal_abstains(self):
        world, screen = ObjectMotionFixture('world'), ObjectMotionFixture('screen')
        frames = [np.concatenate((world.frames[i], screen.frames[i]), axis=1) for i in (1, 2)]
        masks = [np.concatenate((world.object_masks[i], screen.object_masks[i]), axis=1) for i in (1, 2)]
        row = measure_object_pair(*frames, *masks, world.camera.matrices[1])
        self.assertEqual(row['hold_space'], 'unknown')
        self.assertEqual(row['reason'], 'mixed_local_motion')
        self.assertGreater(row['decisive_tiles']['screen'], 0)
        self.assertGreater(row['decisive_tiles']['world'], 0)

    def test_blank_and_independent_or_repeated_grain_abstain(self):
        rng = np.random.default_rng(321)
        shape = (96, 128)
        mask = np.zeros(shape, bool)
        mask[8:-8, 8:-8] = True
        matrix = np.array([[1, 0, 4], [0, 1, 0], [0, 0, 1]], float)
        blank = np.full((*shape, 3), 120, np.float32)
        self.assertEqual(measure_object_pair(blank, blank, mask, mask, matrix)['hold_space'], 'unknown')
        for sigma in (1, 6, 12):
            for blur in (0, 1.5, 4):
                grain = [rng.normal(size=shape).astype(np.float32) for _ in range(2)]
                if blur:
                    grain = [cv2.GaussianBlur(item, (0, 0), blur) for item in grain]
                frames = [np.repeat((120 + item * (sigma / item.std()))[:, :, None], 3, axis=2)
                          for item in grain]
                for repeat in (False, True):
                    with self.subTest(sigma=sigma, blur=blur, repeated=repeat):
                        second = frames[0] if repeat else frames[1]
                        row = measure_object_pair(frames[0], second, mask, mask, matrix)
                        self.assertEqual(row['hold_space'], 'unknown')

    def test_zero_camera_displacement_cannot_distinguish_hold_models(self):
        fixture = ObjectMotionFixture('screen')
        row = measure_object_pair(fixture.frames[1], fixture.frames[2],
                                  fixture.object_masks[1], fixture.object_masks[2], np.eye(3))
        self.assertEqual(row['hold_space'], 'unknown')
        self.assertEqual(row['reason'], 'indistinguishable_models')

    def test_localized_detail_does_not_own_a_large_blank_proposal(self):
        image = np.full((128, 192, 3), 120, np.float32)
        for x in range(22, 46, 6):
            cv2.line(image, (x, 24), (x, 46), (15, 15, 15), 3)
        mask = np.zeros(image.shape[:2], bool)
        mask[8:-8, 8:-8] = True
        matrix = np.array([[1, 0, 4], [0, 1, 0], [0, 0, 1]], float)
        row = measure_object_pair(image, image, mask, mask, matrix)
        self.assertEqual(row['hold_space'], 'unknown')
        self.assertIn(row['reason'], ('insufficient_texture', 'insufficient_spatial_support'))

    def test_other_object_transform_abstains(self):
        fixture = ObjectMotionFixture('screen')
        vertical = np.float32([[1, 0, 0], [0, 1, 7]])
        frame = cv2.warpAffine(fixture.frames[1], vertical, (fixture.width, fixture.height))
        mask = cv2.warpAffine(fixture.object_masks[1].astype(np.uint8), vertical,
                              (fixture.width, fixture.height), flags=cv2.INTER_NEAREST).astype(bool)
        row = measure_object_pair(fixture.frames[1], frame, fixture.object_masks[1], mask,
                                  fixture.camera.matrices[1])
        self.assertEqual(row['hold_space'], 'unknown')

    def test_resize_preserves_source_to_target_geometry(self):
        fixture = ObjectMotionFixture('world')
        frames = [np.repeat(np.repeat(frame, 2, axis=0), 2, axis=1) for frame in fixture.frames[:2]]
        masks = [np.repeat(np.repeat(mask, 2, axis=0), 2, axis=1) for mask in fixture.object_masks[:2]]
        matrix = np.array([[1, 0, 8], [0, 1, 0], [0, 0, 1]], float)
        row = measure_object_pair(*frames, *masks, matrix, max_width=fixture.width)
        self.assertEqual(row['analysis_size'], [fixture.width, fixture.height])
        self.assertEqual(row['hold_space'], 'world')
        self.assertLess(row['models']['world']['mae'], 1e-5)

    def test_existing_fixture_with_explicit_oracle_masks_and_camera(self):
        # Only masks and camera are oracle inputs; RGB comes from noisy sources.
        for seed in (17, 73):
            for camera_kind in ('translation', 'similarity'):
                for jpeg in (None, 85):
                    fixture = LayeredFixture(FixtureConfig(nframes=4, seed=seed, camera=camera_kind,
                                                           noise_sigma=1.2, jpeg_quality=jpeg))
                    source = fixture.source_frames.astype(np.float32) / 257
                    camera = [np.vstack((fixture.camera_matrix(i), [0, 0, 1])) for i in (0, 1)]
                    matrix = camera[1] @ np.linalg.inv(camera[0])
                    for space in ('world', 'screen'):
                        with self.subTest(seed=seed, camera=camera_kind, jpeg=jpeg, space=space):
                            truth = [fixture.render(i) for i in (0, 1)]
                            masks = [(item.world_alpha > .999) & (item.screen_alpha < .001)
                                     if space == 'world' else item.screen_alpha > .999 for item in truth]
                            row = measure_object_pair(source[0], source[1], *masks, matrix)
                            self.assertEqual(row['hold_space'], space)

    def test_invalid_geometry_and_empty_support_are_not_silently_accepted(self):
        fixture = ObjectMotionFixture('screen')
        first, second = fixture.frames[:2]
        mask = fixture.support
        empty = np.zeros_like(mask)
        row = measure_object_pair(first, second, empty, empty, np.eye(3))
        self.assertEqual(row['hold_space'], 'unknown')
        self.assertEqual(row['common_pixels'], 0)
        for invalid in (np.zeros((3, 3)), np.eye(2), np.full((3, 3), np.nan)):
            with self.assertRaises(ValueError):
                measure_object_pair(first, second, mask, mask, invalid)
        with self.assertRaises(ValueError):
            measure_object_pair(first, second, mask.astype(np.uint8), mask, np.eye(3))
        with self.assertRaises(ValueError):
            measure_object_pair(first + 256, second, mask, mask, np.eye(3))


if __name__ == '__main__':
    unittest.main()
