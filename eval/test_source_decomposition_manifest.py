"""Tiny saved-file controls; these do not run the extractor or native suite."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from eval.source_decomposition_manifest import load_manifest, recompose_frame, verify_manifest


class SourceDecompositionManifestTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = cv2.getNumThreads()
        cv2.setNumThreads(1)

    @classmethod
    def tearDownClass(cls):
        cv2.setNumThreads(cls.threads)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.plate = np.full((3, 4, 3), 20 * 257, np.uint16)
        self.scene = dict(shot="tiny", frames=2, size=[4, 3],
            plate=dict(file="layer-0-plate.png", at=[[0., 0.], [0., 0.]]), layers=[])

    def save(self, states=None):
        self.assertTrue(cv2.imwrite(str(self.root / "layer-0-plate.png"), self.plate))
        for (layer, state), pixels in (states or {}).items():
            directory = self.root / f"layer-{layer}"
            directory.mkdir(exist_ok=True)
            self.assertTrue(cv2.imwrite(str(directory / f"state-{state:03d}.png"), pixels))
        self.write_manifest()
        return self.root

    def write_manifest(self):
        (self.root / "layers.json").write_text(json.dumps(self.scene))

    def layer(self, layer_id=1, placements=None, states=1):
        result = dict(layer=layer_id, states=states,
            placements=placements if placements is not None else [dict(frame=0, state=0, x=0, y=0, error=0.)])
        self.scene["layers"].append(result)
        return result

    @staticmethod
    def sprite(height=1, width=1, color=(100, 150, 200), alpha=65535):
        pixels = np.empty((height, width, 4), np.uint16)
        pixels[..., :3] = np.array(color, np.uint16) * 257
        pixels[..., 3] = alpha
        return pixels

    def test_empty_layers_16bit_roundtrip_and_complete_bindings(self):
        self.plate[0, 0] = [1, 258, 65534]
        manifest = load_manifest(self.save(), expected_frames=2, expected_size=(4, 3), expected_shot="tiny")
        result = recompose_frame(manifest, 0)
        self.assertEqual(result.image.dtype, np.float32)
        np.testing.assert_array_equal(result.image, self.plate.astype(np.float32) / np.float32(257))
        np.testing.assert_array_equal(result.supported, True)
        np.testing.assert_array_equal(result.painted_alpha, 0.)
        np.testing.assert_array_equal(result.layer_contributions[0], 1.)
        self.assertEqual(set(manifest.input_bindings), {str(self.root / "layers.json"), str(self.root / "layer-0-plate.png")})
        for name, digest in manifest.input_bindings.items():
            self.assertEqual(digest, hashlib.sha256(Path(name).read_bytes()).hexdigest())

    def test_fractional_alpha_not_binary_and_channel_order(self):
        self.layer()
        state = self.sprite(alpha=32768)
        manifest = load_manifest(self.save({(1, 0): state}))
        result = recompose_frame(manifest, 0)
        alpha = 32768 / 65535.
        expected = (np.array([100., 150., 200.]) * alpha + 20. * (1. - alpha)).astype(np.float32)
        np.testing.assert_array_equal(result.image[0, 0], expected)
        self.assertEqual(result.painted_alpha[0, 0], np.float32(alpha))
        self.assertEqual(result.layer_contributions[0][0, 0], np.float32(1. - alpha))
        self.assertEqual(result.layer_contributions[1][0, 0], np.float32(alpha))
        np.testing.assert_array_equal(result.image[1:], 20.)

    def test_layer_order_and_final_contributions_include_occlusion(self):
        self.layer(8)
        self.layer(2)
        manifest = load_manifest(self.save({(8, 0): self.sprite(color=(100, 0, 0), alpha=32768),
                                           (2, 0): self.sprite(color=(0, 0, 200), alpha=16384)}))
        result = recompose_frame(manifest, 0)
        a, b = 32768 / 65535., 16384 / 65535.
        np.testing.assert_allclose(result.image[0, 0],
            ((np.array([100., 0., 0.]) * a + 20 * (1-a)) * (1-b) + np.array([0., 0., 200.]) * b).astype(np.float32), rtol=0, atol=0)
        self.assertEqual(result.layer_contributions[8][0, 0], np.float32(a*(1-b)))
        self.assertEqual(result.layer_contributions[2][0, 0], np.float32(b))
        self.assertEqual(result.painted_alpha[0, 0], np.float32(1-(1-a)*(1-b)))
        np.testing.assert_allclose(sum(result.layer_contributions.values()), 1., rtol=0, atol=1e-7)

    def test_negative_placement_clips_source_crop_on_both_axes(self):
        self.layer(placements=[dict(frame=0, state=0, x=-1, y=-1)])
        state = self.sprite(3, 3)
        state[..., 0] = np.arange(9).reshape(3, 3) * 257
        result = recompose_frame(load_manifest(self.save({(1, 0): state})), 0)
        np.testing.assert_array_equal(result.image[:2, :2], state[1:, 1:, :3].astype(np.float32) / 257)
        np.testing.assert_array_equal(result.painted_alpha[:2, :2], 1.)
        self.assertEqual(float(result.painted_alpha.sum()), 4.)
        np.testing.assert_array_equal(result.image[2], 20.)

    def test_right_bottom_and_fully_offscreen_placements(self):
        self.layer(placements=[dict(frame=0, state=0, x=3, y=2), dict(frame=1, state=0, x=4, y=-20)])
        manifest = load_manifest(self.save({(1, 0): self.sprite(2, 2)}))
        self.assertEqual(float(recompose_frame(manifest, 0).painted_alpha.sum()), 1.)
        later = recompose_frame(manifest, 1)
        np.testing.assert_array_equal(later.image, 20.)
        np.testing.assert_array_equal(later.layer_contributions[1], 0.)

    def test_complete_later_state_is_reused_for_left_entry_without_truncation(self):
        self.layer(placements=[dict(frame=0, state=0, x=-2, y=1), dict(frame=1, state=0, x=0, y=1)])
        state = self.sprite(1, 3)
        state[0, :, 0] = [11*257, 22*257, 33*257]
        manifest = load_manifest(self.save({(1, 0): state}))
        first, later = recompose_frame(manifest, 0), recompose_frame(manifest, 1)
        self.assertEqual(first.image[1, 0, 0], 33.)
        np.testing.assert_array_equal(later.image[1, :3, 0], [11., 22., 33.])
        self.assertEqual(len(manifest.layers[0].states), 1)
        self.assertEqual(first.painted_alpha.sum(), 1.)
        self.assertEqual(later.painted_alpha.sum(), 3.)

    def test_missing_placement_does_not_hold_previous_drawing(self):
        self.layer()
        manifest = load_manifest(self.save({(1, 0): self.sprite()}))
        np.testing.assert_array_equal(recompose_frame(manifest, 1).image, 20.)

    def test_plate_sampling_sign_and_fractional_remap_match_scalar(self):
        self.scene["plate"]["at"][0] = [.5, 0.]
        self.plate[..., 0] = np.array([0, 20, 40, 60], np.uint16)[None] * 257
        result = recompose_frame(load_manifest(self.save()), 0)
        np.testing.assert_array_equal(result.image[0, :, 0], [10., 30., 50., 30.])
        np.testing.assert_array_equal(result.plate_coverage[0], [1., 1., 1., .5])
        np.testing.assert_array_equal(result.supported[0], [True, True, True, False])

    def test_negative_plate_border_partial_is_unsupported_even_near_one(self):
        self.scene["plate"]["at"][0] = [-1/32, -1/32]
        result = recompose_frame(load_manifest(self.save()), 0)
        self.assertEqual(result.plate_coverage[0, 0], (31/32)**2)
        self.assertFalse(result.supported[0, 0])
        self.assertFalse(result.supported[0, 1])
        self.assertTrue(result.supported[1, 1])

    def test_opaque_layer_repairs_geometric_coverage_but_translucent_does_not(self):
        self.scene["plate"]["at"][0] = [100., 0.]
        self.layer()
        state = self.sprite(1, 3)
        state[0, :, 3] = [0, 65534, 65535]
        result = recompose_frame(load_manifest(self.save({(1, 0): state})), 0)
        np.testing.assert_array_equal(result.supported[0], [False, False, True, False])
        np.testing.assert_array_equal(result.plate_coverage, 0.)
        np.testing.assert_array_equal(result.layer_contributions[0], 0.)
        self.assertLess(result.painted_alpha[0, 1], 1.)
        np.testing.assert_array_equal(result.image[0, 2], [100., 150., 200.])

    def test_stale_undeclared_files_and_declared_unused_states_cannot_paint(self):
        self.layer(states=2)
        self.save({(1, 0): self.sprite(), (1, 1): self.sprite(color=(0, 255, 0))})
        (self.root / "layer-1/state-999.png").write_bytes(b"not an image")
        (self.root / "layer-999").mkdir()
        (self.root / "layer-999/state-000.png").write_bytes(b"not an image")
        manifest = load_manifest(self.root)
        result = recompose_frame(manifest, 0)
        np.testing.assert_array_equal(result.image[0, 0], [100., 150., 200.])
        self.assertFalse(any("999" in Path(p).name for p in manifest.input_bindings))
        self.assertEqual(len(manifest.input_bindings), 4)

    def test_input_and_result_arrays_are_detached_and_immutable(self):
        self.layer()
        manifest = load_manifest(self.save({(1, 0): self.sprite()}))
        result = recompose_frame(manifest, 0)
        arrays = [manifest.plate, manifest.plate_at, manifest.layers[0].states[0],
            result.image, result.supported, result.painted_alpha, result.plate_coverage,
            *result.layer_contributions.values()]
        for array in arrays:
            with self.assertRaises(ValueError):
                array.setflags(write=True)
        with self.assertRaises(TypeError):
            manifest.input_bindings["extra"] = "not-bound"
        with self.assertRaises(TypeError):
            manifest.layers[0].placements[1] = manifest.layers[0].placements[0]
        self.plate[:] = 0
        np.testing.assert_array_equal(manifest.plate, 20*257)

    def test_verify_detects_late_png_or_manifest_mutation_and_fresh_load_reads_new_bytes(self):
        self.layer()
        self.save({(1, 0): self.sprite()})
        old = load_manifest(self.root)
        self.assertTrue(cv2.imwrite(str(self.root / "layer-1/state-000.png"), self.sprite(color=(20, 30, 40))))
        with self.assertRaisesRegex(ValueError, "changed"):
            verify_manifest(old)
        fresh = load_manifest(self.root)
        np.testing.assert_array_equal(recompose_frame(fresh, 0).image[0, 0], [20., 30., 40.])
        np.testing.assert_array_equal(recompose_frame(old, 0).image[0, 0], [100., 150., 200.])
        self.scene["shot"] = "other"
        self.write_manifest()
        with self.assertRaisesRegex(ValueError, "changed"):
            verify_manifest(fresh)

    def test_reject_source_association_mismatch(self):
        self.save()
        for options in (dict(expected_frames=3), dict(expected_size=(3, 4)), dict(expected_shot="other")):
            with self.subTest(options=options), self.assertRaises(ValueError):
                load_manifest(self.root, **options)

    def test_reject_malformed_counts_positions_and_placements(self):
        self.layer()
        self.save({(1, 0): self.sprite()})
        original = copy.deepcopy(self.scene)
        mutations = [lambda s: s.update(frames=True), lambda s: s.update(frames=0),
            lambda s: s.update(size=[4.5, 3]), lambda s: s.update(size=[4, 0]),
            lambda s: s["plate"].update(at=[[0., 0.]]),
            lambda s: s["plate"]["at"][0].__setitem__(0, float("nan")),
            lambda s: s["layers"][0].update(states=-1),
            lambda s: s["layers"].append(copy.deepcopy(s["layers"][0])),
            lambda s: s["layers"][0]["placements"].append(copy.deepcopy(s["layers"][0]["placements"][0])),
            lambda s: s["layers"][0]["placements"][0].update(frame=2),
            lambda s: s["layers"][0]["placements"][0].update(state=1),
            lambda s: s["layers"][0]["placements"][0].update(x=.5),
            lambda s: s["layers"][0]["placements"][0].update(y=True),
            lambda s: s["layers"][0]["placements"][0].update(error=float("inf"))]
        for index, mutation in enumerate(mutations):
            with self.subTest(index=index):
                self.scene = copy.deepcopy(original)
                mutation(self.scene)
                self.write_manifest()
                with self.assertRaises(ValueError):
                    load_manifest(self.root)

    def test_reject_missing_bad_wrong_depth_or_wrong_channels_image(self):
        self.layer()
        self.save({(1, 0): self.sprite()})
        target = self.root / "layer-1/state-000.png"
        target.unlink()
        with self.assertRaises(FileNotFoundError):
            load_manifest(self.root)
        target.write_bytes(b"invalid")
        with self.assertRaises(ValueError):
            load_manifest(self.root)
        for bad in (np.zeros((1, 1, 4), np.uint8), np.zeros((1, 1, 3), np.uint16),
                    np.zeros((1, 1), np.uint16)):
            self.assertTrue(cv2.imwrite(str(target), bad))
            with self.assertRaises(ValueError):
                load_manifest(self.root)

    def test_reject_path_escape_alias_and_duplicate_json_field(self):
        self.save()
        (self.root / "alias.png").symlink_to(self.root / "layer-0-plate.png")
        for name in (str(self.root / "layer-0-plate.png"), "alias.png", "../"+self.root.name+"/layer-0-plate.png"):
            self.scene["plate"]["file"] = name
            self.write_manifest()
            with self.assertRaises(ValueError):
                load_manifest(self.root)
        (self.root / "layers.json").write_text('{"frames": 1, "frames": 2}')
        with self.assertRaisesRegex(ValueError, "duplicate"):
            load_manifest(self.root)

    def test_invalid_frame_index_never_wraps(self):
        manifest = load_manifest(self.save())
        for index in (-1, 2, .5, True):
            with self.subTest(index=index), self.assertRaises(ValueError):
                recompose_frame(manifest, index)


if __name__ == "__main__":
    unittest.main()
