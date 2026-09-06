"""Independent transfer-layer coordinate, unknown-support and light controls."""
import unittest

import cv2
import numpy as np

from cadence.cels import TransformTrack
from cadence.transfer_cels import (TransferDrawing, TransferLayer, TransferSceneRenderer,
                                    extract_transfer)


def similarity(scale=1., angle=0., xy=(0, 0)):
    cosine, sine = np.cos(angle), np.sin(angle)
    matrix = np.eye(3)
    matrix[:2, :2] = scale * np.asarray([[cosine, -sine], [sine, cosine]])
    matrix[:2, 2] = xy
    return matrix


def fixed(matrix=None):
    matrix = np.eye(3) if matrix is None else matrix
    return TransformTrack([0, 1], [matrix, matrix])


def layer(name, drawing, motion=None, space='screen'):
    return TransferLayer(name, [drawing], [0], [0], motion or fixed(), space=space)


class TransferCelAuditTests(unittest.TestCase):
    def test_noncommuting_camera_placement_registration_matches_one_combined_warp(self):
        shape = (48, 64)
        rng = np.random.default_rng(93)
        p = rng.uniform(0, 65, (*shape, 3)).astype(np.float32)
        q = rng.uniform(.1, .7, (*shape, 3)).astype(np.float32)
        known = np.ones(shape, bool)
        known[15:18, 20:24] = False
        camera = similarity(1.07, .14, (4, -3))
        motion = similarity(.87, -.21, (6, 7))
        registration = similarity(1.13, .08, (-5, 2))
        transform = camera @ motion @ registration
        self.assertFalse(np.allclose(transform, registration @ motion @ camera))
        base = np.full((*shape, 3), [23, 31, 44], np.float32)
        renderer = TransferSceneRenderer(shape, fixed(camera), [
            layer('bg', TransferDrawing(base, np.zeros(shape))),
            layer('transfer', TransferDrawing(p, q, known=known, to_local=registration),
                  fixed(motion), space='world')])
        actual = renderer.render(.5, require_complete=False)
        options = dict(M=transform[:2], dsize=shape[::-1], flags=cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_CONSTANT)
        pp = cv2.warpAffine(p, **options, borderValue=0)
        qq = cv2.warpAffine(q, **options, borderValue=(1, 1, 1))
        expected_valid = cv2.warpAffine(known.astype(np.float32), **options, borderValue=0) == 1
        np.testing.assert_allclose(actual.transforms[-1], transform, atol=1e-14)
        np.testing.assert_array_equal(actual.image, pp + qq * base)
        np.testing.assert_array_equal(actual.known, expected_valid)

    def test_fractional_known_support_requires_every_contributing_pixel(self):
        shape = (20, 24)
        known = np.ones(shape, bool)
        known[9, 12] = False
        transfer = TransferDrawing(np.full((*shape, 3), 50), np.zeros(shape), known=known,
                                   outside_known=True)
        base = TransferDrawing(np.full((*shape, 3), 10), np.zeros(shape))
        renderer = TransferSceneRenderer(shape, fixed(), [layer('bg', base),
            layer('paint', transfer, fixed(similarity(xy=(.5, .5))))])
        frame = renderer.render(.4, require_complete=False)
        expected = np.ones(shape, bool)
        expected[9:11, 12:14] = False
        np.testing.assert_array_equal(frame.known, expected)
        with self.assertRaises(ValueError):
            renderer.render(.4)

    def test_known_opaque_top_layer_hides_unknown_but_partial_transmission_does_not(self):
        shape = (8, 10)
        unknown = TransferDrawing(np.full((*shape, 3), 200), np.zeros(shape), known=np.zeros(shape, bool))
        for q, expected in [(0., True), (.001, False)]:
            top = TransferDrawing(np.full((*shape, 3), 15), np.full(shape, q))
            frame = TransferSceneRenderer(shape, fixed(), [layer('unknown', unknown), layer('top', top)]).render(
                .2, require_complete=False)
            self.assertEqual(bool(frame.known.all()), expected)
            if expected:
                np.testing.assert_array_equal(frame.image, np.full((*shape, 3), 15))

    def test_colored_transmission_cannot_hide_jointly_unknown_below(self):
        shape = (8, 10)
        foreground = TransferDrawing(np.full((*shape, 3), 20), np.broadcast_to([0, 0, 1], (*shape, 3)))
        frame = TransferSceneRenderer(shape, fixed(), [layer('foreground', foreground)]).render(
            .2, require_complete=False)
        self.assertFalse(frame.known.any())

    def test_one_pixel_opaque_line_survives_fractional_rasterization(self):
        shape = (16, 24)
        p = np.zeros((*shape, 3), np.float32)
        q = np.ones(shape, np.float32)
        p[3:13, 12] = [70, 120, 190]
        q[3:13, 12] = 0
        base = np.full((*shape, 3), 20, np.float32)
        renderer = TransferSceneRenderer(shape, fixed(), [
            layer('bg', TransferDrawing(base, np.zeros(shape))),
            layer('ink', TransferDrawing(p, q, outside_known=True), fixed(similarity(xy=(.5, 0))))])
        frame = renderer.render(.2)
        expected = base.copy()
        expected[3:13, 12:14] = [45, 70, 105]
        np.testing.assert_array_equal(frame.image, expected)
        self.assertTrue(frame.known.all())

    def test_source_saturation_with_transmission_is_not_an_identified_offset(self):
        shape = (4, 6)
        image = np.full((*shape, 3), 255, np.float32)
        background = np.full_like(image, 250)
        support = np.ones(shape, bool)
        drawing, report = extract_transfer(image, np.ones(shape), background, support, support)
        self.assertFalse(drawing.known.any())
        # Multiple positive emissions produce these exact same clipped source
        # observations, but disagree after moving over a darker background.
        np.testing.assert_array_equal(np.clip(background + 10, 0, 255), image)
        np.testing.assert_array_equal(np.clip(background + 30, 0, 255), image)
        self.assertEqual(report['unknown_pixels'], 24)
        opaque, _ = extract_transfer(image, np.zeros(shape), background, support, support)
        self.assertTrue(opaque.known.all())

    def test_extraction_opaque_pixels_ignore_unknown_background_placeholder(self):
        shape = (5, 7)
        image = np.full((*shape, 3), 87, np.float32)
        unknown, valid = np.zeros(shape, bool), np.ones(shape, bool)
        for placeholder in (0, 255):
            drawing, _ = extract_transfer(image, np.zeros(shape), np.full_like(image, placeholder), unknown, valid)
            np.testing.assert_array_equal(drawing.offset, image)
            self.assertTrue(drawing.known.all())

    def test_numeric_domains_and_boolean_known_support_are_enforced(self):
        p, q = np.ones((4, 6, 3)), np.ones((4, 6))
        for pp, qq in [(p * -1, q), (p * 256, q), (p * np.nan, q), (p, q * 1.001), (p, q * np.inf)]:
            with self.assertRaises(ValueError):
                TransferDrawing(pp, qq)
        with self.assertRaises(ValueError):
            TransferDrawing(p, q, known=np.ones((4, 6), np.uint8))
        with self.assertRaises(ValueError):
            TransferDrawing(p, q, outside_known=1)


if __name__ == '__main__':
    unittest.main()
