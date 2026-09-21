"""Synthetic controls for the source-mean overlay.

Everything here is built in-test: a small screen, a small canvas, integer
translations, coloured backgrounds, additive grain, a static occluder and an
offscreen excursion. No fixture, no case file and no accepted run is read.

The overlay owns no arithmetic, so these controls are about WHERE it writes:
that an accepted pixel is never touched, that neither side may be missing,
that an unadmitted context stays unknown, and that the refusal masks partition
the frame instead of overlapping.
"""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cadence.contextual_composite import observation_fingerprint
from cadence.fable_grain_overlay import (REFUSALS, admitted_mask, filled_key_masses, group_keys,
    overlay_frame)
from cadence.inverse_drawing import CompositeObservation
from cadence.observed_context_means import collect_observed_context_means

SCREEN = (12, 14)
LOCAL = (4, 5)


def _matrix(dx, dy):
    matrix = np.eye(3)
    matrix[:2, 2] = [dx, dy]
    return matrix


def _observation(source_id, dx, dy, image, background, unoccluded):
    return CompositeObservation(source_id=source_id, drawing_id='a', time=source_id/24.,
        image=image, background=background, local_to_screen=_matrix(dx, dy),
        unoccluded=unoccluded)


def _art(shape=LOCAL, base=60.):
    """A fixed drawing: opaque middle, transparent border, so P and alpha vary."""
    alpha = np.zeros(shape, np.float32)
    alpha[1:-1, 1:-1] = 1.
    alpha[1, 1] = .5
    premultiplied = np.zeros((*shape, 3), np.float32)
    premultiplied[..., 0] = base*alpha
    premultiplied[..., 1] = (base+20)*alpha
    premultiplied[..., 2] = (base+40)*alpha
    return premultiplied, alpha


def _composite(premultiplied, alpha, background, dx, dy, grain=None):
    """Place the drawing over the background at an integer translation."""
    image = background.astype(np.float32).copy()
    h, w = alpha.shape
    sh, sw = background.shape[:2]
    x0, x1 = max(0, -dx), min(w, sw-dx)
    y0, y1 = max(0, -dy), min(h, sh-dy)
    if x0 < x1 and y0 < y1:
        local = np.s_[y0:y1, x0:x1]
        screen = np.s_[y0+dy:y1+dy, x0+dx:x1+dx]
        image[screen] = (premultiplied[local]
            + (1.-alpha[local])[..., None]*background[screen].astype(np.float32))
    if grain is not None:
        image = image+grain
    return np.clip(image, 0, 255).astype(np.float32)


def _blocks(colours=True):
    """A blocky background, which is what makes a same-context match possible.

    A smooth gradient gives every screen pixel its own value, so a canonical
    texel only ever matches a placement identical to its own and the interior
    mean path is never exercised at all. Flat regions with a few edges are both
    closer to real artwork and the only way these controls test the thing they
    claim to.
    """
    background = np.zeros((*SCREEN, 3), np.float32)
    if not colours:
        background[:] = 40.
        return background
    palette = ((30., 60., 90.), (200., 40., 70.), (80., 180., 50.), (120., 120., 220.))
    for row in range(SCREEN[0]):
        for column in range(SCREEN[1]):
            background[row, column] = palette[((row//5)*2+(column//7)) % len(palette)]
    return background


class Scene:
    """A moving drawing over a coloured background, optionally grained."""

    def __init__(self, *, step=(2, 1), sources=6, grain=False, occluder=None, colours=True,
                 outside_known=True, seed=5):
        rng = np.random.default_rng(seed)
        self.premultiplied, self.alpha = _art()
        self.background = _blocks(colours)
        self.unoccluded = np.ones(SCREEN, bool)
        if occluder is not None:
            self.unoccluded[occluder] = False
        self.translations = [(step[0]*index, step[1]*index) for index in range(sources)]
        self.observations = []
        for index, (dx, dy) in enumerate(self.translations):
            noise = (rng.normal(0, 1.7, (*SCREEN, 3)).astype(np.float32) if grain else None)
            image = _composite(self.premultiplied, self.alpha, self.background, dx, dy, noise)
            self.observations.append(_observation(index, dx, dy, image, self.background,
                self.unoccluded))
        self.means = collect_observed_context_means(self.observations, LOCAL, drawing_id='a',
            expected_fingerprints={index: observation_fingerprint(obs)
                for index, obs in enumerate(self.observations)},
            outside_known=outside_known, outside_provenance='synthetic control')

    def pair(self, held, translation):
        return self.means.compose_pair(self.observations[held], self.background, translation,
            unoccluded=self.unoccluded)

    def all_keys(self, held, translation):
        pair = self.pair(held, translation)
        keys = group_keys(pair.query, pair.held)[pair.available]
        return {(int(row[0]), int(row[1]), bool(row[2]), bool(row[3]))
            for row in np.unique(keys, axis=0)}


class OverlayTests(unittest.TestCase):
    def setUp(self):
        self.scene = Scene()
        self.translation = (3, 1)
        self.held = 1
        self.admitted = self.scene.all_keys(self.held, self.translation)
        self.none = np.zeros(SCREEN, bool)

    def _overlay(self, **kwargs):
        arguments = dict(unoccluded=self.scene.unoccluded, supported=self.none,
            admitted=self.admitted)
        arguments.update(kwargs)
        return overlay_frame(self.scene.means, self.scene.observations[self.held],
            self.scene.background, self.translation, **arguments)

    def test_it_fills_where_both_sides_are_available_and_admitted(self):
        frame = self._overlay()
        self.assertTrue(frame.filled.any())
        pair = self.scene.pair(self.held, self.translation)
        self.assertTrue(np.array_equal(frame.filled, pair.available))
        self.assertTrue(np.array_equal(frame.image[frame.filled], pair.image[frame.filled]))

    def test_an_accepted_pixel_is_never_overwritten(self):
        supported = np.zeros(SCREEN, bool)
        supported[4:8, 5:9] = True
        frame = self._overlay(supported=supported)
        self.assertFalse((frame.filled & supported).any())
        self.assertTrue(np.array_equal(frame.support, supported | frame.filled))
        self.assertEqual(frame.counts['already_supported'], int(supported.sum()))
        # The image it would write there is left at zero, never a guess.
        self.assertEqual(float(np.abs(frame.image[supported]).max()), 0.)

    def test_an_empty_admitted_set_fills_nothing(self):
        frame = self._overlay(admitted=frozenset())
        self.assertFalse(frame.filled.any())
        self.assertEqual(frame.counts['filled'], 0)
        self.assertGreater(frame.counts['not_admitted'], 0)

    def test_dropping_one_key_removes_exactly_its_pixels(self):
        full = self._overlay()
        pair = self.scene.pair(self.held, self.translation)
        keys = group_keys(pair.query, pair.held)
        masses = filled_key_masses(full)
        victim = max(masses, key=masses.get)
        reduced = self._overlay(admitted=self.admitted-{victim})
        removed = full.filled & ~reduced.filled
        self.assertEqual(int(removed.sum()), masses[victim])
        for row in keys[removed]:
            self.assertEqual((int(row[0]), int(row[1]), bool(row[2]), bool(row[3])), victim)

    def test_refusals_partition_everything_not_filled(self):
        supported = np.zeros(SCREEN, bool)
        supported[0:3, 0:3] = True
        frame = self._overlay(supported=supported, admitted=frozenset(list(self.admitted)[:1]))
        union = np.zeros(SCREEN, bool)
        for name, mask in frame.refusals.items():
            self.assertFalse((union & mask).any(), name)
            union |= mask
        self.assertTrue(np.array_equal(union, ~frame.filled))
        self.assertEqual(int(union.sum())+int(frame.filled.sum()), frame.filled.size)

    def test_every_refusal_name_is_reported(self):
        frame = self._overlay()
        for name in REFUSALS:
            self.assertIn(name, frame.refusals)

    def test_shapes_and_dtypes_are_checked(self):
        for key, value in (('supported', np.zeros(SCREEN)), ('supported', np.zeros((3, 3), bool)),
                ('unoccluded', np.zeros(SCREEN)), ('eligible', np.zeros((2, 2), bool))):
            with self.assertRaises(ValueError, msg=key):
                self._overlay(**{key: value})


class BothSidesTests(unittest.TestCase):
    """There is no one-sided fill, in either direction."""

    def setUp(self):
        self.scene = Scene(outside_known=False)
        self.translation = (3, 1)
        self.held = 1

    def test_a_query_without_context_is_refused_rather_than_substituted(self):
        # A background nothing observed leaves the query side with no mean.
        strange = self.scene.background+np.float32(7.)
        pair = self.scene.means.compose_pair(self.scene.observations[self.held], strange,
            self.translation, unoccluded=self.scene.unoccluded)
        self.assertFalse(pair.query.available.any())
        frame = overlay_frame(self.scene.means, self.scene.observations[self.held], strange,
            self.translation, unoccluded=self.scene.unoccluded,
            supported=np.zeros(SCREEN, bool), admitted=frozenset({(0, 0, False, False)}))
        self.assertFalse(frame.filled.any())
        self.assertGreater(frame.counts['query_unavailable'], 0)

    def test_an_offscreen_canvas_leaves_the_frame_unknown(self):
        frame = overlay_frame(self.scene.means, self.scene.observations[self.held],
            self.scene.background, (99, 99), unoccluded=self.scene.unoccluded,
            supported=np.zeros(SCREEN, bool),
            admitted=self.scene.all_keys(self.held, (99, 99)) or frozenset())
        self.assertFalse(frame.filled.any())


class OccluderTests(unittest.TestCase):
    def test_occluded_pixels_are_never_filled_and_are_counted(self):
        scene = Scene(occluder=np.s_[5:8, 6:10])
        frame = overlay_frame(scene.means, scene.observations[1], scene.background, (3, 1),
            unoccluded=scene.unoccluded, supported=np.zeros(SCREEN, bool),
            admitted=scene.all_keys(1, (3, 1)))
        self.assertFalse((frame.filled & ~scene.unoccluded).any())
        self.assertEqual(frame.counts['occluded'], int((~scene.unoccluded).sum()))


class GrainTests(unittest.TestCase):
    """Under grain the estimate is a mean, so the overlay must still be exact
    about WHERE it writes even though WHAT it writes is approximate."""

    def setUp(self):
        self.scene = Scene(grain=True)
        self.translation = (3, 1)
        self.held = 2

    def test_grain_does_not_change_which_pixels_are_eligible(self):
        clean = Scene(grain=False)
        grained = self.scene
        for scene in (clean, grained):
            frame = overlay_frame(scene.means, scene.observations[self.held], scene.background,
                self.translation, unoccluded=scene.unoccluded, supported=np.zeros(SCREEN, bool),
                admitted=scene.all_keys(self.held, self.translation))
            scene.filled = frame.filled
        self.assertTrue(np.array_equal(clean.filled, grained.filled))

    def test_the_written_values_are_the_estimator_and_stay_in_range(self):
        pair = self.scene.pair(self.held, self.translation)
        frame = overlay_frame(self.scene.means, self.scene.observations[self.held],
            self.scene.background, self.translation, unoccluded=self.scene.unoccluded,
            supported=np.zeros(SCREEN, bool),
            admitted=self.scene.all_keys(self.held, self.translation))
        self.assertTrue(np.array_equal(frame.image[frame.filled], pair.image[frame.filled]))
        self.assertGreaterEqual(float(frame.image.min()), 0.)
        self.assertLessEqual(float(frame.image.max()), 255.)

    def test_a_held_frame_at_its_own_placement_preserves_the_original(self):
        held = 3
        translation = self.scene.translations[held]
        frame = overlay_frame(self.scene.means, self.scene.observations[held],
            self.scene.background, translation, unoccluded=self.scene.unoccluded,
            supported=np.zeros(SCREEN, bool), admitted=self.scene.all_keys(held, translation))
        preserved = frame.original_preserved
        self.assertTrue(preserved.any())
        self.assertTrue(np.array_equal(frame.image[preserved],
            self.scene.observations[held].image[preserved]))


class KeyTests(unittest.TestCase):
    def setUp(self):
        self.scene = Scene()
        self.translation = (3, 1)
        self.pair = self.scene.pair(1, self.translation)

    def test_an_exterior_side_carries_no_source_bits_in_its_key(self):
        keys = group_keys(self.pair.query, self.pair.held)
        exterior = self.pair.query.exterior
        self.assertTrue(exterior.any())
        self.assertEqual(int(keys[..., 0][exterior].max()), 0)
        self.assertTrue((keys[..., 2][exterior] == 1).all())

    def test_admitted_mask_only_looks_inside_the_candidate_region(self):
        everywhere = admitted_mask(self.pair.query, self.pair.held,
            self.scene.all_keys(1, self.translation))
        region = np.zeros(SCREEN, bool)
        region[2:5, 2:5] = True
        narrowed = admitted_mask(self.pair.query, self.pair.held,
            self.scene.all_keys(1, self.translation), within=region)
        self.assertTrue(np.array_equal(narrowed, everywhere & region))

    def test_masses_sum_to_the_filled_count(self):
        frame = overlay_frame(self.scene.means, self.scene.observations[1], self.scene.background,
            self.translation, unoccluded=self.scene.unoccluded, supported=np.zeros(SCREEN, bool),
            admitted=self.scene.all_keys(1, self.translation))
        self.assertEqual(sum(filled_key_masses(frame).values()), int(frame.filled.sum()))
        self.assertEqual(filled_key_masses(overlay_frame(self.scene.means,
            self.scene.observations[1], self.scene.background, self.translation,
            unoccluded=self.scene.unoccluded, supported=np.ones(SCREEN, bool),
            admitted=self.scene.all_keys(1, self.translation))), {})


class HeldSideRefusalTests(unittest.TestCase):
    """A control built specifically to catch a one-sided fill.

    The earlier scenes never separate the two sides: wherever the query has a
    mean the held one does too, so replacing `pair.available` with
    `query.available` passed every test. That is precisely the substitution the
    estimator's contract forbids, so this constructs the asymmetry directly.

    The held original is given a background value nothing else observed, and a
    saturated image there. On the held side only that original matches its own
    texel and the match is censored, so the held mean is unavailable. The query
    sits at a different placement over the ordinary background, so its mean is
    available. `compose_pair` leaves `image` at ZERO outside `available`, so a
    one-sided fill does not merely overreach, it writes black.
    """

    def setUp(self):
        premultiplied, alpha = _art()
        background = _blocks()
        unoccluded = np.ones(SCREEN, bool)
        self.background = background
        self.held_index = 2
        observations = []
        for index in range(6):
            dx, dy = 2*index, index
            if index == self.held_index:
                # A background nothing else ever saw, and a saturated image on
                # top of it, so every match on this side is censored.
                held_background = background.copy()
                held_background[3:6, 4:8] = np.float32(251.)
                image = _composite(premultiplied, alpha, held_background, dx, dy)
                image[3:6, 4:8] = np.float32(255.)
                observations.append(_observation(index, dx, dy, image, held_background, unoccluded))
            else:
                image = _composite(premultiplied, alpha, background, dx, dy)
                observations.append(_observation(index, dx, dy, image, background, unoccluded))
        self.observations = observations
        self.unoccluded = unoccluded
        self.means = collect_observed_context_means(observations, LOCAL, drawing_id='a',
            expected_fingerprints={index: observation_fingerprint(obs)
                for index, obs in enumerate(observations)},
            outside_known=False, outside_provenance='synthetic control')
        self.translation = (4, 2)

    def _pair(self):
        return self.means.compose_pair(self.observations[self.held_index], self.background,
            self.translation, unoccluded=self.unoccluded)

    def test_the_two_sides_really_do_disagree_here(self):
        # Without this the control below would prove nothing.
        pair = self._pair()
        only_query = pair.query.available & ~pair.held.available
        self.assertGreater(int(only_query.sum()), 0)

    def test_a_pixel_the_held_side_cannot_supply_is_refused(self):
        pair = self._pair()
        keys = group_keys(pair.query, pair.held)
        admitted = {(int(row[0]), int(row[1]), bool(row[2]), bool(row[3]))
            for row in np.unique(keys.reshape(-1, 4), axis=0)}
        frame = overlay_frame(self.means, self.observations[self.held_index], self.background,
            self.translation, unoccluded=self.unoccluded, supported=np.zeros(SCREEN, bool),
            admitted=admitted)
        only_query = pair.query.available & ~pair.held.available
        self.assertFalse((frame.filled & only_query).any())
        self.assertTrue(np.array_equal(frame.filled, pair.available))
        self.assertGreater(frame.counts['held_unavailable'], 0)

    def test_a_one_sided_fill_would_have_written_black(self):
        # compose_pair leaves image at zero outside `available`, so the failure
        # mode is not a slightly wrong colour but a hole.
        pair = self._pair()
        only_query = pair.query.available & ~pair.held.available
        self.assertEqual(float(np.abs(pair.image[only_query]).max()), 0.)

    def test_a_pixel_the_query_side_cannot_supply_is_refused(self):
        # The mirror of the case above. Without it, filling on the held side
        # alone passes every other control in this file.
        strange = self.background.copy()
        strange[4:7, 5:9] = np.float32(3.)
        pair = self.means.compose_pair(self.observations[self.held_index], strange,
            self.translation, unoccluded=self.unoccluded)
        only_held = pair.held.available & ~pair.query.available
        self.assertGreater(int(only_held.sum()), 0)
        keys = group_keys(pair.query, pair.held)
        admitted = {(int(row[0]), int(row[1]), bool(row[2]), bool(row[3]))
            for row in np.unique(keys.reshape(-1, 4), axis=0)}
        frame = overlay_frame(self.means, self.observations[self.held_index], strange,
            self.translation, unoccluded=self.unoccluded, supported=np.zeros(SCREEN, bool),
            admitted=admitted)
        self.assertFalse((frame.filled & only_held).any())
        self.assertTrue(np.array_equal(frame.filled, pair.available))
        self.assertGreater(frame.counts['query_unavailable'], 0)
        self.assertEqual(float(np.abs(pair.image[only_held]).max()), 0.)


class EligibleMaskTests(unittest.TestCase):
    """The `eligible` narrowing had no control at all.

    Replacing `candidate &= eligible` with a no-op passed every other test in
    this file, because none of them ever passed a restrictive mask. A parameter
    that nothing exercises is a parameter that does nothing.
    """

    def setUp(self):
        self.scene = Scene()
        self.translation = (3, 1)
        self.held = 1
        self.admitted = self.scene.all_keys(self.held, self.translation)

    def _overlay(self, eligible=None):
        return overlay_frame(self.scene.means, self.scene.observations[self.held],
            self.scene.background, self.translation, unoccluded=self.scene.unoccluded,
            supported=np.zeros(SCREEN, bool), admitted=self.admitted, eligible=eligible)

    def test_a_restrictive_mask_narrows_the_fill_to_itself(self):
        everything = self._overlay()
        region = np.zeros(SCREEN, bool)
        region[3:8, 4:10] = True
        narrowed = self._overlay(eligible=region)
        self.assertTrue(narrowed.filled.any())
        self.assertFalse((narrowed.filled & ~region).any())
        self.assertTrue(np.array_equal(narrowed.filled, everything.filled & region))
        # Strictly fewer, or the control proves nothing about the narrowing.
        self.assertLess(int(narrowed.filled.sum()), int(everything.filled.sum()))

    def test_the_support_and_image_follow_the_narrowed_fill(self):
        region = np.zeros(SCREEN, bool)
        region[3:8, 4:10] = True
        frame = self._overlay(eligible=region)
        self.assertTrue(np.array_equal(frame.support, frame.filled))
        self.assertEqual(float(np.abs(frame.image[~frame.filled]).max()), 0.)
        pair = self.scene.pair(self.held, self.translation)
        self.assertTrue(np.array_equal(frame.image[frame.filled], pair.image[frame.filled]))

    def test_the_refusal_partition_still_covers_the_whole_frame(self):
        region = np.zeros(SCREEN, bool)
        region[3:8, 4:10] = True
        frame = self._overlay(eligible=region)
        self.assertIn('ineligible', frame.refusals)
        union = np.zeros(SCREEN, bool)
        for name, mask in frame.refusals.items():
            self.assertFalse((union & mask).any(), name)
            union |= mask
        self.assertTrue(np.array_equal(union, ~frame.filled))
        self.assertGreater(frame.counts['ineligible'], 0)

    def test_an_empty_mask_fills_nothing_and_a_full_mask_changes_nothing(self):
        self.assertFalse(self._overlay(eligible=np.zeros(SCREEN, bool)).filled.any())
        self.assertTrue(np.array_equal(self._overlay(eligible=np.ones(SCREEN, bool)).filled,
            self._overlay().filled))


if __name__ == '__main__':
    unittest.main()
