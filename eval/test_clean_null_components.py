import unittest
from types import SimpleNamespace

import numpy as np

from cadence.clean_null_components import fit_clean_null_components
from cadence.inverse_drawing import CompositeObservation


def sources(shape, count=3, *, shift=(1, 1), screen_shape=None, identity='a',
            background_at=None, image_at=None, visibility_at=None):
    screen_shape = tuple(n+2 for n in shape) if screen_shape is None else screen_shape
    result = []
    for index in range(count):
        background = np.full((*screen_shape, 3), 128, np.float32)
        if background_at is not None:
            background_at(index, background)
        image = background.copy()
        if image_at is not None:
            image_at(index, image)
        visible = np.ones(screen_shape, bool)
        if visibility_at is not None:
            visibility_at(index, visible)
        matrix = np.eye(3)
        matrix[:2, 2] = shift
        result.append(CompositeObservation(index, identity, index/24,
            image, background, matrix, visible))
    return result


def fit(observations, shape, **kwargs):
    values = dict(existing_supported=np.zeros(shape, bool),
        existing_alpha=np.zeros(shape, np.float32),
        existing_premultiplied=np.zeros((*shape, 3), np.float32),
        zero_noise_confirmed=True, zero_noise_provenance='independent synthetic clean declaration')
    values.update(kwargs)
    return fit_clean_null_components(observations, shape, **values)


class CleanNullComponentTests(unittest.TestCase):
    def test_excited_seed_extends_constant_background_component_without_changing_inputs(self):
        shape = (3, 5)
        observations = sources(shape, background_at=lambda t, b: b.__setitem__((1, 1), 128+4*t))
        supported = np.zeros(shape, bool)
        supported[0, 0] = True
        alpha, p = np.zeros(shape, np.float32), np.zeros((*shape, 3), np.float32)
        before = (supported.tobytes(), alpha.tobytes(), p.tobytes())
        result = fit(observations, shape, existing_supported=supported,
                     existing_alpha=alpha, existing_premultiplied=p)
        np.testing.assert_array_equal(result.proposal, ~supported)
        self.assertEqual(before, (supported.tobytes(), alpha.tobytes(), p.tobytes()))
        self.assertEqual(result.report['propagated_shape_prior_proposals'], 14)
        self.assertFalse(result.report['existing_supported_proposed'])
        self.assertFalse(result.report['renderer_support_modified'])
        self.assertIn('NOT inferred or proven transparency', result.report['semantics'])
        self.assertEqual(result.report['component_count'], 1)

    def test_constant_null_component_without_seed_remains_unproposed(self):
        result = fit(sources((3, 4)), (3, 4))
        self.assertTrue(result.to_arrays()['eligible'].all())
        self.assertFalse(result.proposal.any())
        self.assertEqual(result.report['seeded_component_count'], 0)

    def test_declared_exterior_needs_repeated_visible_null_contacts(self):
        shape = (3, 4)
        result = fit(sources(shape), shape, outside_known=True)
        self.assertTrue(result.proposal.all())
        self.assertFalse(result.to_arrays()['seed_exterior'][1, 1])
        self.assertEqual(result.to_arrays()['exterior_joint_count'][0, 0], 3)
        # A corner has two exterior neighbors but contributes one source view.
        self.assertEqual(result.to_arrays()['exterior_joint_count'].max(), 3)
        blocked = fit(sources(shape, image_at=lambda t, im: im.__setitem__((slice(None), 0), 64)),
                      shape, outside_known=True)
        self.assertFalse(blocked.to_arrays()['seed_exterior'][1, 0])
        self.assertTrue(blocked.proposal.all())

    def test_offscreen_image_edge_is_not_a_declared_exterior_measurement(self):
        shape = (3, 4)
        cropped = sources(shape, shift=(0, 0), screen_shape=shape)
        result = fit(cropped, shape, outside_known=True)
        self.assertFalse(result.to_arrays()['seed_exterior'].any())
        self.assertFalse(result.proposal.any())
        revealed = sources(shape)
        self.assertTrue(fit(revealed, shape, outside_known=True).proposal.all())

    def test_temporal_offscreen_entry_needs_two_distinct_later_exterior_contacts(self):
        shape = (3, 4)
        observations = sources(shape, 4)
        mixed = []
        for index, value in enumerate(observations):
            raw = vars(value).copy()
            raw['local_to_screen'] = value.local_to_screen.copy()
            if index < 2:
                raw['local_to_screen'][:2, 2] = [-10, -10]
            mixed.append(CompositeObservation(**raw))
        one_reveal = fit(mixed[:3], shape, outside_known=True)
        self.assertFalse(one_reveal.proposal.any())
        self.assertEqual(one_reveal.to_arrays()['observation_count'].max(), 1)
        self.assertEqual(one_reveal.to_arrays()['exterior_joint_count'].max(), 1)
        two_reveals = fit(mixed, shape, outside_known=True)
        self.assertTrue(two_reveals.proposal.all())
        self.assertTrue((two_reveals.to_arrays()['observation_count'] == 2).all())
        self.assertEqual(two_reveals.to_arrays()['exterior_joint_count'].max(), 2)
        self.assertEqual(two_reveals.report['source_ids'], [0, 1, 2, 3])

        # Existing repeated visible interior evidence still cannot manufacture
        # a second exterior contact from the first later boundary reveal.
        large, screen = (5, 6), (3, 4)
        mixed = sources(large, 5, shift=(-1, -1), screen_shape=screen)
        for index in (3, 4):
            raw = vars(mixed[index]).copy()
            raw['local_to_screen'] = mixed[index].local_to_screen.copy()
            raw['local_to_screen'][:2, 2] = [1, 1]
            mixed[index] = CompositeObservation(**raw)
        one_contact = fit(mixed[:4], large, outside_known=True)
        self.assertTrue((one_contact.to_arrays()['observation_count'] >= 2).any())
        self.assertEqual(one_contact.to_arrays()['exterior_joint_count'].max(), 1)
        self.assertFalse(one_contact.proposal.any())
        two_contacts = fit(mixed, large, outside_known=True)
        self.assertTrue(two_contacts.proposal.any())
        np.testing.assert_array_equal(two_contacts.proposal, two_contacts.to_arrays()['eligible'])
        self.assertFalse(two_contacts.proposal[-1, -1])

    def test_opaque_outline_keeps_unseeded_enclosed_hole_unsupported(self):
        shape = (7, 7)
        def outline(t, image):
            image[3:6, 3] = 64
            image[3:6, 5] = 64
            image[3, 3:6] = 64
            image[5, 3:6] = 64
        result = fit(sources(shape, image_at=outline), shape, outside_known=True)
        self.assertTrue(result.proposal[0, 0])
        self.assertFalse(result.proposal[3, 3])
        self.assertFalse(result.proposal[2:5, 2].any())
        self.assertEqual(result.report['component_count'], 2)
        self.assertEqual(result.report['seeded_component_count'], 1)

    def test_enclosed_hole_can_use_its_own_excited_null_seed(self):
        shape = (5, 5)
        def outline(t, image):
            image[2:5, 2] = 64
            image[2:5, 4] = 64
            image[2, 2:5] = 64
            image[4, 2:5] = 64
        result = fit(sources(shape, image_at=outline,
            background_at=lambda t, b: b.__setitem__((3, 3), 128+4*t)), shape, outside_known=True)
        self.assertTrue(result.proposal[2, 2])
        self.assertTrue(result.to_arrays()['seed_excitation'][2, 2])

    def test_single_pixel_null_bridge_connects_but_nonnull_bridge_breaks(self):
        shape = (3, 5)
        visible = np.array([[1, 1, 0, 1, 1], [1, 1, 1, 1, 1], [1, 1, 0, 1, 1]], bool)
        def visibility(t, screen):
            screen[:] = False
            screen[1:4, 1:6] = visible
        kwargs = dict(visibility_at=visibility,
            background_at=lambda t, b: b.__setitem__((1, 1), 128+4*t))
        connected = fit(sources(shape, **kwargs), shape)
        self.assertTrue(connected.proposal[1, 4])
        self.assertTrue(connected.proposal[1, 2])
        broken = fit(sources(shape, image_at=lambda t, im: im.__setitem__((2, 3), 64), **kwargs), shape)
        self.assertFalse(broken.proposal[:, 3:].any())
        self.assertFalse(broken.proposal[1, 2])
        self.assertTrue(broken.proposal[1, 1])

    def test_camouflage_counterexample_really_is_falsely_promoted_by_shape_prior(self):
        shape = (3, 3)
        result = fit(sources(shape), shape, outside_known=True)
        # Opaque foreground P=128,a=1 and transparency produce identical
        # original I=B=128. A seeded null component cannot distinguish them.
        self.assertTrue(result.proposal[1, 1])
        query_background = 64.
        proposed = query_background
        opaque_truth = 128.
        self.assertEqual(abs(proposed-opaque_truth), 64.)
        self.assertTrue(result.report['camouflage_false_promotion_possible'])
        self.assertFalse(result.report['pointwise_identifiability_or_pixel_perfect_guarantee'])

    def test_existing_supported_nontransparent_camouflage_is_a_barrier(self):
        shape = (1, 5)
        observations = sources(shape, background_at=lambda t, b: b.__setitem__((1, 1), 128+4*t))
        supported, alpha = np.zeros(shape, bool), np.zeros(shape, np.float32)
        p = np.zeros((*shape, 3), np.float32)
        supported[0, 2], alpha[0, 2], p[0, 2] = True, 1, 128
        result = fit(observations, shape, existing_supported=supported,
                     existing_alpha=alpha, existing_premultiplied=p)
        np.testing.assert_array_equal(result.proposal, [[True, True, False, False, False]])
        self.assertEqual(result.report['protected_nontransparent_exact_null_pixels'], 1)
        alpha[0, 2] = 0
        result = fit(observations, shape, existing_supported=supported,
                     existing_alpha=alpha, existing_premultiplied=p)
        self.assertFalse(result.proposal[0, 4])

    def test_joint_visibility_not_separate_view_counts_controls_connectivity(self):
        shape = (1, 2)
        def visibility(t, screen):
            screen[:] = False
            screen[1, 1 if t < 2 else 2] = True
        observations = sources(shape, 4, visibility_at=visibility,
            background_at=lambda t, b: b.__setitem__((1, 1), 128+4*t))
        result = fit(observations, shape)
        np.testing.assert_array_equal(result.to_arrays()['observation_count'], [[2, 2]])
        np.testing.assert_array_equal(result.proposal, [[True, False]])
        self.assertFalse(result.to_arrays()['horizontal_used'].any())

    def test_covered_rgb_changes_do_not_enter_evidence(self):
        shape = (2, 3)
        def hidden(t, screen):
            screen[1, 2] = False
        original = sources(shape, visibility_at=hidden)
        changed = sources(shape, visibility_at=hidden,
            image_at=lambda t, im: im.__setitem__((1, 2), 17+t))
        a, b = (fit(value, shape, outside_known=True) for value in (original, changed))
        for name, value in a.to_arrays().items():
            self.assertEqual(value.tobytes(), b.to_arrays()[name].tobytes(), name)
        self.assertNotEqual(a.report['source_fingerprints'], b.report['source_fingerprints'])
        self.assertFalse(a.proposal[0, 1])

    def test_one_nonnull_float32_ulp_blocks_a_node_without_noise_tolerance(self):
        shape = (1, 3)
        observations = sources(shape, image_at=lambda t, im: im.__setitem__(
            (1, 2), np.nextafter(np.float32(128), np.float32(129))) if t == 1 else None)
        result = fit(observations, shape, outside_known=True)
        self.assertFalse(result.proposal[0, 1])
        self.assertEqual(result.to_arrays()['exact_null_count'][0, 1], 2)
        self.assertEqual(result.to_arrays()['observation_count'][0, 1], 3)

    def test_grain_or_unconfirmed_clean_never_proposes_even_exact_null_sources(self):
        result = fit(sources((2, 3)), (2, 3), outside_known=True,
                     zero_noise_confirmed=False, zero_noise_provenance=None)
        self.assertFalse(result.proposal.any())
        self.assertFalse(result.to_arrays()['observation_count'].any())
        self.assertEqual(result.report['source_ids'], [0, 1, 2])
        self.assertFalse(result.report['grain_enabled'])

    def test_single_original_cannot_make_nodes_or_exterior_contact_repeats(self):
        result = fit(sources((2, 3), 1), (2, 3), outside_known=True)
        self.assertFalse(result.proposal.any())
        self.assertEqual(result.to_arrays()['exterior_joint_count'].max(), 1)

    def test_redraw_ids_cannot_share_a_seed_or_source_collection(self):
        shape = (1, 3)
        a = sources(shape, identity='a', background_at=lambda t, b: b.__setitem__((1, 1), 128+4*t))
        b = sources(shape, identity='b')
        self.assertTrue(fit(a, shape).proposal.all())
        self.assertFalse(fit(b, shape).proposal.any())
        with self.assertRaisesRegex(ValueError, 'one artwork'):
            fit([a[0], b[1]], shape)

    def test_source_wrapper_normalizes_identically_and_result_arrays_are_immutable(self):
        shape = (2, 3)
        observations = sources(shape)
        wrappers = [SimpleNamespace(**vars(value)) for value in observations]
        a, b = (fit(value, shape, outside_known=True) for value in (observations, wrappers))
        self.assertEqual(a.report, b.report)
        for name, value in a.to_arrays().items():
            self.assertEqual(value.tobytes(), b.to_arrays()[name].tobytes())
            with self.assertRaises(ValueError):
                value.setflags(write=True)
        report = a.report
        report['proposal_pixels'] = -1
        self.assertEqual(a.report['proposal_pixels'], 6)

    def test_signed_zero_background_difference_is_not_physical_excitation(self):
        def zeros(t, image):
            image[:] = np.float32(-0.) if t == 1 else np.float32(0.)
        result = fit(sources((1, 2), background_at=zeros), (1, 2))
        self.assertTrue(result.to_arrays()['eligible'].all())
        self.assertFalse(result.to_arrays()['background_varied'].any())
        self.assertFalse(result.proposal.any())

    def test_invalid_settings_labels_geometry_and_original_order_fail_closed(self):
        shape = (2, 3)
        observations = sources(shape)
        for kwargs in ({'minimum_views': 1}, {'maximum_pixels': 1}, {'maximum_sources': 2},
                       {'zero_noise_confirmed': 1}, {'outside_known': 1},
                       {'zero_noise_provenance': None}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                fit(observations, shape, **kwargs)
        for value in ([], [observations[0], observations[0]], observations[::-1]):
            with self.assertRaises(ValueError):
                fit(value, shape)
        raw = vars(observations[0]).copy()
        raw['local_to_screen'] = raw['local_to_screen'].copy()
        raw['local_to_screen'][0, 2] = .5
        with self.assertRaisesRegex(ValueError, 'whole-pixel'):
            fit([SimpleNamespace(**raw)], shape)
        raw = vars(observations[0]).copy()
        raw['known_transparent'] = np.ones(observations[0].unoccluded.shape, bool)
        with self.assertRaisesRegex(ValueError, 'unlabelled'):
            fit([SimpleNamespace(**raw)], shape)
        with self.assertRaisesRegex(ValueError, 'float32'):
            fit(observations, shape, existing_alpha=np.zeros(shape, np.float64))
        bad = np.zeros((*shape, 3), np.float32)
        bad[0, 0, 0] = np.inf
        with self.assertRaisesRegex(ValueError, 'finite'):
            fit(observations, shape, existing_premultiplied=bad)


if __name__ == '__main__':
    unittest.main()
