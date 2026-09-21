"""Small independent arithmetic/selection controls; no native data replay."""
from dataclasses import FrozenInstanceError, replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from cadence.contextual_composite import observation_fingerprint
from cadence.inverse_drawing import _readonly
from cadence.original_gls_ablation import OriginalGLSAblation
from eval.test_accepted_context_stream import prepare_control, resources
from eval.test_composite_identity_audit import controlled_pairs
from eval.test_original_gls_ablation import drawing, packet
from eval.test_original_gls_ablation_audit import stage_control
from probes.accepted_context_stream import AcceptedContextFrame
from probes.audit_occupancy_graph import array_sha
from probes import original_gls_ablation_audit as audit
from probes import original_gls_ablation_review_math as review_math


def scalar_expected(drawings, exterior, value):
    view, source = value.accepted, value.source
    result, selected = view.image.copy(), np.zeros(view.supported.shape, bool)
    if view.output_index % 5 == 0:
        return source.image.copy(), selected
    fields = drawings[view.drawing_id]

    def predict(y, x, position, background):
        lx, ly = x-int(position[0]), y-int(position[1])
        b = background[y, x].copy()
        known = exterior[view.drawing_id]
        if 0 <= ly < fields['alpha'].shape[0] and 0 <= lx < fields['alpha'].shape[1]:
            transmission = np.float32(1)-fields['alpha'][ly, lx]
            for channel in range(3):
                below = np.float32(transmission*b[channel])
                b[channel] = np.float32(fields['premultiplied'][ly, lx, channel]+below)
            known = bool(fields['supported'][ly, lx])
        return np.float32(0)+np.float32(1)*b, known

    for y, x in np.ndindex(selected.shape):
        q, qknown = predict(y, x, view.position, view.background)
        h, hknown = predict(y, x, source.local_to_screen[:2, 2], source.background)
        selected[y, x] = (view.supported[y, x] and qknown and hknown
            and view.unoccluded[y, x] and source.unoccluded[y, x])
        if selected[y, x]:
            for channel in range(3):
                residual = float(source.image[y, x, channel])-float(h[channel])
                result[y, x, channel] = np.float32(min(255., max(0., float(q[channel])+residual)))
    return result, selected


def referee(value, oracle, *, baseline=None, baseline_supported=None):
    view = value.accepted
    index, sid = view.output_index, view.source_id
    return AcceptedContextFrame(view, value.source.image, _readonly(oracle),
        _readonly(oracle if baseline is None else baseline),
        _readonly(view.supported if baseline_supported is None else baseline_supported),
        _readonly(np.abs(view.image-oracle).max(-1)),
        index == 0 or sid != (index-1)*24//60, value.source.time, index % 5 == 0)


class OriginalGLSReviewMathTests(unittest.TestCase):
    def setUp(self):
        self.drawings = {'a': drawing(), 'b': drawing(20)}
        self.exterior = {'a': True, 'b': False}

    def check(self, value, *, chunks=5):
        expected, selected = scalar_expected(self.drawings, self.exterior, value)
        frame = referee(value, expected)
        core = OriginalGLSAblation(self.drawings, outside_known=self.exterior)(value)
        self.assertEqual(core.image.tobytes(), expected.tobytes())
        leaf = review_math.OriginalGLSReviewMath(self.drawings,
            outside_known=self.exterior, chunk_pixels=chunks)
        result = leaf.review(frame, value, core.image, core.supported,
            np.abs(core.image-frame.oracle).max(-1), applied=core.applied)
        row, proof = result['frame'], result['proof']
        self.assertEqual(row['applied_pixels'], int(selected.sum()))
        self.assertEqual(row['applied_mask_sha256'], array_sha(selected))
        self.assertEqual(proof['expected_image_sha256'], array_sha(expected))
        self.assertEqual(proof['actual_image_sha256'], proof['expected_image_sha256'])
        self.assertEqual(proof['actual_support_sha256'], proof['expected_support_sha256'])
        self.assertEqual(proof['actual_error_sha256'], proof['expected_error_sha256'])
        self.assertEqual(proof['screen_pixels_verified'], 28)
        self.assertTrue(proof['full_selection_verified'])
        self.assertFalse(proof['full_sequence_verified_here'])
        return result

    def test_scalar_pixels_core_and_chunk_boundaries_agree_clean_and_grain(self):
        for noise in (False, True):
            for chunks in (1, 5, 28, 100):
                for art in ('a', 'b'):
                    with self.subTest(noise=noise, chunks=chunks, art=art):
                        self.check(packet(self.drawings, art=art, noise=noise,
                            outside_known=self.exterior[art]), chunks=chunks)

    def test_complete_mask_includes_both_supports_visibility_and_accepted_support(self):
        self.drawings['a']['supported'][0, 1] = False
        value = packet(self.drawings)
        known, qvisible, hvisible = (np.ones((4, 7), bool) for _ in range(3))
        known[0, 0], qvisible[0, 1], hvisible[0, 2] = False, False, False
        source = replace(value.source, unoccluded=hvisible)
        value = replace(value, source=source, source_fingerprint=observation_fingerprint(source),
            accepted=replace(value.accepted, supported=known, unoccluded=qvisible))
        result = self.check(value)
        self.assertEqual(result['frame']['applied_pixels'], 23)

    def test_spawn_offscreen_and_exterior_contract_on_each_endpoint(self):
        for exterior in (False, True):
            self.exterior['a'] = exterior
            for qpos, hpos in (((-1, 0), (-2, 0)), ((20, 0), (1, 1)), ((1, 1), (-20, 0))):
                with self.subTest(exterior=exterior, qpos=qpos, hpos=hpos):
                    self.check(packet(self.drawings, query_position=qpos,
                        source_position=hpos, outside_known=exterior))

    def test_all25_anchors_are_exact_source_bits_without_projection(self):
        for index in range(0, 121, 5):
            value = packet(self.drawings, output_index=index)
            image = value.source.image.copy()
            image[0, 0] = [-0., np.nextafter(np.float32(0), np.float32(1)), 0.]
            source = replace(value.source, image=image)
            value = replace(value, source=source, source_fingerprint=observation_fingerprint(source),
                accepted=replace(value.accepted, image=source.image))
            with self.subTest(index=index), patch.object(review_math, '_project',
                    side_effect=AssertionError('anchor arithmetic used')):
                result = self.check(value)
            self.assertEqual(result['frame']['applied_pixels'], 0)
            self.assertTrue(result['proof']['original_anchor_exact'])
            self.assertFalse(result['proof']['anchor_arithmetic_used'])

    def test_nonanchor_signed_zero_subnormal_and_post_residual_clipping(self):
        fields = self.drawings['a']
        fields['alpha'][:] = fields['premultiplied'][:] = 0
        for extreme in (False, True):
            value = packet(self.drawings)
            background = np.zeros_like(value.source.background)
            image, query = background.copy(), background.copy()
            if extreme:
                background[:] = 100
                image[:] = [255, 0, 50]
                query[:] = [255, 0, 128]
            else:
                background[..., 0] = query[..., 0] = image[..., 0] = -0.
                image[..., 1] = np.nextafter(np.float32(0), np.float32(1))
            source = replace(value.source, image=image, background=background)
            value = replace(value, source=source, source_fingerprint=observation_fingerprint(source),
                accepted=replace(value.accepted, background=query))
            self.check(value)

    def test_float32_residual_cancellation_cannot_replace_float64_order(self):
        self.drawings['a']['alpha'][:] = self.drawings['a']['premultiplied'][:] = 0
        value = packet(self.drawings)
        background = np.full_like(value.source.background, 128)
        image = np.empty_like(background)
        image[:] = np.float32([2**-20, 2**-30, 2**-40])
        source = replace(value.source, image=image, background=background)
        value = replace(value, source=source, source_fingerprint=observation_fingerprint(source),
            accepted=replace(value.accepted, background=background))
        expected, selected = scalar_expected(self.drawings, self.exterior, value)
        np.testing.assert_array_equal(expected, image)
        wrong = np.clip(background+(image-background), 0, 255).astype(np.float32)
        self.assertFalse(np.array_equal(wrong, expected))
        leaf = review_math.OriginalGLSReviewMath(self.drawings, outside_known=self.exterior)
        with self.assertRaisesRegex(ValueError, 'arithmetic'):
            leaf.review(referee(value, expected), value, wrong, value.accepted.supported,
                np.abs(wrong-expected).max(-1), applied=selected)
        self.check(value)

    def test_all_unknown_is_complete_noop_and_anchor_signed_zero_is_protected(self):
        value = packet(self.drawings)
        value = replace(value, accepted=replace(value.accepted, supported=np.zeros((4, 7), bool)))
        result = self.check(value)
        self.assertEqual(result['frame']['applied_pixels'], 0)
        self.assertIsNone(result['frame']['applied_max_error'])
        self.assertIsNone(result['frame']['current_max'])
        self.assertEqual(result['frame']['reference_comparison']['current_unknown'], 28)

        value = packet(self.drawings, output_index=5)
        image = value.source.image.copy()
        image[0, 0, 0] = -0.
        source = replace(value.source, image=image)
        value = replace(value, source=source, source_fingerprint=observation_fingerprint(source),
            accepted=replace(value.accepted, image=source.image))
        leaf = review_math.OriginalGLSReviewMath(self.drawings, outside_known=self.exterior)
        wrong = image.copy()
        wrong[0, 0, 0] = 0.
        with self.assertRaisesRegex(ValueError, 'original-anchor RGB'):
            leaf.review(referee(value, image), value, wrong, value.accepted.supported,
                np.zeros((4, 7), np.float32))

    def test_wrong_selected_protected_support_mask_or_error_is_rejected(self):
        value = packet(self.drawings)
        known = value.accepted.supported.copy()
        known[0, 0] = False
        value = replace(value, accepted=replace(value.accepted, supported=known))
        expected, selected = scalar_expected(self.drawings, self.exterior, value)
        frame = referee(value, expected)
        leaf = review_math.OriginalGLSReviewMath(self.drawings, outside_known=self.exterior, chunk_pixels=5)
        for fault in ('selected', 'protected', 'support', 'mask_missing', 'mask_extra', 'error', 'nan'):
            image, support, mask = expected.copy(), known.copy(), selected.copy()
            error = np.zeros((4, 7), np.float32)
            if fault == 'selected':
                image[-1, -1, 0] = np.nextafter(image[-1, -1, 0], np.float32(255))
            elif fault == 'protected':
                image[0, 0, 0] += 1
            elif fault == 'support':
                support[0, 0] = True
            elif fault == 'mask_missing':
                mask[-1, -1] = False
            elif fault == 'mask_extra':
                mask[0, 0] = True
            elif fault == 'error':
                error[-1, -1] = 1
            else:
                image[-1, -1, 0] = np.nan
            with self.subTest(fault=fault), self.assertRaises(ValueError):
                leaf.review(frame, value, image, support, error, applied=mask)

    def test_referee_changes_quality_counts_not_selection_or_expected_image(self):
        value = packet(self.drawings)
        expected, selected = scalar_expected(self.drawings, self.exterior, value)
        leaf = review_math.OriginalGLSReviewMath(self.drawings, outside_known=self.exterior, chunk_pixels=3)
        results = []
        for offset in (0, 8):
            oracle = expected.copy()
            oracle[0, 0] += offset
            frame = referee(value, oracle)
            results.append(leaf.review(frame, value, expected, value.accepted.supported,
                np.abs(expected-oracle).max(-1), applied=selected))
        self.assertEqual(results[0]['frame']['applied_bad'], 0)
        self.assertEqual(results[1]['frame']['applied_bad'], 1)
        self.assertEqual(results[1]['frame']['baseline_comparison']['common_newly_bad'], 1)
        for field in ('current_sha256', 'applied_mask_sha256', 'applied_pixels'):
            self.assertEqual(results[0]['frame'][field], results[1]['frame'][field])
        for result in results:
            self.assertFalse(result['proof']['target_or_error_used_for_selection'])

    def test_applied_noop_is_not_an_actual_rgb_change(self):
        value = packet(self.drawings)
        expected, _ = scalar_expected(self.drawings, self.exterior, value)
        value = replace(value, accepted=replace(value.accepted, image=expected))
        result = self.check(value)
        self.assertEqual(result['frame']['changed_pixels'], 0)
        self.assertEqual(result['frame']['applied_pixels'], 28)

    def test_wrong_canonical_coefficients_or_support_cannot_certify_output(self):
        value = packet(self.drawings)
        expected, selected = scalar_expected(self.drawings, self.exterior, value)
        frame = referee(value, expected)
        for field in ('premultiplied', 'alpha', 'supported'):
            changed = {art: {name: array.copy() for name, array in fields.items()}
                for art, fields in self.drawings.items()}
            if field == 'supported':
                changed['a'][field][0, 0] = False
            elif field == 'alpha':
                changed['a'][field][0, 0] = .9
            else:
                changed['a'][field][0, 0] += 1
            leaf = review_math.OriginalGLSReviewMath(changed, outside_known=self.exterior)
            with self.subTest(field=field), self.assertRaises(ValueError):
                leaf.review(frame, value, expected, value.accepted.supported,
                    np.zeros((4, 7), np.float32), applied=selected)

    def test_private_snapshots_survive_caller_mutation_and_cannot_be_reopened(self):
        value = packet(self.drawings)
        expected, selected = scalar_expected(self.drawings, self.exterior, value)
        leaf = review_math.OriginalGLSReviewMath(self.drawings, outside_known=self.exterior)
        self.drawings['a']['alpha'][:] = 1
        self.drawings['a']['premultiplied'][:] = 0
        self.exterior['a'] = False
        leaf.review(referee(value, expected), value, expected, value.accepted.supported,
            np.zeros((4, 7), np.float32), applied=selected)
        with self.assertRaises(ValueError):
            leaf.drawings['a']['alpha'].setflags(write=True)
        with self.assertRaises(TypeError):
            leaf.outside_known['a'] = False
        with self.assertRaises(FrozenInstanceError):
            leaf.chunk_pixels = 2

    def test_malformed_canonical_and_chunk_contracts_fail_before_review(self):
        for fault in ('missing', 'alpha_nan', 'p_inf', 'count_negative', 'shape', 'info', 'exterior', 'chunk'):
            drawings = {'a': drawing()}
            outside, chunks = {'a': True}, 3
            if fault == 'missing':
                del drawings['a']['information_ratio']
            elif fault == 'alpha_nan':
                drawings['a']['alpha'][0, 0] = np.nan
            elif fault == 'p_inf':
                drawings['a']['premultiplied'][0, 0, 0] = np.inf
            elif fault == 'count_negative':
                drawings['a']['observation_count'][0, 0] = -1
            elif fault == 'shape':
                drawings['a']['supported'] = np.ones((1, 1), bool)
            elif fault == 'info':
                drawings['a']['information_ratio'][0, 0] = 2
            elif fault == 'exterior':
                outside['a'] = 1
            else:
                chunks = 1048577
            with self.subTest(fault=fault), self.assertRaises(ValueError):
                review_math.OriginalGLSReviewMath(drawings, outside_known=outside, chunk_pixels=chunks)

    def test_wrong_packet_clock_art_fingerprint_or_error_is_rejected(self):
        value = packet(self.drawings)
        expected, selected = scalar_expected(self.drawings, self.exterior, value)
        leaf = review_math.OriginalGLSReviewMath(self.drawings, outside_known=self.exterior)
        frame = referee(value, expected)
        for fault in ('clock', 'art', 'fingerprint', 'detached', 'error', 'position'):
            bad, bad_frame = value, frame
            if fault == 'clock':
                bad = replace(value, accepted=replace(value.accepted, output_index=121))
            elif fault == 'art':
                bad = replace(value, accepted=replace(value.accepted, drawing_id='b'))
            elif fault == 'fingerprint':
                bad = replace(value, source_fingerprint='0'*64)
            elif fault == 'detached':
                bad = replace(value, accepted=replace(value.accepted))
            elif fault == 'error':
                bad_frame = replace(frame, accepted_error=np.zeros((4, 7), np.float32))
            else:
                bad = replace(value, accepted=replace(value.accepted, position=np.array([1.5, 0])))
            if fault != 'detached':
                bad_frame = replace(bad_frame, candidate=bad.accepted)
            with self.subTest(fault=fault), self.assertRaises(ValueError):
                leaf.review(bad_frame, bad, expected, value.accepted.supported,
                    np.zeros((4, 7), np.float32), applied=selected)

    def test_all121_independent_rows_match_actual_evaluator_without_error_map_field(self):
        with TemporaryDirectory() as directory:
            data = resources(Path(directory), clean=False)
            prepared = prepare_control(data)
            stage = stage_control(prepared)
            core = OriginalGLSAblation(stage['drawings'], outside_known=stage['outside_known'])
            leaf = review_math.OriginalGLSReviewMath(stage['drawings'],
                outside_known=stage['outside_known'], chunk_pixels=2)
            pairs = list(controlled_pairs(data))
            output = Path(directory)/'review'
            report = audit.audit_original_gls_case(prepared, iter(pairs), core, stage,
                output, key='entry-grain', corpus_sha256='1'*64, policy={}, video=False)
            self.assertEqual(len(report['frames']), 121)
            for (frame, value), native_row in zip(pairs, report['frames'], strict=True):
                current = core(value)
                with np.load(output/native_row['error_map']['path'], allow_pickle=False) as saved:
                    result = leaf.review(frame, value, current.image, saved['known'], saved['error'], applied=current.applied)
                self.assertEqual(result['frame'], {name: item for name, item in native_row.items() if name != 'error_map'})


if __name__ == '__main__':
    unittest.main()
