"""Post-freeze controls for the limits of pair-only source objectives.

These are analytic constructions, not failures of the current per-texel fit.
Absolute source observations can constrain the gauges left by differences.
No native diagnostic, rendered output, or held-out result selects these cases.
"""
import unittest

import numpy as np

from probes.audit_regression import restore_frame


def _incidence(count, displacements):
    rows = []
    for displacement in displacements:
        for query in range(count-displacement):
            row = np.zeros(count)
            row[query], row[query+displacement] = 1., -1.
            rows.append(row)
    return np.asarray(rows)


def _artwork():
    index = np.arange(10)
    truth = np.column_stack((100.+index, 120.+2*index, 150.-index))
    gauge = np.where(index[:, None] % 2 == 0, 1., -1.)*np.array([4., 2., -3.])
    return truth, gauge


class PairedSourceIdentifiabilityTests(unittest.TestCase):
    def test_even_original_displacements_hide_error_revealed_by_odd_midpoint(self):
        truth, gauge = _artwork()
        fitted = truth+gauge
        self.assertTrue(np.all((fitted > 0) & (fitted < 255)))
        # Each physical model here is opaque: alpha=1 and P=fitted RGB.
        source_edges = _incidence(len(truth), (2, 4, 6, 8))
        np.testing.assert_array_equal(source_edges@fitted, source_edges@truth)
        self.assertEqual(np.linalg.matrix_rank(source_edges), len(truth)-2)

        screen = np.arange(2, len(truth))
        grain = np.broadcast_to([1., -2., 3.], (1, len(screen), 3))
        original = truth[screen][None]+grain
        source_fit = fitted[screen][None]
        original_pair = restore_frame(fitted[screen-2][None], source_fit, original)
        np.testing.assert_array_equal(original_pair, truth[screen-2][None]+grain)

        midpoint = restore_frame(fitted[screen-1][None], source_fit, original)
        error = midpoint-(truth[screen-1][None]+grain)
        np.testing.assert_array_equal(error, (gauge[screen-1]-gauge[screen])[None])
        np.testing.assert_array_equal(np.abs(error), np.broadcast_to([8., 4., 6.], error.shape))
        # Exact absolute source data reject this gauge, unlike pair differences.
        self.assertGreater(float(np.sum((fitted-truth)**2)), 0.)

    def test_displacement_one_links_parities_but_leaves_global_offset(self):
        truth, gauge = _artwork()
        linked = _incidence(len(truth), (1, 2))
        self.assertEqual(np.linalg.matrix_rank(linked), len(truth)-1)
        self.assertGreater(float(np.sum((linked@gauge)**2)), 0.)
        np.testing.assert_array_equal(linked@np.ones(len(truth)), np.zeros(len(linked)))

        # One independently known absolute pixel fixes the remaining constant;
        # this is not the residual renderer's automatically exact source anchor.
        anchor = np.eye(len(truth))[:1]
        design = np.concatenate((linked, anchor))
        self.assertEqual(np.linalg.matrix_rank(design), len(truth))
        recovered = np.linalg.lstsq(design, design@truth, rcond=None)[0]
        np.testing.assert_allclose(recovered, truth, rtol=0, atol=1e-10)

    def test_source_anchor_cancels_changed_coefficients_without_validating_them(self):
        background = np.array([80., 120., 160.])
        original = np.array([[[111., 123., 145.]]], np.float32)
        models = ((np.array([64., 48., 80.]), .5),
                  (np.array([40., 24., 60.]), .75))
        predictions = []
        for premultiplied, alpha in models:
            self.assertTrue(np.all((premultiplied >= 0) & (premultiplied <= 255*alpha)))
            prediction = (premultiplied+(1-alpha)*background)[None, None]
            predictions.append(prediction)
            self.assertGreater(float(np.sum((prediction-original)**2)), 0.)
            np.testing.assert_array_equal(restore_frame(prediction, prediction, original), original)
        self.assertFalse(np.array_equal(*predictions))
        change = predictions[1]-predictions[0]
        np.testing.assert_array_equal(change-change, np.zeros_like(change))

    def test_unclipped_interval_improvement_can_worsen_clipped_render(self):
        source = np.full((1, 1, 3), 200., np.float32)
        donor = np.full_like(source, 150.)
        old_difference, new_difference, true_difference = 100., 30., 60.
        change = new_difference-old_difference
        self.assertLess(abs(new_difference-true_difference), abs(old_difference-true_difference))
        # The negative-change scalar interval condition passes on true D=[60,60].
        self.assertLess(change, 0.)
        self.assertLessEqual(true_difference, old_difference+change/2)

        old = restore_frame(donor+old_difference, donor, source)
        new = restore_frame(donor+new_difference, donor, source)
        expected = restore_frame(np.full_like(source, 240.), np.full_like(source, 180.), source)
        np.testing.assert_array_equal(old, expected)
        np.testing.assert_array_equal(expected-new, np.full_like(source, 25.))

        # Apply that same condition AFTER translating and clipping the true
        # interval and both proposed outputs; it now rejects the harmful move.
        rendered_interval = np.clip(200.+np.array([true_difference, true_difference]), 0, 255)
        old_rendered, new_rendered = float(old[0, 0, 0]), float(new[0, 0, 0])
        rendered_change = new_rendered-old_rendered
        self.assertLess(rendered_change, 0.)
        self.assertGreater(rendered_interval[1], old_rendered+rendered_change/2)


if __name__ == '__main__':
    unittest.main()
