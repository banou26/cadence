from dataclasses import fields, replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from cadence.contextual_composite import ContextualCompositeResult
from cadence.fable_grain_overlay import overlay_frame
from cadence.inverse_drawing import _readonly
from cadence.observed_context_means import collect_observed_context_means
from eval.test_accepted_context_stream import prepare_control, resources
from eval.test_composite_identity_audit import controlled_pairs
from eval.test_post_accepted_overlay_audit import RecordingVideo, recording_preview
from probes import paired_mean_audit as audit
from probes.regression_profile_stage import read


def mean_tables(data):
    tables = {}
    for art in ('a', 'b'):
        originals = [obs for obs in data.sources.observations.values() if obs.drawing_id == art]
        tables[art] = collect_observed_context_means(originals, data.sources.local_shape,
            drawing_id=art, expected_fingerprints={obs.source_id:
                data.row[-1]['source_hashes'][str(obs.source_id)] for obs in originals},
            outside_known=False, outside_provenance=None)
    return tables


def decisions(data, tables):
    result = {}
    for frame, packet in controlled_pairs(data):
        view = packet.accepted
        keys = set()
        if not data.sources.clean and not frame.coincident_original:
            pair = tables[view.drawing_id].compose_pair(packet.source, view.background,
                view.position, unoccluded=view.unoccluded)
            for y, x in zip(*np.where(pair.available), strict=True):
                keys.add((int(pair.query.source_bits[y, x]), int(pair.held.source_bits[y, x]),
                    bool(pair.query.exterior[y, x]), bool(pair.held.exterior[y, x])))
        result[view.output_index] = frozenset(keys)
    return result


class PairedMeanAuditTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.configure(clean=False)
        self.output = self.root/'review'
        self.calls = []
        RecordingVideo.instances = []

    def configure(self, clean):
        self.data = resources(self.root, clean=clean)
        self.prepared = prepare_control(self.data)
        self.tables = mean_tables(self.data)
        self.admitted = decisions(self.data, self.tables)

    def callback(self, packet):
        self.calls.append(packet)
        self.assertEqual({f.name for f in fields(packet)}, {'accepted', 'source', 'source_fingerprint'})
        self.assertFalse(hasattr(packet, 'oracle'))
        view = packet.accepted
        value = overlay_frame(self.tables[view.drawing_id], packet.source,
            view.background, view.position, unoccluded=view.unoccluded,
            supported=view.supported, admitted=self.admitted[view.output_index])
        image = view.image.copy()
        image[value.filled] = value.image[value.filled]
        return ContextualCompositeResult(image, value.support, value.filled, {})

    def run_case(self, *, callback=None, frames=None, video=False):
        return audit.audit_paired_mean_case(self.prepared,
            controlled_pairs(self.data) if frames is None else frames,
            self.callback if callback is None else callback, self.tables, self.admitted,
            self.output, key='entry-'+self.data.row[-1]['condition'], corpus_sha256='1'*64,
            policy=dict(schema='controlled_paired_mean_v1'), video=video)

    def test_all121_grain_additions_match_pair_and_protect_originals(self):
        report = self.run_case()
        self.assertEqual(len(self.calls), 121)
        self.assertEqual(report['added_pixel_occurrences'], 288)
        self.assertEqual(report['added_source_anchor_occurrences'], 0)
        self.assertEqual(report['added_intermediate_occurrences'], 288)
        self.assertEqual(report['added_nonzero_error'], 0)
        self.assertEqual(report['added_bad'], 0)
        self.assertEqual(audit.completion_failures({'entry-grain': report}), [])
        self.assertEqual(read(self.output/'report.json'), report)
        self.assertEqual(len(audit.verify_case_outputs(self.output, report, video_requested=False)), 124)
        for row in report['frames']:
            self.assertEqual(row['current_sha256'], row['accepted_sha256'])
            if row['coincident_original']:
                self.assertEqual(row['support_sha256'], row['accepted_support_sha256'])

    def test_clean_all_frames_and_canonical_coefficients_are_unchanged(self):
        self.configure(clean=True)
        report = self.run_case()
        self.assertEqual(report['added_pixel_occurrences'], 0)
        self.assertEqual(report['added_nonzero_error'], 0)
        self.assertTrue(report['clean_pixels_and_support_unchanged'])
        for art in ('a', 'b'):
            with np.load(self.output/('current-'+art+'.npz')) as archive:
                for name, value in self.prepared.drawings['current'][art].items():
                    self.assertEqual(archive[name].tobytes(), value.tobytes())

    def changed_oracle(self, amount):
        for frame, packet in controlled_pairs(self.data):
            if frame.candidate.output_index == 1:
                oracle = frame.oracle.copy()
                oracle[0, 0] += amount
                frame = replace(frame, oracle=_readonly(oracle),
                    accepted_error=_readonly(np.abs(frame.candidate.image-oracle).max(-1)))
            yield frame, packet

    def test_nonzero_subthreshold_error_is_reported_without_false_exactness(self):
        report = self.run_case(frames=self.changed_oracle(.5))
        self.assertEqual(report['added_nonzero_error'], 1)
        self.assertEqual(report['added_max_error'], .5)
        self.assertFalse(report['added_all_zero_error'])
        self.assertEqual(audit.completion_failures({'entry-grain': report}), [])

    def test_new_bad_pixel_fails_but_all121_maps_and_six_exports_finish(self):
        with patch.object(audit, 'CheckedVideo', RecordingVideo), \
                patch.object(audit, 'compatible_preview', recording_preview):
            report = self.run_case(frames=self.changed_oracle(8), video=True)
        self.assertEqual(report['added_bad'], 1)
        self.assertEqual(report['added_max_error'], 8)
        self.assertEqual(audit.completion_failures({'entry-grain': report}), ['entry-grain'])
        self.assertEqual([len(writer.frames) for writer in RecordingVideo.instances], [49, 121, 121])
        self.assertEqual((len(report['exports']), len(report['previews'])), (3, 3))
        self.assertEqual(len(audit.verify_case_outputs(self.output, report, video_requested=True)), 130)

    def test_integrity_guard_rejects_wrong_payload_subset_and_protected_changes(self):
        frame, packet = list(controlled_pairs(self.data))[1]
        pair, expected = audit.expected_fill(packet, self.tables['a'], self.admitted[1], clean=False, anchor=False)
        good = self.callback(packet)
        self.assertTrue(expected[0, 0])
        self.assertFalse(expected[0, 2])
        for fault in ('second_residual', 'subset', 'protected', 'unknown_change', 'nan', 'support_loss'):
            image, known, applied = good.image.copy(), good.supported.copy(), good.applied.copy()
            if fault == 'second_residual':
                image[0, 0] += .5
            elif fault == 'subset':
                known[0, 0] = applied[0, 0] = False
            elif fault == 'protected':
                image[0, 4] += 1
                applied[0, 4] = True
            elif fault == 'unknown_change':
                image[0, 2] += 1
            elif fault == 'nan':
                image[0, 0] = np.nan
            else:
                known[0, 4] = False
            with self.subTest(fault=fault), self.assertRaises(ValueError):
                audit.check_result(ContextualCompositeResult(image, known, applied, {}), packet,
                    pair, expected, clean=False, anchor=False)

    def test_admission_and_occlusion_independently_restrict_complete_fill(self):
        _, packet = list(controlled_pairs(self.data))[1]
        pair, expected = audit.expected_fill(packet, self.tables['a'], set(), clean=False, anchor=False)
        self.assertIsNone(pair)
        self.assertFalse(expected.any())
        hidden = replace(packet, accepted=replace(packet.accepted,
            unoccluded=_readonly(np.zeros((1, 5), bool))))
        _, expected = audit.expected_fill(hidden, self.tables['a'], self.admitted[1], clean=False, anchor=False)
        self.assertFalse(expected.any())
        with self.assertRaises(ValueError):
            audit.check_result(self.callback(packet), hidden, None, expected, clean=False, anchor=False)

    def test_contract_refuses_changed_original_and_cross_art_or_anchor_keys(self):
        bad = replace(self.tables['a'], source_fingerprints=('0'*64,)+self.tables['a'].source_fingerprints[1:])
        with self.assertRaises(ValueError):
            audit.freeze_contract(self.prepared, dict(self.tables, a=bad), self.admitted)
        faults = tuple(dict(self.admitted) for _ in range(4))
        faults[0][0] = self.admitted[1]
        faults[1][1] = frozenset({(1 << 48, 1 << 48, False, False)})
        faults[2][1] = frozenset({(0, 0, False, False)})
        faults[3][1] = frozenset({(0, 0, True, True)})
        for admitted in faults:
            with self.assertRaises(ValueError):
                audit.freeze_contract(self.prepared, self.tables, admitted)
        malformed = dict(self.admitted)
        malformed[True] = malformed.pop(1)
        with self.assertRaises(ValueError):
            audit.freeze_contract(self.prepared, self.tables, malformed)

    def test_frozen_decisions_do_not_follow_caller_mutation(self):
        _, copied, _ = audit.freeze_contract(self.prepared, self.tables, self.admitted)
        prior = copied[1]
        self.admitted[1] = frozenset()
        self.assertEqual(copied[1], prior)
        self.assertTrue(prior)

    def test_empty_or_extra_stream_and_trailing_failure_never_publish(self):
        pairs = list(controlled_pairs(self.data))
        for number, frames in enumerate((pairs[:-1], pairs+[pairs[-1]], [])):
            self.output = self.root/('bad-'+str(number))
            with self.assertRaises(ValueError):
                self.run_case(frames=frames)
            self.assertFalse((self.output/'report.json').exists())
        self.output = self.root/'late'
        def late():
            yield from pairs
            raise ValueError('late accepted closure')
        with self.assertRaisesRegex(ValueError, 'late accepted closure'):
            self.run_case(frames=late())
        self.assertFalse((self.output/'report.json').exists())

    def test_mean_array_mutation_prevents_completed_report(self):
        def changed(packet):
            value = self.callback(packet)
            if packet.accepted.output_index == 120:
                original = self.tables['a'].image
                object.__setattr__(self.tables['a'], 'image', _readonly(original+np.float32(.125)))
            return value
        with self.assertRaisesRegex(ValueError, 'mean tables changed'):
            self.run_case(callback=changed)
        self.assertFalse((self.output/'report.json').exists())

    def test_changed_referee_or_source_fails_before_callback(self):
        frame, packet = next(controlled_pairs(self.data))
        with self.assertRaises(ValueError):
            self.run_case(frames=[(frame, replace(packet, source_fingerprint='0'*64))])
        self.assertFalse(self.calls)

    def test_transient_shared_table_mutation_cannot_change_referee_expectations(self):
        table = self.tables['a']
        saved = table.visible
        def changed(packet):
            value = self.callback(packet)
            if packet.accepted.output_index == 0:
                object.__setattr__(table, 'visible', _readonly(np.zeros(saved.shape, bool)))
            elif packet.accepted.output_index == 120:
                object.__setattr__(table, 'visible', saved)
            return value
        with self.assertRaisesRegex(ValueError, 'complete admitted unknown'):
            self.run_case(callback=changed)
        self.assertFalse((self.output/'report.json').exists())
        self.assertEqual(len(self.calls), 2)

    def test_completion_rejects_anchor_clean_count_and_quality_relabeling(self):
        report = self.run_case()
        for changed in (dict(added_source_anchor_occurrences=1), dict(condition='clean'),
                dict(added_nonzero_error=289), dict(regression_detected=0),
                dict(added_bad=-1), dict(regression_reasons=['invented']),
                dict(added_all_zero_error=False), dict(added_all_zero_error=1)):
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                audit.completion_failures({'entry-grain': dict(report, **changed)})


if __name__ == '__main__':
    unittest.main()
