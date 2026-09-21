"""Tiny all-frame ablation controls with the actual source-only candidate.

The controlled 1x5 sources and recording writers are not native results or
decoded-video evidence. No original GLS fitting or accepted archive loading runs.
"""
from copy import deepcopy
from dataclasses import fields, replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from cadence.contextual_composite import ContextualCompositeResult
from cadence.inverse_drawing import _readonly
from cadence.original_gls_ablation import OriginalGLSAblation
from eval.test_accepted_context_stream import prepare_control, resources
from eval.test_composite_identity_audit import controlled_pairs
from eval.test_post_accepted_overlay_audit import RecordingVideo, recording_preview
from probes import original_gls_ablation_audit as audit
from probes.regression_profile_stage import read, sha


def stage_control(prepared):
    """Valid fixed coefficients; provenance is intentionally synthetic."""
    shape = tuple(prepared.source.local_shape)
    drawings = {art: dict(premultiplied=np.full((*shape, 3), 20, np.float32),
        alpha=np.full(shape, .5, np.float32), supported=np.ones(shape, bool),
        observation_count=np.full(shape, 25 if art == 'a' else 24, np.int64),
        information_ratio=np.full(shape, .25, np.float64)) for art in ('a', 'b')}
    return dict(drawings=drawings, outside_known={'a': False, 'b': False},
        source_ids=tuple(range(49)), source_hashes=dict(prepared.fit['source_hashes']),
        source_roster={str(i): art for i, art in enumerate(prepared.identities)},
        local_shape=shape, screen_shape=tuple(prepared.source.screen_shape), bindings={})


class OriginalGLSAblationAuditTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.configure(clean=False)
        self.output = self.root/'review'
        RecordingVideo.instances = []

    def configure(self, *, clean):
        self.data = resources(self.root, clean=clean)
        self.prepared = prepare_control(self.data)
        self.stage = stage_control(self.prepared)
        self.core = OriginalGLSAblation(self.stage['drawings'], outside_known=self.stage['outside_known'])
        self.calls, self.results = [], []

    def candidate(self, packet):
        self.assertEqual({item.name for item in fields(packet)},
            {'accepted', 'source', 'source_fingerprint'})
        self.assertFalse(hasattr(packet, 'oracle'))
        self.assertFalse(hasattr(packet, 'accepted_error'))
        self.calls.append(packet)
        result = self.core(packet)
        self.results.append(result)
        return result

    def run_case(self, *, frames=None, callback=None, video=False):
        return audit.audit_original_gls_case(self.prepared,
            controlled_pairs(self.data) if frames is None else frames,
            self.candidate if callback is None else callback, self.stage, self.output,
            key='entry-'+self.data.row[-1]['condition'], corpus_sha256='1'*64,
            policy=dict(schema='tiny_original_gls_ablation_audit_v1'), video=video)

    def changed_pairs(self, *, accepted_delta=0, oracle_delta=0, only_index=None,
                      baseline_is_oracle=False):
        for frame, packet in controlled_pairs(self.data):
            index = packet.accepted.output_index
            if index % 5 and (only_index is None or index == only_index):
                image, oracle = packet.accepted.image.copy(), frame.oracle.copy()
                image[0, 4] += np.float32(accepted_delta)
                oracle[0, 4] += np.float32(oracle_delta)
                view = replace(packet.accepted, image=_readonly(image))
                frame = replace(frame, candidate=view, oracle=_readonly(oracle),
                    baseline_rgb=_readonly(oracle) if baseline_is_oracle else frame.baseline_rgb,
                    accepted_error=_readonly(np.abs(image-oracle).max(-1)))
                packet = replace(packet, accepted=view)
            yield frame, packet

    def assert_complete(self, report):
        self.assertEqual(len(self.calls), 121)
        self.assertEqual([row['output_index'] for row in report['frames']], list(range(121)))
        self.assertEqual([row['source_id'] for row in report['source_anchors']], list(range(49)))
        self.assertTrue(all(row['original_export_exact'] for row in report['source_anchors']))
        self.assertEqual(report['coincident_originals_verified'], 25)
        self.assertEqual(report['applied_source_anchor_occurrences'], 0)
        self.assertEqual(report['applied_pixel_occurrences'], 96)
        self.assertTrue(report['all49_original_sources_verified'])
        self.assertTrue(report['all121_accepted_frames_consumed'])
        self.assertTrue(report['accepted_support_unchanged'])
        self.assertTrue(report['rgb_outside_replacement_exact'])
        self.assertTrue(report['original_anchors_exact'])
        self.assertEqual(report['reference_comparison']['support_lost'], 0)
        self.assertEqual(report['reference_comparison']['support_gained'], 0)
        self.assertEqual(read(self.output/'report.json'), report)
        for packet, result, row in zip(self.calls, self.results, report['frames'], strict=True):
            np.testing.assert_array_equal(result.supported, packet.accepted.supported)
            self.assertEqual(result.image[~result.applied].tobytes(),
                packet.accepted.image[~result.applied].tobytes())
            self.assertEqual(result.image[~result.supported].tobytes(),
                packet.accepted.image[~result.supported].tobytes())
            self.assertEqual(row['support_sha256'], row['accepted_support_sha256'])
            if packet.accepted.output_index % 5 == 0:
                self.assertFalse(result.applied.any())
                self.assertEqual(result.image.tobytes(), packet.source.image.tobytes())

    def test_all121_clean_and_grain_preserve_support_unknown_rgb_and_anchors(self):
        for clean in (True, False):
            with self.subTest(clean=clean):
                self.configure(clean=clean)
                self.output = self.root/('complete-'+str(clean))
                report = self.run_case()
                self.assert_complete(report)
                self.assertEqual(report['changed_pixel_occurrences'], 0)
                self.assertEqual(report['applied_nonzero_error'], 0)
                self.assertEqual(report['applied_bad'], 0)
                self.assertEqual(audit.completion_failures({'entry': report}), [])
                self.assertEqual(len(audit.verify_case_outputs(self.output, report, video_requested=False)), 124)

    def test_original_gls_repairs_damaged_supported_pixel_on_every_nonanchor(self):
        for clean in (True, False):
            with self.subTest(clean=clean):
                self.configure(clean=clean)
                self.output = self.root/('repair-'+str(clean))
                report = self.run_case(frames=self.changed_pairs(accepted_delta=8))
                self.assert_complete(report)
                self.assertEqual(report['changed_pixel_occurrences'], 96)
                self.assertEqual(report['applied_nonzero_error'], 0)
                self.assertEqual(report['reference_comparison']['previous_bad'], 96)
                self.assertEqual(report['reference_comparison']['common_resolved'], 96)
                self.assertEqual(report['reference_comparison']['current_bad'], 0)
                self.assertEqual(audit.completion_failures({'entry': report}), [])
                for row in report['frames']:
                    self.assertEqual(row['changed_pixels'], int(not row['coincident_original']))

    def test_original_coefficients_saved_without_inherited_prior_state(self):
        report = self.run_case()
        for art in ('a', 'b'):
            with np.load(self.output/('current-'+art+'.npz'), allow_pickle=False) as saved:
                self.assertEqual(set(saved.files), audit.FIELDS)
                self.assertNotIn('state', saved.files)
                for name, value in self.stage['drawings'][art].items():
                    self.assertEqual(saved[name].dtype, value.dtype)
                    self.assertEqual(saved[name].tobytes(), value.tobytes())
        self.assertIn('no prior-state labels', report['canonical_scope'])

    def test_same_candidate_packets_under_changed_oracle_have_identical_selection(self):
        report = self.run_case()
        original_rows = report['frames']
        original_inputs = [audit.array_sha(packet.accepted.image) for packet in self.calls]
        self.output = self.root/'changed-oracle'
        self.calls, self.results = [], []
        changed = self.run_case(frames=self.changed_pairs(oracle_delta=.5))
        self.assertEqual(changed['applied_nonzero_error'], 96)
        self.assertEqual(changed['applied_max_error'], .5)
        self.assertEqual(original_inputs, [audit.array_sha(packet.accepted.image) for packet in self.calls])
        for first, second in zip(original_rows, changed['frames'], strict=True):
            for name in ('applied_mask_sha256', 'applied_pixels', 'current_sha256', 'support_sha256'):
                self.assertEqual(first[name], second[name])

    def test_ordinary_regression_exports_all_maps_and_six_recording_videos(self):
        with patch.object(audit, 'CheckedVideo', RecordingVideo), \
                patch.object(audit, 'compatible_preview', recording_preview):
            report = self.run_case(frames=self.changed_pairs(accepted_delta=8,
                oracle_delta=8, only_index=1, baseline_is_oracle=True), video=True)
        self.assert_complete(report)
        self.assertEqual(report['applied_bad'], 1)
        self.assertEqual(report['applied_nonzero_error'], 1)
        self.assertEqual(report['applied_max_error'], 8)
        self.assertEqual(audit.completion_failures({'entry-grain': report}), ['entry-grain'])
        self.assertEqual(report['baseline_comparison']['common_newly_bad'], 1)
        self.assertEqual(report['reference_comparison']['common_newly_bad'], 1)
        self.assertEqual([len(writer.frames) for writer in RecordingVideo.instances], [49, 121, 121])
        self.assertEqual([writer.rate for writer in RecordingVideo.instances], [24, 60, 60])
        self.assertEqual((len(report['exports']), len(report['previews'])), (3, 3))
        self.assertEqual(len(list((self.output/'maps').glob('*.npz'))), 121)
        self.assertEqual(len(audit.verify_case_outputs(self.output, report, video_requested=True)), 130)
        for i, frame in enumerate(RecordingVideo.instances[0].frames):
            np.testing.assert_array_equal(frame, audit.rgb8(self.data.sources.observations[i].image))

    def test_result_guard_rejects_subset_wrong_rgb_outside_support_nan_and_dtype(self):
        _, packet = list(controlled_pairs(self.data))[1]
        expected, selected = audit.expected_replacement(packet, self.stage['drawings'], self.stage['outside_known'])
        good = self.core(packet)
        self.assertTrue(selected[0, 4])
        self.assertFalse(selected[0, 0])
        for fault in ('subset', 'wrong_rgb', 'outside', 'support_loss', 'support_gain', 'nan', 'dtype'):
            with self.subTest(fault=fault):
                image, known, applied = good.image.copy(), good.supported.copy(), good.applied.copy()
                if fault == 'subset':
                    applied[0, 4] = False
                elif fault == 'wrong_rgb':
                    image[0, 4] += .125
                elif fault == 'outside':
                    image[0, 0] += 1
                elif fault == 'support_loss':
                    known[0, 4] = False
                elif fault == 'support_gain':
                    known[0, 0] = True
                elif fault == 'nan':
                    image[0, 4] = np.nan
                else:
                    image = image.astype(np.float64)
                with self.assertRaises(ValueError):
                    audit.check_result(ContextualCompositeResult(image, known, applied, {}),
                        packet, expected, selected)

    def test_anchor_replacement_is_integrity_failure(self):
        def bad(packet):
            value = self.candidate(packet)
            image = value.image.copy()
            image[0, 4] += 1
            return replace(value, image=image)
        with self.assertRaises(ValueError):
            self.run_case(callback=bad)
        self.assertFalse((self.output/'report.json').exists())

    def test_visibility_both_supports_and_accepted_support_restrict_mask(self):
        _, packet = list(controlled_pairs(self.data))[1]
        for side in ('query_visible', 'held_visible', 'canonical_support', 'accepted_support'):
            with self.subTest(side=side):
                current, drawings = packet, deepcopy(self.stage['drawings'])
                empty = _readonly(np.zeros((1, 5), bool))
                if side == 'query_visible':
                    current = replace(packet, accepted=replace(packet.accepted, unoccluded=empty))
                elif side == 'held_visible':
                    current = replace(packet, source=replace(packet.source, unoccluded=empty))
                elif side == 'canonical_support':
                    drawings['a']['supported'][0, 4] = False
                else:
                    current = replace(packet, accepted=replace(packet.accepted, supported=empty))
                _, selected = audit.expected_replacement(current, drawings, self.stage['outside_known'])
                self.assertFalse(selected.any())

    def test_empty_short_extra_and_trailing_failed_stream_never_publish(self):
        pairs = list(controlled_pairs(self.data))
        for name, frames in (('empty', []), ('short', pairs[:-1]), ('extra', pairs+[pairs[-1]])):
            with self.subTest(name=name):
                self.output = self.root/name
                with self.assertRaises(ValueError):
                    self.run_case(frames=frames)
                self.assertFalse((self.output/'report.json').exists())
        self.output = self.root/'trailing-failure'

        def trailing():
            yield from pairs
            raise ValueError('trailing accepted closure failed')

        with self.assertRaisesRegex(ValueError, 'trailing accepted closure'):
            self.run_case(frames=trailing())
        self.assertFalse((self.output/'report.json').exists())

    def test_changed_source_fingerprint_and_candidate_mutations_fail(self):
        frame, packet = next(controlled_pairs(self.data))
        with self.assertRaises(ValueError):
            self.run_case(frames=[(frame, replace(packet, source_fingerprint='0'*64))])
        self.assertFalse(self.calls)
        self.assertFalse((self.output/'report.json').exists())
        for kind in ('accepted', 'original'):
            with self.subTest(kind=kind):
                self.output = self.root/('mutation-'+kind)

                def bad(value):
                    result = self.candidate(value)
                    owner = value.accepted if kind == 'accepted' else value.source
                    object.__setattr__(owner, 'image', _readonly(owner.image+np.float32(.125)))
                    return result

                with self.assertRaisesRegex(ValueError, 'modified immutable'):
                    self.run_case(callback=bad)
                self.assertFalse((self.output/'report.json').exists())

    def test_changed_stage_coefficients_or_exterior_prevent_completion(self):
        for kind in ('coefficients', 'exterior'):
            with self.subTest(kind=kind):
                self.configure(clean=False)
                self.output = self.root/('stage-'+kind)

                def changed(packet):
                    result = self.candidate(packet)
                    if packet.accepted.output_index == 120:
                        if kind == 'coefficients':
                            self.stage['drawings']['a']['alpha'][0, 4] = .625
                        else:
                            self.stage['outside_known']['a'] = True
                    return result

                with self.assertRaisesRegex(ValueError, 'stage.*changed'):
                    self.run_case(callback=changed)
                self.assertFalse((self.output/'report.json').exists())

    def test_changed_stage_or_source_binding_bytes_prevent_completion(self):
        for kind in ('stage', 'source'):
            with self.subTest(kind=kind):
                self.configure(clean=False)
                self.output = self.root/('binding-'+kind)
                if kind == 'stage':
                    target = self.root/'bound-original-stage.bin'
                    target.write_bytes(b'synthetic stage bytes')
                    self.stage['bindings'] = {str(target): sha(target)}
                else:
                    target = self.data.row[6]

                def changed(packet):
                    result = self.candidate(packet)
                    if packet.accepted.output_index == 120:
                        target.write_bytes(target.read_bytes()+b' changed')
                    return result

                with self.assertRaises(ValueError):
                    self.run_case(callback=changed)
                self.assertFalse((self.output/'report.json').exists())

    def test_changed_stage_binding_registry_prevents_completion(self):
        target = self.root/'bound-stage.bin'
        target.write_bytes(b'bound stage')
        self.stage['bindings'] = {str(target): sha(target)}

        def changed(packet):
            result = self.candidate(packet)
            if packet.accepted.output_index == 120:
                self.stage['bindings'].clear()
            return result

        with self.assertRaises(ValueError):
            self.run_case(callback=changed)
        self.assertFalse((self.output/'report.json').exists())

    def test_last_preview_mutation_of_stage_or_registry_prevents_completion(self):
        for kind in ('coefficients', 'registry'):
            with self.subTest(kind=kind):
                self.configure(clean=False)
                self.output = self.root/('preview-mutation-'+kind)
                RecordingVideo.instances = []
                previews = []

                def changed_preview(source, output):
                    result = recording_preview(source, output)
                    previews.append(source.name)
                    if source.name == 'comparison-rgb8.mp4':
                        if kind == 'coefficients':
                            self.stage['drawings']['a']['alpha'][0, 4] = .625
                        else:
                            self.stage['bindings'][str(source)] = sha(source)
                    return result

                with patch.object(audit, 'CheckedVideo', RecordingVideo), \
                        patch.object(audit, 'compatible_preview', changed_preview):
                    with self.assertRaisesRegex(ValueError, 'stage.*changed'):
                        self.run_case(video=True)
                self.assertEqual(previews, ['original-rgb8.mp4', 'result-rgb8.mp4', 'comparison-rgb8.mp4'])
                self.assertEqual([len(writer.frames) for writer in RecordingVideo.instances], [49, 121, 121])
                self.assertFalse((self.output/'report.json').exists())

    def test_late_corruption_of_earlier_map_never_publishes_complete_report(self):
        def changed(packet):
            result = self.candidate(packet)
            if packet.accepted.output_index == 120:
                path = self.output/'maps'/'00000.npz'
                path.write_bytes(path.read_bytes()+b' late output corruption')
            return result

        with self.assertRaises(ValueError):
            self.run_case(callback=changed)
        self.assertEqual(len(self.calls), 121)
        self.assertFalse((self.output/'report.json').exists())

    def test_stage_source_identity_and_shape_mismatches_rejected(self):
        for name, value in (('source_ids', tuple(range(48))), ('source_hashes', {'0': 'x'}),
                ('local_shape', (2, 5)), ('screen_shape', (2, 5))):
            with self.subTest(name=name):
                bad = dict(self.stage, **{name: value})
                with self.assertRaises(ValueError):
                    audit.freeze_stage(bad, self.prepared)
        bad = deepcopy(self.stage)
        bad['source_roster']['0'] = 'b'
        with self.assertRaises(ValueError):
            audit.freeze_stage(bad, self.prepared)

    def test_completion_rejects_count_support_and_quality_relabeling(self):
        report = self.run_case()
        changes = (dict(applied_source_anchor_occurrences=1), dict(changed_pixel_occurrences=97),
            dict(applied_nonzero_error=97), dict(applied_bad=-1), dict(regression_detected=0),
            dict(regression_reasons=['invented']), dict(accepted_support_unchanged=False),
            dict(rgb_outside_replacement_exact=False), dict(original_anchors_exact=False))
        for changed in changes:
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                audit.completion_failures({'entry-grain': dict(report, **changed)})
        for name in ('support_gained', 'support_lost'):
            bad = deepcopy(report)
            bad['reference_comparison'][name] = 1
            with self.assertRaises(ValueError):
                audit.completion_failures({'entry-grain': bad})

    def test_completion_recounts_all_frame_totals_maxima_and_temporal_registry(self):
        report = self.run_case()
        changes = (dict(applied_pixel_occurrences=95), dict(changed_pixel_occurrences=1),
            dict(applied_nonzero_error=1), dict(applied_nonzero_error=1, applied_bad=1),
            dict(applied_max_error=.5), dict(applied_max_error=float('nan')),
            dict(applied_max_error=None), dict(applied_max_error=True), dict(applied_max_error=False),
            dict(coincident_originals_verified=0), dict(full_render_supported=True))
        for changed in changes:
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                audit.completion_failures({'entry-grain': dict(report, **changed)})
        row_changes = (dict(applied_pixels=-1), dict(changed_pixels=2),
            dict(applied_nonzero=2), dict(applied_bad=1), dict(applied_max_error=-1),
            dict(applied_max_error=float('nan')), dict(applied_max_error=None),
            dict(applied_max_error=.5), dict(coincident_original=True))
        for changed in row_changes:
            bad = deepcopy(report)
            bad['frames'][1].update(changed)
            with self.subTest(row_changed=changed), self.assertRaises(ValueError):
                audit.completion_failures({'entry-grain': bad})
        for kind in ('short', 'extra', 'duplicate_index', 'swapped_frames', 'missing_source',
                     'duplicate_source', 'inexact_source', 'comparison_total'):
            bad = deepcopy(report)
            if kind == 'short':
                bad['frames'].pop()
            elif kind == 'extra':
                bad['frames'].append(deepcopy(bad['frames'][-1]))
            elif kind == 'duplicate_index':
                bad['frames'][1]['output_index'] = 0
            elif kind == 'swapped_frames':
                bad['frames'][1], bad['frames'][2] = bad['frames'][2], bad['frames'][1]
            elif kind == 'missing_source':
                bad['source_anchors'].pop()
            elif kind == 'duplicate_source':
                bad['source_anchors'][1]['source_id'] = 0
            elif kind == 'inexact_source':
                bad['source_anchors'][1]['original_export_exact'] = False
            else:
                bad['reference_comparison']['common_supported'] += 1
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                audit.completion_failures({'entry-grain': bad})

    def test_completion_rejects_jointly_recounted_but_impossible_reports(self):
        report = self.run_case()
        cases = {}
        bad = deepcopy(report)
        bad['frames'][1].update(applied_nonzero=1, applied_bad=1, applied_max_error=8.)
        bad.update(applied_nonzero_error=1, applied_bad=1, applied_max_error=8.)
        cases['applied_bad_exceeds_current_bad'] = bad

        bad = deepcopy(report)
        bad['frames'][1].update(changed_pixels=1, applied_nonzero=1, applied_bad=1,
            applied_max_error=1000., current_max=1000.)
        bad.update(changed_pixel_occurrences=1, applied_nonzero_error=1,
            applied_bad=1, applied_max_error=1000.)
        for comparison in ('baseline_comparison', 'reference_comparison'):
            bad['frames'][1][comparison].update(current_bad=1, common_newly_bad=1)
            bad[comparison].update(current_bad=1, common_newly_bad=1)
        bad.update(audit.combined_regression_status(bad['baseline_comparison'], bad['reference_comparison']))
        cases['error_above_possible_code_range'] = bad

        bad = deepcopy(report)
        bad['frames'][1]['reference_comparison']['common_supported'] += 1
        bad['reference_comparison']['common_supported'] += 1
        cases['common_support_exceeds_current'] = bad

        for name in ('output_index', 'source_id', 'export_source_id', 'export_flag', 'anchor_count', 'clock'):
            bad = deepcopy(report)
            if name == 'output_index':
                bad['frames'][1]['output_index'] = True
            elif name == 'source_id':
                bad['frames'][1]['source_id'] = False
            elif name == 'export_source_id':
                bad['source_anchors'][1]['source_id'] = True
            elif name == 'export_flag':
                bad['source_anchors'][1]['original_export_exact'] = 1
            elif name == 'anchor_count':
                bad['coincident_originals_verified'] = 25.
            else:
                bad['clock']['source_fps'] = 24.
            cases['noninteger_clock_or_identity_'+name] = bad

        for name, bad in cases.items():
            with self.subTest(name=name), self.assertRaises(ValueError):
                audit.completion_failures({'entry-grain': bad})


if __name__ == '__main__':
    unittest.main()
