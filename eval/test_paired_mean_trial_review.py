"""Synthetic native-review controls; never load or decode a real trial."""
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from eval import test_paired_mean_audit as audit_controls
from eval import test_paired_mean_trial as trial_controls
from eval.test_paired_mean_membership import fixture, construct, frame as membership_frame
from eval.test_paired_mean_trial_stage import archive
from eval.test_composite_identity_audit import controlled_pairs
from probes import review_paired_mean_trial as subject
from probes.hd_video import CheckedVideo, compatible_preview
from probes.run_regression import atomic_json


class TrialGraphTests(unittest.TestCase):
    def setUp(self):
        self.fixture = trial_controls.PairedMeanTrialTests()
        self.fixture.setUp(); self.addCleanup(self.fixture.doCleanups)
        self.original_auditor = self.fixture.auditor
        self.fixture.auditor = self.auditor
        self.fixture.verify_outputs = lambda path, report, **kw: subject.native_case_graph(
            path/'report.json', report, path.name, path.parent.parent.name, self.fixture.inputs)
        self.fixture.execute()

    def auditor(self, inputs, key, name, item, output, bindings):
        report = self.original_auditor(inputs, key, name, item, output, bindings)
        scene, condition = key.rsplit('-', 1)
        report.update(scene_id=scene, condition=condition, role='regression', clock=subject.CLOCK,
            corpus_sha256=inputs['corpus_sha256'], regression_policy=subject.REGRESSION_POLICY,
            policy=dict(subject.POLICY, policy_name=name, threshold=inputs['policies'][name]['threshold']),
            canonical_files={}, frames=[], exports={}, previews={})
        for art in ('a', 'b'):
            path = output/('current-'+art+'.npz'); path.write_bytes(b'synthetic metadata-only canonical')
            report['canonical_files'][art] = dict(path=path.name, sha256=subject.sha(path))
        (output/'maps').mkdir()
        for index in range(121):
            path = output/'maps'/f'{index:05d}.npz'; path.write_bytes(b'synthetic metadata-only map')
            report['frames'].append(dict(output_index=index,
                error_map=dict(path='maps/'+path.name, sha256=subject.sha(path))))
        h, w = inputs['cases'][key][7]['screen_shape']
        for variant, suffix in (('exports', '-rgb8.mp4'), ('previews', '-preview.mp4')):
            for role in ('original', 'result', 'comparison'):
                path = output/(role+suffix); path.write_bytes(b'synthetic metadata-only video')
                count, rate = (49, 24) if role == 'original' else (121, 60)
                height, width = (h+48, 2*w) if role == 'comparison' else (h, w)
                value = dict(path=str(path), file_sha256=subject.sha(path), frames=count, rate=str(rate),
                    width=width, height=height, codec='h264',
                    pixel_format='gbrp' if variant == 'exports' else 'yuv420p',
                    decoded_pixel_sha256='1'*64, decoded_pixels_exact=variant == 'exports')
                if variant == 'exports': value['input_pixel_sha256'] = '1'*64
                else:
                    source = report['exports'][role]
                    value.update(source=source['path'], source_file_sha256=source['file_sha256'],
                        source_decoded_pixel_sha256=source['decoded_pixel_sha256'],
                        frame_count_preserved=True, timing_preserved=True)
                report[variant][role] = value
        atomic_json(output/'report.json', report)
        return report

    def bind(self):
        with patch.object(subject, 'NATIVE_PRODUCERS', set()):
            return subject.bind_trial(self.fixture.out, subject.sha(self.fixture.out/'report.json'),
                self.fixture.inputs, self.fixture.pins)

    def test_actual_runner_graph_accepts_both_policies_including_quality_failure(self):
        pack = self.bind()
        self.assertEqual(set(pack['cases']), set(subject.POLICIES))
        self.assertEqual([len(v) for v in pack['cases'].values()], [12, 12])
        self.assertEqual(pack['top']['cases_with_regressions']['conservative'], ['coast-grain'])

    def test_incomplete_native_pair_is_refused(self):
        path = self.fixture.out/'report.json'; value = subject.read(path)
        value['status'] = 'running'; atomic_json(path, value)
        with self.assertRaisesRegex(ValueError, 'completed actual'): self.bind()

    def test_rehashed_summary_with_wrong_policy_is_not_trusted(self):
        top_path = self.fixture.out/'report.json'; top = subject.read(top_path)
        path = self.fixture.out/'conservative/review/report.json'; summary = subject.read(path)
        summary['policy_name'] = 'permissive'; atomic_json(path, summary)
        top['results']['conservative'].update(sha256=subject.sha(path), report=summary)
        top['output_bindings'][str(path)] = subject.sha(path); atomic_json(top_path, top)
        with self.assertRaisesRegex(ValueError, 'matching native policy'): self.bind()

    def test_parent_summary_case_digest_is_enforced(self):
        path = self.fixture.out/'conservative/review/entry-clean/report.json'
        value = subject.read(path); value['added_bad'] += 1; atomic_json(path, value)
        with self.assertRaisesRegex(ValueError, 'bound file changed'): self.bind()

    def test_same_bytes_different_case_preview_path_is_refused(self):
        path = self.fixture.out/'conservative/review/entry-clean/report.json'
        report = subject.read(path)
        report['previews']['comparison']['path'] = str(path.parent.parent/'platform-clean/comparison-preview.mp4')
        with self.assertRaisesRegex(ValueError, 'exact current case'):
            subject.native_case_graph(path, report, 'entry-clean', 'conservative', self.fixture.inputs)

    def test_preview_source_cross_role_is_refused(self):
        path = self.fixture.out/'conservative/review/entry-clean/report.json'
        report = subject.read(path)
        report['previews']['comparison']['source'] = str(path.parent/'result-rgb8.mp4')
        with self.assertRaisesRegex(ValueError, 'preview must bind'):
            subject.native_case_graph(path, report, 'entry-clean', 'conservative', self.fixture.inputs)

    def test_missing_last_policy_output_binding_is_refused(self):
        path = self.fixture.out/'report.json'; top = subject.read(path)
        target = self.fixture.out/'permissive/review/platform-grain/maps/00120.npz'
        del top['output_bindings'][str(target)]; atomic_json(path, top)
        with self.assertRaisesRegex(ValueError, 'output graph'): self.bind()

    def test_source_global_marker_cannot_omit_one_policy(self):
        marker = self.fixture.out/'both-policies-all-memberships-frozen.json'
        value = subject.read(marker); del value['cases']['entry-clean']['permissive']; atomic_json(marker, value)
        top_path = self.fixture.out/'report.json'; top = subject.read(top_path)
        top['input_bindings'][str(marker)] = subject.sha(marker); atomic_json(top_path, top)
        with self.assertRaisesRegex(ValueError, 'all24 source memberships'): self.bind()


class FrameReviewTests(unittest.TestCase):
    def setUp(self):
        self.fixture = audit_controls.PairedMeanAuditTests()
        self.fixture.setUp(); self.addCleanup(self.fixture.doCleanups)
        self.report = self.fixture.run_case()
        self.pairs = list(controlled_pairs(self.fixture.data))

    def recount(self, index=1, **changes):
        frame, packet = self.pairs[index]
        result = self.fixture.callback(packet)
        return subject.frame_metrics(changes.get('frame', frame), packet,
            changes.get('result', result), changes.get('row', self.report['frames'][index]),
            self.fixture.output/'maps'/f'{index:05d}.npz', len(self.fixture.admitted[index]))

    def test_all_full_float_frames_maps_gate_and_case_totals_match(self):
        rows, worst, anchors = [], None, []
        for index, (frame, packet) in enumerate(self.pairs):
            row, current = self.recount(index); rows.append(row)
            if current is not None and (worst is None or current['maximum'] > worst['maximum']): worst = current
            if frame.source_changed: anchors.append(dict(source_id=packet.accepted.source_id, original_exact=True))
        proof = subject.summarize_case(self.report, rows, anchors, worst)
        self.assertEqual(proof['added_pixel_occurrences'], 288)
        subject.canonical_exact(self.fixture.prepared, self.fixture.output/'report.json', self.report)

    def test_one_float32_ulp_changed_rgb_fails_even_if_same_rgb8(self):
        frame, packet = self.pairs[1]; result = self.fixture.callback(packet)
        image = result.image.copy(); image[0, 0, 0] = np.nextafter(image[0, 0, 0], np.float32(-np.inf))
        np.testing.assert_array_equal(subject.rgb8(image), subject.rgb8(result.image))
        with self.assertRaisesRegex(ValueError, 'full RGB'):
            self.recount(result=replace(result, image=image))

    def test_baseline_count_is_recomputed_from_referee_not_aggregated(self):
        row = deepcopy(self.report['frames'][1]); row['baseline_comparison']['current_unknown'] += 1
        with self.assertRaisesRegex(ValueError, 'frame record'): self.recount(row=row)

    def test_hidden_map_change_refuses_even_when_frame_record_is_unchanged(self):
        path = self.fixture.output/'maps/00001.npz'
        with np.load(path) as old: values = {key: old[key] for key in old.files}
        values['error'][0, 0] = np.float32(.25); np.savez(path, **values)
        with self.assertRaisesRegex(ValueError, 'saved native error'): self.recount()

    def test_canonical_state_byte_change_is_detected(self):
        path = self.fixture.output/'current-a.npz'
        with np.load(path) as old: values = {key: old[key] for key in old.files}
        values['state'][0, 0] += 1; np.savez(path, **values)
        with self.assertRaisesRegex(ValueError, 'canonical array'): subject.canonical_exact(
            self.fixture.prepared, self.fixture.output/'report.json', self.report)

    def test_missing_last_frame_never_gets_complete_case_status(self):
        rows = [self.recount(i)[0] for i in range(120)]
        with self.assertRaisesRegex(ValueError, 'complete native case'):
            subject.summarize_case(self.report, rows, [], None)

    def test_unsupported_case_cannot_claim_complete_within_threshold(self):
        rows, worst, anchors = [], None, []
        for index, (frame, packet) in enumerate(self.pairs):
            row, current = self.recount(index); rows.append(row)
            if current is not None and (worst is None or current['maximum'] > worst['maximum']): worst = current
            if frame.source_changed: anchors.append(dict(source_id=packet.accepted.source_id, original_exact=True))
        self.assertFalse(self.report['complete_within_error_threshold'])
        report = dict(self.report, complete_within_error_threshold=True)
        with self.assertRaisesRegex(ValueError, 'complete native case'):
            subject.summarize_case(report, rows, anchors, worst)


class MembershipReplayTests(unittest.TestCase):
    def test_full_saved_join_fields_and_same_mass_pixel_swap(self):
        with tempfile.TemporaryDirectory() as directory:
            data = fixture(Path(directory)); item, _ = archive(data, data.root/'membership')
            join = construct(data)
            selected = None
            for index in range(121):
                value = membership_frame(join, data.queries[index])
                arrays = subject.saved_frame(item, index, value)
                if arrays['admitted'].any() and selected is None: selected = index, value, arrays
            self.assertEqual(join.finish(), item['report']['membership'])
            index, value, arrays = selected
            y, x = np.where(arrays['admitted']); yn, xn = np.where(~arrays['admitted'])
            arrays['admitted'][y[0], x[0]] = False; arrays['admitted'][yn[0], xn[0]] = True
            path = data.root/'membership'/f'{index:05d}.npz'; np.savez(path, **arrays)
            detail_path = path.with_suffix('.json'); detail = subject.read(detail_path)
            detail['archive']['sha256'] = subject.sha(path); atomic_json(detail_path, detail)
            with self.assertRaisesRegex(ValueError, 'membership arrays'):
                subject.saved_frame(item, index, value)


class CodecReviewTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        with CheckedVideo(root/'synthetic-rgb8.mp4', (36, 64), rate=60, expected_frames=121) as video:
            for index in range(121):
                video.write(np.full((36, 64, 3), [40, index, 100], np.uint8))
        self.item = compatible_preview(root/'synthetic-rgb8.mp4', root/'synthetic-preview.mp4')

    def reader(self, item=None):
        value = subject.VideoReader(self.item if item is None else item)
        self.addCleanup(value.close)
        return value

    def test_complete_real_codec_decode_exact_clock_and_hash(self):
        reader = self.reader()
        for _ in range(121): reader.take()
        self.assertEqual(reader.finish()['frames'], 121)
        with self.assertRaises(ValueError): reader.take()

    def test_wrong_expected_pixel_refused_before_recording_success(self):
        reader = self.reader()
        with self.assertRaisesRegex(ValueError, 'independently replayed'):
            reader.take(np.zeros((36, 64, 3), np.uint8))

    def test_missing_extra_and_wrong_digest_checks(self):
        reader = self.reader(); reader.take()
        with self.assertRaisesRegex(ValueError, 'complete video'): reader.finish()
        extra = self.reader(dict(self.item, frames=120))
        for _ in range(120): extra.take()
        with self.assertRaisesRegex(ValueError, 'extra frames'): extra.finish()
        wrong = self.reader(dict(self.item, decoded_pixel_sha256='0'*64))
        for _ in range(121): wrong.take()
        with self.assertRaisesRegex(ValueError, 'pixel stream hash'): wrong.finish()


class RawOracleBindingTests(unittest.TestCase):
    def test_completed_independent_readiness_and_explicit_oracle_pin_required(self):
        oracle, bindings = subject.load_oracle(subject.sha(subject.ORACLE))
        self.assertEqual(oracle.__name__, 'RawPairedMeanOracle')
        self.assertEqual(bindings[str(subject.ORACLE_REVIEW)], subject.ORACLE_REVIEW_SHA)
        with self.assertRaisesRegex(ValueError, 'exact raw oracle'):
            subject.load_oracle('0'*64)


if __name__ == '__main__':
    unittest.main()
