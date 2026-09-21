"""Independent-review controls on one actual 2x10 codec fixture.

The case inspector uses real candidate math, independent pixel checks and all
six tiny videos. Outer-runner controls deliberately inject duplicate synthetic
case proofs; they test orchestration, not an actual all12 native acceptance.
"""
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from cadence.original_gls_ablation import OriginalGLSAblation
from eval.test_original_gls_ablation_audit import stage_control
from eval.test_original_gls_ablation_media import even_codec_control
from probes.accepted_context_stream import _immutable, _plain
from probes import original_gls_ablation_audit as native_audit
from probes import review_original_gls_ablation as review
from probes.original_gls_ablation_review_math import OriginalGLSReviewMath
from probes.regression_profile_stage import read, sha
from probes.run_original_gls_ablation import stage_contract
from probes.run_regression import specs


def write_json(path, value):
    path.write_text(json.dumps(value, sort_keys=True, allow_nan=False))


def relocate(value, old, new):
    if isinstance(value, dict):
        return {relocate(k, old, new): relocate(v, old, new) for k, v in value.items()}
    if isinstance(value, list):
        return [relocate(v, old, new) for v in value]
    if isinstance(value, str) and value.startswith(str(old)+'/'):
        return str(new)+value[len(str(old)):]
    return value


class OriginalGLSAblationReviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.shared = TemporaryDirectory()
        cls.addClassCleanup(cls.shared.cleanup)
        root = Path(cls.shared.name)
        cls.prepared_template, stage, cls.pairs_template = even_codec_control(root)
        cls.native_template = root/'native'
        candidate = OriginalGLSAblation(stage['drawings'], outside_known=stage['outside_known'])
        native_audit.audit_original_gls_case(cls.prepared_template, iter(cls.pairs_template),
            candidate, stage, cls.native_template, key='entry-grain', corpus_sha256='1'*64,
            policy=dict(schema='tiny_independent_review_codec_fixture_v1'), video=True)

    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.native = self.root/'native'
        shutil.copytree(self.native_template, self.native)
        self.key = 'entry-grain'
        self.report_path = self.native/'report.json'
        self.native_report = relocate(read(self.report_path), self.native_template, self.native)
        write_json(self.report_path, self.native_report)
        self.source_marker = self.root/'synthetic-source-binding.json'
        write_json(self.source_marker, dict(scope='tiny injected source replay, not accepted native input'))
        source_bindings = {str(self.source_marker): sha(self.source_marker)}
        self.prepared = replace(self.prepared_template, input_bindings=_immutable(source_bindings))
        self.stage = stage_control(self.prepared)
        self.frames = list(self.pairs_template)
        fit = _plain(self.prepared.fit)
        row = (None, None, None, None, None, None, None, fit)
        self.inputs = dict(cases={self.key: row}, opaque_cases={self.key: {'synthetic': True}},
            original_gls_cases={self.key: self.stage}, bindings=source_bindings,
            producers={}, reference_bindings={}, corpus_sha256='1'*64)
        source_receipt = dict(status='complete_original_gls_source_preflight', key=self.key,
            source_ids=list(range(49)), source_hashes=_plain(self.prepared.fit['source_hashes']),
            source_roster={str(i): art for i, art in enumerate(self.prepared.identities)},
            inherited_source_replay=_plain(self.prepared.source_report),
            original_gls=stage_contract(self.stage), target_access=False, bindings=source_bindings)
        outputs = native_audit.verify_case_outputs(self.native, self.native_report, video_requested=True)
        self.pack = dict(reports={self.key: self.native_report}, case_paths={self.key: self.report_path},
            source_preflights={self.key: source_receipt}, stage_contracts={self.key: stage_contract(self.stage)},
            bindings=dict(source_bindings, **outputs), outputs=outputs, producers={},
            summary={'regression_failed_cases': [self.key]})
        self.output = self.root/'independent'
        self.prepares, self.pair_calls = [], []

    def prepare(self, row, opaque):
        self.prepares.append((row, opaque))
        self.assertIs(row, self.inputs['cases'][self.key])
        self.assertIs(opaque, self.inputs['opaque_cases'][self.key])
        return object(), self.prepared, None, {}

    def pair_factory(self, inputs, key, case, prepared, proposals, bindings):
        self.assertIs(inputs, self.inputs)
        self.assertEqual(key, self.key)
        self.assertIs(prepared, self.prepared)
        self.pair_calls.append((case, proposals, bindings))
        return iter(self.frames)

    def inspect(self, *, pairs=None, math_factory=None):
        return review.inspect_case(self.inputs, self.pack, self.key, self.output,
            prepare=self.prepare, pairs=self.pair_factory if pairs is None else pairs,
            math_factory=math_factory)

    def proof_path(self):
        return self.output/(self.key+'.json')

    def rebind_report(self):
        write_json(self.report_path, self.native_report)
        self.pack['bindings'][str(self.report_path)] = sha(self.report_path)
        self.pack['outputs'][str(self.report_path)] = sha(self.report_path)

    def rebind_map(self, index, change):
        row = self.native_report['frames'][index]
        path = self.native/row['error_map']['path']
        with np.load(path, allow_pickle=False) as archive:
            arrays = {name: archive[name] for name in archive.files}
        change(arrays)
        np.savez_compressed(path, **arrays)
        row['error_map']['sha256'] = sha(path)
        self.pack['bindings'][str(path)] = sha(path)
        self.pack['outputs'][str(path)] = sha(path)
        self.rebind_report()

    def test_real_case_all_pixels_maps_media_originals_and_quality_failure_retained(self):
        proof = self.inspect()
        self.assertEqual(len(self.prepares), 1)
        self.assertEqual(len(self.pair_calls), 1)
        self.assertEqual(read(self.proof_path()), proof)
        self.assertEqual(proof['status'], 'complete_independent_original_gls_case')
        self.assertEqual(proof['key'], self.key)
        self.assertEqual(len(proof['frames']), 121)
        self.assertEqual(len(proof['independent_raw_arithmetic']), 121)
        self.assertEqual(proof['original_rgb8_frames_verified'], 49)
        self.assertEqual(proof['original_anchor_float32_frames_verified'], 25)
        self.assertEqual(proof['native_videos_verified'], 6)
        self.assertTrue(all(proof[flag] for flag in review.FLAGS))
        self.assertFalse(proof['native_float32_image_archives_claimed'])
        self.assertFalse(proof['artifact_free_claim'])
        self.assertEqual(proof['source_hashes'], self.native_report['source_hashes'])
        summary = proof['summary']
        self.assertTrue(summary['regression_detected'])
        self.assertEqual(summary['applied_pixel_occurrences'], 384)
        self.assertEqual(summary['changed_pixel_occurrences'], 4)
        self.assertEqual(summary['applied_bad'], 4)
        self.assertEqual(summary['applied_max_error'], 8.)
        self.assertEqual(summary['source_anchors'],
            [dict(source_id=i, original_export_exact=True) for i in range(49)])
        for index, (row, raw) in enumerate(zip(proof['frames'], proof['independent_raw_arithmetic'], strict=True)):
            self.assertEqual(row, {k: v for k, v in self.native_report['frames'][index].items() if k != 'error_map'})
            self.assertEqual(raw['screen_pixels_verified'], 20)
            self.assertEqual(raw['selected_pixels_verified'], 0 if index % 5 == 0 else 4)
            self.assertEqual(raw['expected_image_sha256'], raw['actual_image_sha256'])
            self.assertEqual(raw['expected_error_sha256'], raw['actual_error_sha256'])
            self.assertEqual(raw['expected_support_sha256'], raw['actual_support_sha256'])
            self.assertEqual(raw['original_anchor_exact'], index % 5 == 0)
        for variant in ('exports', 'previews'):
            self.assertEqual(set(proof['media'][variant]), {'original', 'result', 'comparison'})
            for role, item in proof['media'][variant].items():
                self.assertEqual(item['frames'], 49 if role == 'original' else 121)
                self.assertTrue(item['exact_rational_clock'])
                self.assertEqual(item['decoded_pixel_sha256'], self.native_report[variant][role]['decoded_pixel_sha256'])
        self.assertEqual(sum(v['frames'] for roles in proof['media'].values() for v in roles.values()), 582)
        review.verify_case_proof(self.proof_path(), proof, self.key, self.native_report)

    def test_bound_map_corruption_fails_without_proof(self):
        path = self.native/'maps'/'00000.npz'
        path.write_bytes(path.read_bytes()+b' corrupt bound output')
        with self.assertRaises(ValueError):
            self.inspect()
        self.assertFalse(self.proof_path().exists())

    def test_rebound_wrong_error_map_rejected_by_independent_math(self):
        self.rebind_map(1, lambda arrays: arrays['error'].__setitem__((0, 0), .25))
        with self.assertRaisesRegex(ValueError, 'error map'):
            self.inspect()
        self.assertFalse(self.proof_path().exists())

    def test_rebound_wrong_support_map_rejected(self):
        self.rebind_map(1, lambda arrays: arrays['known'].__setitem__((0, 8), False))
        with self.assertRaisesRegex(ValueError, 'saved support'):
            self.inspect()
        self.assertFalse(self.proof_path().exists())

    def test_rebound_wrong_rgb_hash_cannot_hide_behind_valid_error_map(self):
        self.native_report['frames'][1]['current_sha256'] = '0'*64
        self.rebind_report()
        with self.assertRaisesRegex(ValueError, 'frame row'):
            self.inspect()
        self.assertFalse(self.proof_path().exists())

    def test_rebound_wrong_canonical_coefficients_rejected(self):
        item = self.native_report['canonical_files']['a']
        path = self.native/item['path']
        with np.load(path, allow_pickle=False) as archive:
            values = {name: archive[name] for name in archive.files}
        values['alpha'][0, 8] = .625
        np.savez_compressed(path, **values)
        item['sha256'] = sha(path)
        self.pack['bindings'][str(path)] = sha(path)
        self.rebind_report()
        with self.assertRaisesRegex(ValueError, 'canonical archive'):
            self.inspect()
        self.assertFalse(self.proof_path().exists())

    def test_rebound_preview_with_wrong_real_clock_is_rejected(self):
        item = self.native_report['previews']['original']
        path = Path(item['path'])
        path.write_bytes(Path(self.native_report['previews']['result']['path']).read_bytes())
        item['file_sha256'] = sha(path)
        self.pack['bindings'][str(path)] = sha(path)
        self.rebind_report()
        with self.assertRaises(ValueError):
            self.inspect()
        self.assertFalse(self.proof_path().exists())

    def test_false_preview_decoded_digest_is_checked_against_actual_frames(self):
        self.native_report['previews']['result']['decoded_pixel_sha256'] = '0'*64
        self.rebind_report()
        with self.assertRaises(ValueError):
            self.inspect()
        self.assertFalse(self.proof_path().exists())

    def test_native_aggregate_cannot_disagree_with_full_frame_replay(self):
        self.native_report['changed_pixel_occurrences'] = 5
        self.rebind_report()
        with self.assertRaisesRegex(ValueError, 'aggregation'):
            self.inspect()
        self.assertFalse(self.proof_path().exists())

    def test_short_extra_and_trailing_failed_streams_never_publish(self):
        good = list(self.frames)
        for name, frames in (('short', good[:-1]), ('extra', good+[good[-1]])):
            with self.subTest(name=name):
                self.output = self.root/name
                self.frames = frames
                with self.assertRaises(ValueError):
                    self.inspect()
                self.assertFalse(self.proof_path().exists())
        self.output = self.root/'trailing'

        def trailing(*args):
            yield from good
            raise ValueError('trailing accepted replay failure')

        with self.assertRaisesRegex(ValueError, 'trailing accepted replay'):
            self.inspect(pairs=trailing)
        self.assertFalse(self.proof_path().exists())

    def test_late_bound_source_mutation_never_publishes(self):
        def changed(*args):
            yield from self.frames
            self.source_marker.write_bytes(self.source_marker.read_bytes()+b' changed')

        with self.assertRaises(ValueError):
            self.inspect(pairs=changed)
        self.assertFalse(self.proof_path().exists())

    def test_late_stage_array_mutation_never_publishes(self):
        def changed(*args):
            yield from self.frames
            self.stage['drawings']['a']['alpha'][0, 8] = .625

        with self.assertRaisesRegex(ValueError, 'stage changed'):
            self.inspect(pairs=changed)
        self.assertFalse(self.proof_path().exists())

    def test_fresh_source_receipt_and_outer_binding_omissions_refused(self):
        receipt = self.pack['source_preflights'][self.key]
        receipt['target_access'] = True
        with self.assertRaisesRegex(ValueError, 'source replay'):
            self.inspect()
        self.assertFalse(self.pair_calls)
        receipt['target_access'] = False
        del self.pack['bindings'][str(self.native/'maps'/'00000.npz')]
        with self.assertRaisesRegex(ValueError, 'outer binding'):
            self.inspect()
        self.assertFalse(self.pair_calls)
        self.assertFalse(self.proof_path().exists())

    def test_corrupt_independent_leaf_proof_refused_before_publication(self):
        class WrongProof:
            def __init__(self, *args, **kwargs):
                self.actual = OriginalGLSReviewMath(*args, **kwargs)
                self.canonical_hashes = self.actual.canonical_hashes

            def review(self, *args, **kwargs):
                value = self.actual.review(*args, **kwargs)
                value['proof']['selected_pixels_verified'] += 1
                return value

        with self.assertRaisesRegex(ValueError, 'arithmetic proof'):
            self.inspect(math_factory=WrongProof)
        self.assertFalse(self.proof_path().exists())

    def test_case_proof_rejects_aggregate_media_arithmetic_and_false_success(self):
        proof = self.inspect()
        for kind in ('aggregate', 'media_count', 'media_hash', 'arithmetic', 'frames', 'flag', 'source'):
            bad = deepcopy(proof)
            if kind == 'aggregate':
                bad['summary']['changed_pixel_occurrences'] += 1
            elif kind == 'media_count':
                bad['media']['previews']['original']['frames'] = 48
            elif kind == 'media_hash':
                bad['media']['exports']['result']['decoded_pixel_sha256'] = '0'*64
            elif kind == 'arithmetic':
                bad['independent_raw_arithmetic'][1]['selected_arithmetic_verified'] = False
            elif kind == 'frames':
                bad['frames'].pop()
            elif kind == 'flag':
                bad['full_error_and_support_maps_verified'] = False
            else:
                bad['source_hashes']['0'] = '0'*64
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                review.verify_case_proof(None, bad, self.key, self.native_report)
        changed = deepcopy(proof)
        changed['summary']['applied_bad'] += 1
        write_json(self.proof_path(), changed)
        with self.assertRaisesRegex(ValueError, 'disk body'):
            review.verify_case_proof(self.proof_path(), proof, self.key, self.native_report)

    def outer_fixture(self, proof):
        """Injected all12 labels reuse one toy proof only to test outer wiring."""
        keys = [spec['key'] for spec in specs(screen_shape=(2, 10))]
        inputs = dict(self.inputs, cases={key: self.inputs['cases'][self.key] for key in keys})
        trial = self.root/'trial'
        trial.mkdir()
        top_path = trial/'report.json'
        write_json(top_path, dict(status='complete_all12_original_gls_supported_ablation'))
        pack = dict(self.pack, trial=trial,
            reports={key: self.native_report for key in keys},
            summary={'regression_failed_cases': sorted(keys)})
        pack['bindings'] = dict(pack['bindings'], **{str(top_path): sha(top_path)})
        args = SimpleNamespace(trial=trial, trial_sha256=sha(top_path), out=self.root/'outer-review')
        calls = dict(loader=0, binder=0, inspector=[])

        def loader():
            calls['loader'] += 1
            return inputs

        def binder(path, digest, supplied):
            calls['binder'] += 1
            self.assertEqual(path, trial)
            self.assertEqual(digest, args.trial_sha256)
            self.assertIs(supplied, inputs)
            return pack

        def inspector(supplied, bound, key, output):
            self.assertIs(supplied, inputs)
            self.assertIs(bound, pack)
            self.assertTrue((output/'inputs-frozen.json').is_file())
            calls['inspector'].append(key)
            value = deepcopy(proof)
            value['key'] = key
            write_json(output/(key+'.json'), value)
            return value

        return args, inputs, pack, calls, loader, binder, inspector

    def test_outer_runner_loads_and_binds_once_keeps_all12_quality_failures(self):
        proof = self.inspect()
        args, inputs, pack, calls, loader, binder, inspector = self.outer_fixture(proof)
        report = review.run(args, input_loader=loader, binder=binder, inspector=inspector)
        self.assertEqual(calls['loader'], 1)
        self.assertEqual(calls['binder'], 1)
        self.assertEqual(calls['inspector'], sorted(inputs['cases']))
        self.assertEqual(report['cases_with_regressions'], sorted(inputs['cases']))
        self.assertEqual(len(report['cases']), 12)
        self.assertEqual(report['full_float32_frames_verified'], 1452)
        self.assertEqual(report['native_videos_verified'], 72)
        self.assertFalse(report['automatically_promoted'])
        self.assertFalse(report['artifact_free_claim'])
        self.assertEqual(read(args.out/'report.json'), report)

    def test_outer_runner_refuses_missing_disk_proof_and_late_input_mutation(self):
        proof = self.inspect()
        args, inputs, pack, calls, loader, binder, inspector = self.outer_fixture(proof)

        def no_disk(supplied, bound, key, output):
            value = deepcopy(proof)
            value['key'] = key
            return value

        with self.assertRaises((ValueError, FileNotFoundError)):
            review.run(args, input_loader=loader, binder=binder, inspector=no_disk)
        self.assertFalse((args.out/'report.json').exists())
        args.out = self.root/'outer-late-mutation'

        def changed(supplied, bound, key, output):
            value = inspector(supplied, bound, key, output)
            if key == sorted(inputs['cases'])[-1]:
                self.source_marker.write_bytes(self.source_marker.read_bytes()+b' late')
            return value

        with self.assertRaises(ValueError):
            review.run(args, input_loader=loader, binder=binder, inspector=changed)
        self.assertFalse((args.out/'report.json').exists())


if __name__ == '__main__':
    unittest.main()
