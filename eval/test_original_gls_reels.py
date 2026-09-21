"""Tiny presenter graphs and real small H264 stream-copy controls.

Synthetic completed numerical receipts are the explicit trust substitute.
Only comparison previews have real codec contents; other media/map entries
test association and file hashing, not numerical review or archive validity.
"""
from copy import deepcopy
from fractions import Fraction
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import av
import numpy as np

from probes import original_gls_reels as reels


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True, allow_nan=False))


def encode(path, color, *, frames=121, rate=60):
    with av.open(str(path), 'w') as container:
        stream = container.add_stream('libx264', rate=rate)
        stream.width, stream.height, stream.pix_fmt = 20, 50, 'yuv420p'
        stream.codec_context.thread_count = 1
        stream.options = dict(preset='ultrafast', crf='18', bf='0')
        for index in range(frames):
            pixels = np.full((50, 20, 3), color, dtype=np.uint8)
            pixels[5:12, 2:8, 1] = (index*3+color) % 255
            frame = av.VideoFrame.from_ndarray(pixels, format='bgr24')
            frame.pts, frame.time_base = index, Fraction(1, rate)
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


class Fixture:
    def __init__(self, root, clips):
        self.root, self.trial, self.review = root, root/'trial', root/'independent'
        self.native, self.proofs, self.source_inputs = {}, {}, {}
        self.policy = dict(schema='all12_original_gls_supported_region_ablation_v1')
        for path in (self.trial/'suite-design.json', self.trial/'all-sources-frozen.json',
                self.trial/'review'/'audit-inputs-frozen.json',
                *(self.trial/'source-preflight'/(key+'.json') for key in sorted(reels.KEYS))):
            put(path, dict(synthetic_metadata_trust_substitute=True))
            self.source_inputs[str(path)] = reels.media.sha256(path)
        for ordinal, key in enumerate(sorted(reels.KEYS)):
            folder = self.trial/'review'/key
            folder.mkdir(parents=True)
            scene, condition = key.rsplit('-', 1)
            bad = int(key in ('entry-clean', 'coast-grain'))
            native = dict(status='complete', scene_id=scene, condition=condition, role='regression',
                policy=deepcopy(self.policy), clock=deepcopy(reels.CLOCK), corpus_sha256='1'*64,
                regression_policy={'synthetic_fixed_policy': True}, applied_pixel_occurrences=96,
                changed_pixel_occurrences=bad, applied_bad=bad,
                baseline_comparison=dict(current_bad=bad, current_unknown=1),
                reference_comparison=dict(current_bad=bad, current_unknown=1),
                regression_detected=bool(bad),
                source_hashes={str(i): '2'*64 for i in range(49)},
                original_gls_array_hashes={art: {'premultiplied': '3'*64} for art in ('a', 'b')},
                canonical_files={}, frames=[], exports={}, previews={})
            for art in ('a', 'b'):
                name = 'current-'+art+'.npz'
                (folder/name).write_bytes(b'synthetic canonical registry only')
                native['canonical_files'][art] = dict(path=name, sha256=reels.media.sha256(folder/name))
            (folder/'maps').mkdir()
            for index in range(121):
                name = f'maps/{index:05d}.npz'
                (folder/name).write_bytes(b'synthetic map registry only')
                native['frames'].append(dict(output_index=index,
                    error_map=dict(path=name, sha256=reels.media.sha256(folder/name))))
            for role in reels.ROLES:
                count, rate = (49, 24) if role == 'original' else (121, 60)
                h, w = (50, 20) if role == 'comparison' else (2, 10)
                raw_path, preview_path = folder/(role+'-rgb8.mp4'), folder/(role+'-preview.mp4')
                raw_path.write_bytes((key+role+' synthetic RGB8 media trust substitute').encode())
                if role == 'comparison':
                    clip, pixel_hash = clips[ordinal]
                    shutil.copyfile(clip, preview_path)
                else:
                    preview_path.write_bytes((key+role+' synthetic preview trust substitute').encode())
                    pixel_hash = '4'*64
                raw = dict(path=str(raw_path), frames=count, rate=str(rate), height=h, width=w,
                    codec='h264', pixel_format='gbrp', file_sha256=reels.media.sha256(raw_path),
                    decoded_pixel_sha256='5'*64, input_pixel_sha256='5'*64, decoded_pixels_exact=True)
                preview = dict(path=str(preview_path), frames=count, rate=str(rate), height=h, width=w,
                    codec='h264', pixel_format='yuv420p', file_sha256=reels.media.sha256(preview_path),
                    decoded_pixel_sha256=pixel_hash, decoded_pixels_exact=False,
                    source=str(raw_path), source_file_sha256=raw['file_sha256'],
                    source_decoded_pixel_sha256=raw['decoded_pixel_sha256'],
                    frame_count_preserved=True, timing_preserved=True)
                native['exports'][role], native['previews'][role] = raw, preview
            proof = dict(status='complete_independent_original_gls_case', key=key,
                native_videos_verified=6, original_rgb8_frames_verified=49,
                original_anchor_float32_frames_verified=25, accepted_v26_replays=1,
                artifact_free_claim=False, frames=[{} for _ in range(121)],
                independent_raw_arithmetic=[{} for _ in range(121)],
                source_hashes=native['source_hashes'], original_stage_array_hashes=native['original_gls_array_hashes'],
                summary={name: deepcopy(native[name]) for name in ('applied_pixel_occurrences',
                    'changed_pixel_occurrences', 'applied_bad', 'baseline_comparison',
                    'reference_comparison', 'regression_detected')},
                media={variant: {role: dict(frames=item['frames'],
                    decoded_pixel_sha256=item['decoded_pixel_sha256'], exact_rational_clock=True)
                    for role, item in native[variant].items()} for variant in ('exports', 'previews')},
                **{name: True for name in reels.CASE_FLAGS})
            self.native[key], self.proofs[key] = native, proof
        self.publish()

    def publish(self):
        outputs, cases, proof_entries, proof_bindings = {}, {}, {}, {}
        for key, native in self.native.items():
            folder = self.trial/'review'/key
            path = folder/'report.json'
            put(path, native)
            own = {str(path): reels.media.sha256(path)}
            for item in native['canonical_files'].values():
                own[str(folder/item['path'])] = item['sha256']
            for row in native['frames']:
                own[str(folder/row['error_map']['path'])] = row['error_map']['sha256']
            for variant in ('exports', 'previews'):
                for item in native[variant].values():
                    own[item['path']] = item['file_sha256']
            outputs.update(own)
            cases[key] = dict(report_path=key+'/report.json', report_sha256=own[str(path)],
                applied_pixel_occurrences=native['applied_pixel_occurrences'],
                changed_pixel_occurrences=native['changed_pixel_occurrences'],
                reference_comparison=native['reference_comparison'], regression_detected=native['regression_detected'])
            proof = self.proofs[key]
            proof['case_bindings'] = own
            proof_path = self.review/(key+'.json')
            put(proof_path, proof)
            proof_sha = reels.media.sha256(proof_path)
            proof_bindings[str(proof_path)] = proof_sha
            proof_entries[key] = dict(path=str(proof_path), sha256=proof_sha,
                applied_pixels=native['applied_pixel_occurrences'], changed_pixels=native['changed_pixel_occurrences'],
                applied_bad=native['applied_bad'], current_bad=native['baseline_comparison']['current_bad'],
                current_unknown=native['baseline_comparison']['current_unknown'], regression_detected=native['regression_detected'])
        failures = sorted(key for key, row in self.native.items() if row['regression_detected'])
        summary = dict(status=reels.NATIVE_STATUS, policy=self.policy, cases=cases, corpus_sha256='1'*64,
            regression_policy={'synthetic_fixed_policy': True}, source_preservation_failed_cases=[],
            all_inputs_unchanged=True, all12_sources_before_targets=True, independent_native_review_required=True,
            automatically_promoted=False, input_bindings=self.source_inputs, verified_output_bindings=outputs,
            regression_failed_cases=failures)
        summary_path = self.trial/'review'/'report.json'
        put(summary_path, summary)
        top = dict(summary, review_report=dict(path=str(summary_path), sha256=reels.media.sha256(summary_path)))
        put(self.trial/'report.json', top)
        self.native_sha = reels.media.sha256(self.trial/'report.json')
        initial = dict(self.source_inputs, **outputs,
            **{str(self.trial/'report.json'): self.native_sha, str(summary_path): reels.media.sha256(summary_path)})
        freeze_path = self.review/'inputs-frozen.json'
        put(freeze_path, dict(status='all12_native_source_graphs_and_outputs_bound_before_review_replay',
            trial=str(self.trial), trial_report_sha256=self.native_sha, accepted_input_loader_calls=1, bindings=initial))
        independent = dict(status=reels.REVIEW_STATUS, trial=str(self.trial), trial_report_sha256=self.native_sha,
            cases=proof_entries, cases_with_regressions=failures, full_float32_frames_verified=1452,
            error_support_maps_verified=1452, native_videos_verified=72, original_rgb8_frames_verified=588,
            coincident_original_float32_frames_verified=300, original_gls_models_verified=24,
            canonical_arrays_verified=120, accepted_v26_case_replays=12, accepted_input_loader_calls=1,
            all_native_source_graphs_bound_before_review=True, independent_chunked_original_gls_arithmetic=True,
            all_bound_files_unchanged=True, artifact_free_claim=False, automatically_promoted=False,
            bindings=dict(initial, **{str(freeze_path): reels.media.sha256(freeze_path)}, **proof_bindings))
        put(self.review/'report.json', independent)
        self.review_sha = reels.media.sha256(self.review/'report.json')

    def args(self, name='reels'):
        return SimpleNamespace(trial=self.trial, trial_sha256=self.native_sha,
            review=self.review, review_sha256=self.review_sha, out=self.root/name)

    def bind(self):
        return reels.bind_trial(self.trial, self.native_sha, self.review, self.review_sha)

    def mutate_review(self, mutate):
        path = self.review/'report.json'
        body = json.loads(path.read_text())
        mutate(body)
        put(path, body)
        self.review_sha = reels.media.sha256(path)


class OriginalGLSReelsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.shared = TemporaryDirectory()
        cls.addClassCleanup(cls.shared.cleanup)
        cls.clips = []
        for index in range(12):
            path = Path(cls.shared.name)/(str(index)+'.mp4')
            encode(path, 15+index*15)
            pixel_hash, _, _ = reels.media.decoded_digest(path, expect_frames=121)
            cls.clips.append((path, pixel_hash))

    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.fixture = Fixture(Path(self.temp.name), self.clips)

    def fake_assemble(self, entries, output, condition):
        """Publication ordering substitute; real codec behavior is tested below."""
        self.assertEqual([e['case'] for e in entries], [s+'-'+condition for s in reels.SCENE_ORDER])
        listing = output/(condition+'-inputs.txt')
        listing.write_text('synthetic assembler listing')
        path = output/(condition+'-reel.mp4')
        path.write_bytes(condition.encode())
        return dict(condition=condition, path=str(path), frames=726, pixels_match_inputs=True,
            decoded_pixel_sha256='8'*64, expected_pixel_sha256='8'*64,
            file_sha256=reels.media.sha256(path), listing=str(listing))

    def test_complete_bound_fixture_real_stream_copy_both_quality_failures_retained(self):
        report = reels.run(self.fixture.args())
        self.assertEqual(report['status'], 'complete_current_original_gls_reel_pair', report)
        self.assertTrue(report['complete_pair'])
        self.assertEqual(report['cases_with_regressions'], ['coast-grain', 'entry-clean'])
        self.assertEqual(report['reels_rehashed'], ['clean', 'grain'])
        self.assertFalse(report['artifact_free_claim'])
        self.assertFalse(report['numerical_review_rerun'])
        self.assertFalse(report['full_historical_graph_rehashed'])
        self.assertTrue(report['all_scoped_inputs_rechecked_after_pair'])
        for condition, item in report['reels'].items():
            self.assertEqual(item['frames'], 726)
            self.assertEqual(item['decoded_pixel_sha256'], item['expected_pixel_sha256'])
            self.assertEqual([row['case'] for row in item['inputs']], [s+'-'+condition for s in reels.SCENE_ORDER])
            self.assertEqual(reels.media.sha256(item['path']), item['file_sha256'])
        self.assertNotEqual(report['reels']['clean']['decoded_pixel_sha256'],
            report['reels']['grain']['decoded_pixel_sha256'])

    def test_explicit_root_pins_and_fresh_output_required(self):
        for field in ('trial_sha256', 'review_sha256'):
            args = self.fixture.args(field)
            setattr(args, field, '0'*64)
            result = reels.run(args, assembler=self.fake_assemble)
            self.assertFalse(result['complete_pair'])
            self.assertEqual(result['reels_assembled'], [])
            self.assertFalse(result['numerical_review_trusted'])
        args = self.fixture.args('occupied')
        args.out.mkdir()
        sentinel = args.out/'keep.txt'
        sentinel.write_text('preserve')
        with self.assertRaises(reels.Refused):
            reels.run(args)
        self.assertEqual(sentinel.read_text(), 'preserve')

    def test_incomplete_wrong_root_and_count_review_refused(self):
        mutations = (
            lambda b: b.update(status='partial'),
            lambda b: b.update(trial=str(self.fixture.root/'other')),
            lambda b: b.update(trial_report_sha256='0'*64),
            lambda b: b.update(native_videos_verified=71),
            lambda b: b['cases'].pop('platform-grain'),
            lambda b: b.update(cases_with_regressions=[]),
            lambda b: b.update(all_bound_files_unchanged=False),
        )
        for mutate in mutations:
            with self.subTest(mutate=mutate):
                self.fixture.publish()
                self.fixture.mutate_review(mutate)
                with self.assertRaises(reels.Refused):
                    self.fixture.bind()

    def test_incomplete_native_cannot_be_used_with_complete_review(self):
        path = self.fixture.trial/'report.json'
        original = json.loads(path.read_text())
        for field, value in (('status', 'in_progress'), ('cases', {})):
            body = deepcopy(original)
            body[field] = value
            put(path, body)
            self.fixture.native_sha = reels.media.sha256(path)
            with self.assertRaises(reels.Refused):
                self.fixture.bind()

    def test_current_case_media_source_and_policy_cannot_be_swapped(self):
        key, other = 'entry-clean', 'platform-clean'
        original = deepcopy(self.fixture.native[key])
        mutations = (
            lambda n: n['previews']['comparison'].update(path=self.fixture.native[other]['previews']['comparison']['path']),
            lambda n: n['previews']['comparison'].update(source=self.fixture.native[other]['exports']['comparison']['path']),
            lambda n: n['previews']['comparison'].update(source_file_sha256='0'*64),
            lambda n: n.update(policy={'schema': 'wrong'}),
            lambda n: n.update(scene_id='platform'),
            lambda n: n['previews']['original'].update(rate='60'),
            lambda n: n['previews']['comparison'].update(height=48),
        )
        for mutate in mutations:
            with self.subTest(mutate=mutate):
                self.fixture.native[key] = deepcopy(original)
                mutate(self.fixture.native[key])
                self.fixture.publish()
                with self.assertRaises(reels.Refused):
                    self.fixture.bind()

    def test_review_proof_media_and_final_graph_are_required(self):
        key = 'entry-clean'
        original = deepcopy(self.fixture.proofs[key])
        for mutate in (
                lambda p: p.update(key='platform-clean'),
                lambda p: p.update(full_selection_and_arithmetic_verified=False),
                lambda p: p['media']['previews']['comparison'].update(decoded_pixel_sha256='0'*64),
                lambda p: p['media']['exports'].pop('result'),
                lambda p: p.update(summary={}),
                lambda p: p['frames'].pop()):
            with self.subTest(mutate=mutate):
                self.fixture.proofs[key] = deepcopy(original)
                mutate(self.fixture.proofs[key])
                self.fixture.publish()
                with self.assertRaises(reels.Refused):
                    self.fixture.bind()
        self.fixture.proofs[key] = original
        self.fixture.publish()
        path = self.fixture.review/(key+'.json')
        self.fixture.mutate_review(lambda b: b['bindings'].pop(str(path)))
        with self.assertRaises(reels.Refused):
            self.fixture.bind()

    def test_no_missing_output_or_extra_freeze_leaf_can_be_hidden(self):
        path = str(self.fixture.trial/'review'/'entry-clean'/'maps'/'00000.npz')
        self.fixture.mutate_review(lambda b: b['bindings'].pop(path))
        with self.assertRaises(reels.Refused):
            self.fixture.bind()
        self.fixture.publish()
        self.fixture.mutate_review(lambda b: b['bindings'].update({str(self.fixture.root/'extra'): '9'*64}))
        with self.assertRaises(reels.Refused):
            self.fixture.bind()

    def test_scoped_media_and_proof_files_are_rehashed(self):
        for path in (Path(self.fixture.native['entry-clean']['exports']['original']['path']),
                self.fixture.review/'coast-grain.json'):
            with self.subTest(path=path):
                original = path.read_bytes()
                path.write_bytes(original+b' changed')
                with self.assertRaises(reels.Refused):
                    self.fixture.bind()
                path.write_bytes(original)

    def test_real_decode_rejects_false_pixel_hash_short_clock_and_geometry(self):
        pack = self.fixture.bind()
        entries = [pack['entries'][scene+'-clean'] for scene in reels.SCENE_ORDER]
        original = deepcopy(entries)
        entries[0]['decoded_pixel_sha256'] = '0'*64
        with self.assertRaises(reels.Refused):
            reels.media.assemble(entries, self.fixture.root, 'clean')
        for name, count, rate in (('short', 120, 60), ('long', 122, 60), ('clock', 121, 30)):
            with self.subTest(name=name):
                path = self.fixture.root/(name+'.mp4')
                encode(path, 30, frames=count, rate=rate)
                with self.assertRaises(reels.Refused):
                    reels.media.decoded_digest(path, expect_frames=121)
        with self.assertRaises(reels.Refused):
            reels.media.decoded_digest(original[0]['path'], expect_frames=121,
                expect_geometry=dict(original[0]['geometry'], width=22))
        with self.assertRaises(reels.Refused):
            reels.media.assemble(original[::-1], self.fixture.root, 'clean')

    def test_pixel_identity_catches_wrong_stream_copy_order(self):
        pack = self.fixture.bind()
        entries = [pack['entries'][scene+'-clean'] for scene in reels.SCENE_ORDER]

        def wrong_order(command, **kwargs):
            listing = Path(command[command.index('-i')+1])
            listing.write_text(''.join(reversed(listing.read_text().splitlines(keepends=True))))
            return reels.media.subprocess.run(command, **kwargs)

        with self.assertRaisesRegex(reels.Refused, 'reel pixels differ'):
            reels.media.assemble(entries, self.fixture.root, 'clean', runner=wrong_order)

    def test_late_input_and_freeze_mutations_refuse_completion(self):
        for name in ('media', 'proof', 'freeze', 'producer', 'listing'):
            with self.subTest(name=name):
                args = self.fixture.args('late-'+name)
                touched = []

                def change(entries, output, condition):
                    result = self.fake_assemble(entries, output, condition)
                    if condition == 'grain':
                        path = dict(media=Path(self.fixture.native['entry-clean']['previews']['comparison']['path']),
                            proof=self.fixture.review/'entry-clean.json', freeze=output/'inputs-frozen.json',
                            producer=output/'producers'/reels.PRODUCERS[0], listing=output/'clean-inputs.txt')[name]
                        touched.append((path, path.read_bytes()))
                        path.write_bytes(path.read_bytes()+b' late mutation')
                    return result

                result = reels.run(args, assembler=change)
                self.assertFalse(result['complete_pair'])
                self.assertFalse(result['reel_hashes_rechecked_after_pair'])
                self.assertEqual(set(result['present_reels']), {'clean', 'grain'})
                for path, value in touched:
                    path.write_bytes(value)

    def test_late_clean_or_grain_output_changes_never_claim_full_recheck(self):
        for changed in ('clean', 'grain'):
            with self.subTest(changed=changed):
                def change(entries, output, condition):
                    result = self.fake_assemble(entries, output, condition)
                    if condition == 'grain':
                        path = output/(changed+'-reel.mp4')
                        path.write_bytes(b'late corrupt reel')
                    return result

                result = reels.run(self.fixture.args('output-'+changed), assembler=change)
                self.assertFalse(result['complete_pair'])
                self.assertFalse(result['reel_hashes_rechecked_after_pair'])
                self.assertEqual(result['reels_rehashed'], [] if changed == 'clean' else ['clean'])

    def test_partial_missing_and_failed_stream_copy_outputs_are_accounted(self):
        for kind in ('exception', 'missing', 'unreturned'):
            with self.subTest(kind=kind):
                def failure(entries, output, condition):
                    if condition == 'grain' and kind == 'exception':
                        raise RuntimeError('synthetic stream-copy failure')
                    result = self.fake_assemble(entries, output, condition)
                    if condition == 'grain' and kind == 'missing':
                        (output/'clean-reel.mp4').unlink()
                    if condition == 'grain' and kind == 'unreturned':
                        raise reels.Refused('synthetic post-copy decode failure')
                    return result

                result = reels.run(self.fixture.args('partial-'+kind), assembler=failure)
                self.assertFalse(result['complete_pair'])
                self.assertFalse(result['reel_hashes_rechecked_after_pair'])
                expected = {'clean'} if kind == 'exception' else {'grain'} if kind == 'missing' else {'clean', 'grain'}
                self.assertEqual(set(result['present_reels']), expected)
                self.assertEqual(set(result['reels_assembled']), {'clean', 'grain'} if kind == 'missing' else {'clean'})


if __name__ == '__main__':
    unittest.main()
