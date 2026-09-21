"""Small metadata graphs exercise the loader without source/render access."""
from contextlib import ExitStack, contextmanager
import copy
from fractions import Fraction
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from probes import identity_trial_inputs as subject


KEYS = {scene+'-'+condition for scene in subject.SCENES for condition in ('clean', 'grain')}


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True))
    return subject.sha(path)


def fixture(root):
    accepted, previous, collection = root/'v25', root/'v24', root/'collection'
    independent = root/'diagnostics/independent-v1/report.json'
    base_bindings, producers, snapshot_bindings = {}, {}, {}
    for name in ('old.py', 'new.py'):
        producers[name] = write(root/name, dict(name=name))
        copied = accepted/'producers'/name
        write(copied, dict(name=name))
        snapshot_bindings.update({str(root/name): producers[name], str(copied): producers[name]})
    base_bindings[str(root/'old.py')] = producers['old.py']
    base_references, base_reference_bindings = {}, {}
    for stage in ('v16', 'v21', 'v23', 'v24'):
        path = root/stage/'review/report.json'
        digest = write(path, dict(stage=stage))
        base_references[stage] = {key: (path, {}) for key in KEYS}
        base_reference_bindings[str(path)] = digest
    base_bindings.update(base_reference_bindings)
    source_hashes = {str(i): str(i).zfill(64) for i in range(49)}
    roster = {str(i): 'a' if i < 24 else 'b' for i in range(49)}
    cases, opaque, preflight = {}, {}, {}
    for key in sorted(KEYS):
        cases[key] = (root/key/'context.json', dict(source_roster=roster), None, None, None, None,
            root/key/'fit.json', dict(source_hashes=source_hashes, fixture_kwargs=dict(key=key)))
        files, evidence_bindings = {}, {}
        for art in ('a', 'b'):
            files[art] = {}
            for role in ('evidence', 'report', 'canonical_input'):
                path = collection/key/(art+'-'+role+'.json')
                digest = write(path, dict(key=key, art=art, role=role))
                files[art][role] = dict(path=path.name, sha256=digest)
                base_bindings[str(path)] = digest
                if role != 'canonical_input':
                    evidence_bindings[str(path)] = digest
        path = collection/key/'report.json'
        digest = write(path, dict(files=files))
        base_bindings[str(path)] = evidence_bindings[str(path)] = digest
        opaque[key] = dict(key=key, report_path=str(path), report_sha256=digest,
            summaries={art: dict(proposal_pixels=0) for art in ('a', 'b')})
        row = dict(status='complete_source_only_replay', key=key, inherited_passes=7, opaque_passes=3,
            source_hashes=source_hashes, source_roster=roster, query_target_access=False,
            evidence_bindings=evidence_bindings, original_frames_per_pass=49,
            proposal_pixels=dict(a=0, b=0))
        path = accepted/'source-preflight'/(key+'.json')
        preflight[key] = dict(path=str(path), sha256=write(path, row), report=row)
    inputs = dict(cases=cases, opaque_cases=opaque, references=base_references,
        reference_bindings=base_reference_bindings, bindings=base_bindings,
        producers={'old.py': producers['old.py']}, corpus_sha256='c'*64)
    design_path = accepted/'suite-design.json'
    design = dict(status='frozen_before_source_replay_or_query', policy=subject.accepted_runner.POLICY,
        accepted_run=str(previous), source_collection=str(collection), corpus_sha256='c'*64,
        cases=sorted(KEYS), input_bindings=base_bindings, producers=producers,
        all_twelve_candidates_fixed_before_target=True)
    design_sha = write(design_path, design)
    marker_path = accepted/'all-sources-replayed.json'
    marker = dict(status='complete_before_any_query', policy=subject.accepted_runner.POLICY,
        cases=preflight, suite_design_sha256=design_sha, original_replay_occurrences=5880,
        all49_originals_all12_cases=True)
    marker_sha = write(marker_path, marker)
    audit_files = subject.merge_bindings(base_bindings, {str(design_path): design_sha,
        str(marker_path): marker_sha}, {row['path']: row['sha256'] for row in preflight.values()})
    audit_path = accepted/'review/audit-inputs-frozen.json'
    audit = dict(status='frozen_before_any_query', policy=subject.accepted_runner.POLICY,
        files=audit_files, reference_files=base_reference_bindings, producers=producers,
        regression_policy=subject.REGRESSION_POLICY, video_requested=True, all_twelve_sources_replayed=True)
    audit_sha = write(audit_path, audit)
    native_cases, references, reference_bindings, outputs = {}, {}, {}, {}
    for key in sorted(KEYS):
        scene, condition = key.rsplit('-', 1)
        report = dict(status='complete', scene_id=scene, condition=condition, policy=subject.accepted_runner.POLICY,
            baseline_comparison=dict(support_gained=0), reference_comparison=dict(support_gained=0),
            regression_detected=False, regression_reasons=[], full_render_supported=False, worst=dict(maximum=0),
            added_pixel_occurrences=0, added_nonzero_error=0, added_max_error=None, added_exactness_failed=False,
            added_source_anchor_occurrences=0, added_intermediate_occurrences=0,
            added_by_time={name: dict(pixel_occurrences=0, nonzero_error=0, maximum_error=None)
                for name in ('source_anchor', 'intermediate')}, canonical_coefficients_unchanged=True,
            accepted_supported_output_exact=True, grain_pixels_and_support_unchanged=True,
            all49_original_sources_verified=True, all121_accepted_frames_consumed=True,
            exports={}, previews={})
        local_outputs = {}
        for variant, suffix in (('exports', 'rgb8'), ('previews', 'preview')):
            for role in ('original', 'result', 'comparison'):
                path = accepted/'review'/key/(role+'-'+suffix+'.mp4')
                digest = write(path, dict(case=key, role=role, variant=variant))
                local_outputs[str(path)] = digest
                report[variant][role] = dict(path=str(path), file_sha256=digest, decoded_pixel_sha256=digest)
        path = accepted/'review'/key/'report.json'
        digest = write(path, report)
        local_outputs[str(path)] = reference_bindings[str(path)] = digest
        references[key] = path, report
        outputs.update(local_outputs)
        native_cases[key] = dict(report_path=key+'/report.json', report_sha256=digest,
            **{field: report[field] for field in subject.PACK_FIELDS})
    native_path = accepted/'review/report.json'
    native = dict(status='complete', candidate=str(accepted), reference=str(previous/'review'),
        policy=subject.accepted_runner.POLICY, regression_policy=subject.REGRESSION_POLICY,
        corpus_sha256='c'*64, audit_inputs_sha256=audit_sha, verified_output_bindings=outputs,
        cases_with_regressions=[], cases_with_nonexact_additions=[], cases=native_cases)
    native_digest = write(native_path, native)
    reference_bindings[str(native_path)] = native_digest
    required = subject.merge_bindings(audit_files, snapshot_bindings, reference_bindings, outputs,
        {str(audit_path): audit_sha})
    verifier_path = root/'diagnostics/reviewer-policy-v1/verifier-frozen.json'
    verifier_bindings, reviewer_snapshots = {}, {}
    path = root/'reviewer.py'
    digest = write(path, dict(reviewer=True))
    verifier_bindings[str(path)] = digest
    copied = verifier_path.parent/'producers/reviewer.py'
    reviewer_snapshots[str(copied)] = verifier_bindings[str(copied)] = write(copied, dict(reviewer=True))
    executables = {}
    for tool in ('ffmpeg', 'ffprobe'):
        path = root/'bin'/tool
        verifier_bindings[str(path)] = write(path, dict(tool=tool))
        executables[tool] = dict(path=str(path))
    verifier = dict(status='frozen_before_complete_native_outputs', run=str(accepted), cases=sorted(KEYS),
        expected_maps=1452, expected_videos=72, expected_reels=2, executables=executables,
        bindings=verifier_bindings, snapshots=reviewer_snapshots)
    bindings = subject.merge_bindings(required, verifier_bindings, {str(verifier_path): write(verifier_path, verifier)})
    frozen_path = independent.parent/'inputs-frozen.json'
    frozen = dict(status='bound_before_postrender_recount', review=str(accepted/'review'),
        reference=str(previous/'review'), bindings=copy.deepcopy(bindings))
    bindings[str(frozen_path)] = write(frozen_path, frozen)
    independent_cases = {}
    for key, (_, report) in references.items():
        detail = dict(scene_id=report['scene_id'], condition=report['condition'], frames_verified=121,
            frames=[dict(output_index=i) for i in range(121)], reference_counts=report['reference_comparison'],
            baseline_counts_report_aggregation_only=report['baseline_comparison'],
            added_by_time=report['added_by_time'], added_max_error=None, added_nonzero_error=0,
            strict_added_exactness_failed=False, regression_detected=False,
            canonical_array_bytes_equal=True, errors_outside_added_support_byte_equal=True,
            reported_source_anchor_flags_checked=49, coincident_source_rgb_hashes_matched=25,
            grain_maps_and_recorded_rgb_hashes_unchanged=key.endswith('-grain'))
        path = independent.parent/(key+'.json')
        bindings[str(path)] = write(path, detail)
        independent_cases[key] = dict(path=path.name, sha256=bindings[str(path)])
    records = []
    for key, (_, report) in references.items():
        for variant in ('exports', 'previews'):
            for role in ('original', 'result', 'comparison'):
                source = report[variant][role]
                count, rate = (49, 24) if role == 'original' else (121, 60)
                width, height = (3840, 1128) if role == 'comparison' else (1920, 1080)
                record = dict(case=key, role=role, variant=variant, path=source['path'],
                    file_sha256=source['file_sha256'], spec=dict(width=width, height=height,
                        frames=count, rate=rate, codec='h264', pixel_format='gbrp' if variant == 'exports' else 'yuv420p'),
                    decoded=dict(frames=count, rate=str(rate), width=width, height=height,
                        duration_rational=str(Fraction(count, rate)),
                        exact_rational_timestamps=[str(Fraction(i, rate)) for i in range(count)],
                        full_decode_count_matches=True, all_frame_dimensions_match=True))
                path = independent.parent/'all-exports'/(key+'-'+role+'-'+variant+'.json')
                bindings[str(path)] = write(path, record)
                records.append(dict(path=str(path), sha256=bindings[str(path)], frames=count))
    path = independent.parent/'all-exports/report.json'
    exports = dict(status='complete', videos_verified=72, decoded_frames_verified=6984,
        every_video_fully_decoded=True, every_frame_exact_clock_and_dimensions=True, videos=records)
    bindings[str(path)] = write(path, exports)
    export_item = dict(path=str(path), sha256=bindings[str(path)], videos_verified=72, decoded_frames_verified=6984)
    reel_sources, reel_outputs = {}, {}
    for condition in ('clean', 'grain'):
        sources, segments = [], []
        for index, scene in enumerate(subject.SCENES):
            key = scene+'-'+condition
            source = references[key][1]['previews']['comparison']
            sources.append(dict(scene_id=scene, case_id=key, path=source['path'],
                file_sha256=source['file_sha256'], expected_decoded_pixel_sha256=source['decoded_pixel_sha256']))
            segments.append(dict(scene_id=scene, frames=121, first_output_frame=index*121,
                last_output_frame=(index+1)*121-1, input_pixel_sha256=source['decoded_pixel_sha256'],
                output_pixel_sha256=source['decoded_pixel_sha256'], all_frames_array_equal=True,
                matches_completed_review_pixel_hash=True))
        path = accepted/'reels'/(condition+'-six-comparison-preview.mp4')
        bindings[str(path)] = write(path, dict(reel=condition))
        reel = dict(segments=segments, frames=726, rate='60', duration_rational='121/10',
            exact_timestamps=[str(Fraction(i, 60)) for i in range(726)], all_frames_array_equal=True,
            exact_rational_timestamps=True, input_pixel_sha256='d'*64, output_pixel_sha256='d'*64,
            reencoded=False, path=str(path), file_sha256=bindings[str(path)])
        path = accepted/'reels'/(condition+'-verification.json')
        bindings[str(path)] = write(path, reel)
        path = accepted/'reels'/(condition+'-six.ffconcat')
        bindings[str(path)] = write(path, dict(sources=sources))
        reel_sources[condition], reel_outputs[condition] = sources, reel
    path = accepted/'reels/inputs-frozen.json'
    bindings[str(path)] = write(path, dict(status='frozen', scene_order=list(subject.SCENES), sources=reel_sources))
    path = accepted/'reels/report.json'
    reels = dict(status='complete', current_candidate_only=True, complete_decoded_pixel_equality=True,
        scene_order=list(subject.SCENES), outputs=reel_outputs)
    bindings[str(path)] = write(path, reels)
    reel_item = dict(path=str(path), sha256=bindings[str(path)], outputs=reel_outputs)
    review = dict(status='complete', review=str(accepted/'review'), reference=str(previous/'review'),
        cases_with_regressions=[], cases_with_nonzero_added_error=[], all_added_support_exact=True,
        quality_passed=True, all_bound_files_unchanged=True, frames_verified=1452,
        canonical_arrays_verified=144, coincident_original_rgb_hashes_verified=300,
        grain_full_rgb_hashes_verified=726, bindings=bindings, cases=independent_cases,
        exports=export_item, reels=reel_item)
    pins = {str(native_path): native_digest, str(independent): write(independent, review)}
    return SimpleNamespace(root=root, accepted=accepted, previous=previous, collection=collection,
        independent=independent, inputs=inputs, design=design, marker=marker, audit=audit,
        native=native, review=review, refs=references, reference_bindings=reference_bindings,
        pins=pins, producers=producers, exports=exports, reels=reels, frozen=frozen, verifier=verifier)


@contextmanager
def stubs(data):
    def producer_bindings(directory, producers):
        return {str(root/name): digest for root in (data.root, directory/'producers')
            for name, digest in producers.items()}
    def reference(directory, cases, *, corpus_sha256):
        assert directory == data.accepted/'review'
        assert cases == {key: (row[6], row[7]) for key, row in data.inputs['cases'].items()}
        assert corpus_sha256 == data.inputs['corpus_sha256']
        return data.refs, data.reference_bindings
    def outputs(output, report, *, video_requested):
        assert video_requested is True
        return {path: digest for path, digest in data.native['verified_output_bindings'].items()
            if Path(path).parent == output}
    with ExitStack() as stack:
        stack.enter_context(patch.multiple(subject, ROOT=data.root, ACCEPTED=data.accepted,
            INDEPENDENT=data.independent, PINS=data.pins))
        stack.enter_context(patch.multiple(subject.previous, ACCEPTED=data.previous, COLLECTION=data.collection))
        stack.enter_context(patch.object(subject.previous, 'load_trial_inputs', return_value=data.inputs))
        stack.enter_context(patch.object(subject.accepted_runner, 'NEW_PRODUCERS', {'new.py'}))
        stack.enter_context(patch.object(subject, 'producer_bindings', side_effect=producer_bindings))
        stack.enter_context(patch.object(subject, 'verify_producers',
            side_effect=lambda directory, producers: subject.verify_files(producer_bindings(directory, producers))))
        stack.enter_context(patch.object(subject, 'verify_reference', side_effect=reference))
        stack.enter_context(patch.object(subject, 'verify_case_outputs', side_effect=outputs))
        stack.enter_context(patch('eval.regression_fixture.make_regression_case',
            side_effect=AssertionError('no source construction or query access in loader')))
        stack.enter_context(patch('subprocess.run', side_effect=AssertionError('no decode subprocess in loader')))
        yield


class IdentityTrialInputTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.data = fixture(Path(self.temp.name))

    def test_complete_pinned_load_extends_only_v25_and_preserves_inputs(self):
        data = self.data
        before = copy.deepcopy(data.inputs)
        with stubs(data):
            loaded = subject.load_trial_inputs()
        for name in ('cases', 'opaque_cases', 'corpus_sha256'):
            self.assertIs(loaded[name], data.inputs[name])
        self.assertEqual(data.inputs, before)
        self.assertEqual(set(loaded['references']), {'v16', 'v21', 'v23', 'v24', 'v25'})
        for stage in data.inputs['references']:
            self.assertIs(loaded['references'][stage], data.inputs['references'][stage])
        self.assertEqual(loaded['producers'], data.producers)
        subject.verify_files(loaded['bindings'])
        for item in data.marker['cases'].values():
            self.assertEqual(len(item['report']['evidence_bindings']), 5)
        self.assertTrue(any('canonical_input' in path for path in loaded['bindings']))

    def test_missing_or_wrong_pins_fail_before_inherited_loader(self):
        for path in tuple(self.data.pins):
            with self.subTest(path=path), stubs(self.data):
                original = self.data.pins.pop(path)
                with self.assertRaisesRegex(ValueError, 'fixed independently accepted'):
                    subject.load_trial_inputs()
                subject.previous.load_trial_inputs.assert_not_called()
                self.data.pins[path] = original

    def test_native_acceptance_failure_is_not_inherited(self):
        self.data.native['cases_with_nonexact_additions'] = ['entry-clean']
        path = self.data.accepted/'review/report.json'
        self.data.pins[str(path)] = write(path, self.data.native)
        with stubs(self.data), self.assertRaisesRegex(ValueError, 'native V25 acceptance'):
            subject.load_trial_inputs()

    def test_design_cannot_substitute_or_omit_inherited_bindings(self):
        self.data.design['input_bindings'] = dict(self.data.inputs['bindings'])
        self.data.design['input_bindings'].pop(next(iter(self.data.design['input_bindings'])))
        write(self.data.accepted/'suite-design.json', self.data.design)
        with stubs(self.data), self.assertRaisesRegex(ValueError, 'inherited acceptance/source closure'):
            subject._source_closure(self.data.inputs, self.data.native)

    def test_preflight_source_clock_passes_and_evidence_are_checked(self):
        item = self.data.marker['cases']['entry-clean']
        for field, value in (('inherited_passes', 6), ('query_target_access', True),
                ('source_hashes', {}), ('source_roster', {}), ('evidence_bindings', {}),
                ('proposal_pixels', {'a': 1, 'b': 0})):
            original = item['report'][field]
            item['report'][field] = value
            item['sha256'] = write(Path(item['path']), item['report'])
            write(self.data.accepted/'all-sources-replayed.json', self.data.marker)
            with self.subTest(field=field), stubs(self.data), self.assertRaisesRegex(ValueError, 'preflight differs'):
                subject._source_closure(self.data.inputs, self.data.native)
            item['report'][field] = original

    def test_missing_source_case_is_not_a_complete_preflight(self):
        self.data.marker['cases'].pop('entry-grain')
        write(self.data.accepted/'all-sources-replayed.json', self.data.marker)
        with stubs(self.data), self.assertRaises(ValueError):
            subject._source_closure(self.data.inputs, self.data.native)

    def test_extra_or_changed_native_producer_snapshot_is_refused(self):
        path = self.data.accepted/'producers/extra.py'
        write(path, {'extra': True})
        with stubs(self.data), self.assertRaisesRegex(ValueError, 'snapshot registry'):
            subject._source_closure(self.data.inputs, self.data.native)
        path.unlink()
        write(self.data.accepted/'producers/new.py', {'changed': True})
        with stubs(self.data), self.assertRaises(ValueError):
            subject._source_closure(self.data.inputs, self.data.native)

    def test_independent_acceptance_cannot_omit_native_binding(self):
        self.data.review['bindings'].pop(next(iter(self.data.native['verified_output_bindings'])))
        self.data.pins[str(self.data.independent)] = write(self.data.independent, self.data.review)
        with stubs(self.data), self.assertRaisesRegex(ValueError, 'omitted complete native closure'):
            subject.load_trial_inputs()

    def test_independent_reviewer_snapshot_corruption_is_detected(self):
        path = self.data.root/'diagnostics/reviewer-policy-v1/producers/reviewer.py'
        write(path, {'modified': True})
        with stubs(self.data), self.assertRaises(ValueError):
            subject.load_trial_inputs()

    def test_independent_map_detail_requires_exact_acceptance(self):
        path = self.data.independent.parent/'entry-grain.json'
        detail = subject.read(path)
        detail['added_nonzero_error'] = 1
        digest = write(path, detail)
        self.data.review['bindings'][str(path)] = digest
        self.data.review['cases']['entry-grain']['sha256'] = digest
        with stubs(self.data), self.assertRaisesRegex(ValueError, 'map acceptance'):
            subject._map_review(self.data.review, self.data.refs)

    def test_video_population_cannot_duplicate_a_role(self):
        self.data.exports['videos'][-1] = self.data.exports['videos'][0]
        path = Path(self.data.review['exports']['path'])
        digest = write(path, self.data.exports)
        self.data.review['exports']['sha256'] = self.data.review['bindings'][str(path)] = digest
        with stubs(self.data), self.assertRaisesRegex(ValueError, 'video population'):
            subject._media_review(self.data.review, self.data.refs)

    def test_video_record_cannot_rebind_foreign_source_or_wrong_clock(self):
        item = self.data.exports['videos'][0]
        path = Path(item['path'])
        original = subject.read(path)
        for failure in ('path', 'clock'):
            record = copy.deepcopy(original)
            if failure == 'path':
                record['path'] = str(self.data.previous/'old-preview.mp4')
            else:
                record['decoded']['exact_rational_timestamps'][1] = '0'
            digest = write(path, record)
            item['sha256'] = self.data.review['bindings'][str(path)] = digest
            parent = Path(self.data.review['exports']['path'])
            digest = write(parent, self.data.exports)
            self.data.review['exports']['sha256'] = self.data.review['bindings'][str(parent)] = digest
            with self.subTest(failure=failure), stubs(self.data), self.assertRaisesRegex(ValueError, 'video source/clock'):
                subject._media_review(self.data.review, self.data.refs)

    def test_reel_source_freeze_cannot_point_to_old_comparison(self):
        path = self.data.accepted/'reels/inputs-frozen.json'
        value = subject.read(path)
        value['sources']['clean'][0]['path'] = str(self.data.previous/'review/entry-clean/comparison-preview.mp4')
        self.data.review['bindings'][str(path)] = write(path, value)
        with stubs(self.data), self.assertRaisesRegex(ValueError, 'reel full current-only'):
            subject._media_review(self.data.review, self.data.refs)

    def test_reel_segments_must_match_current_preview_pixels(self):
        self.data.reels['outputs']['grain']['segments'][0]['output_pixel_sha256'] = '0'*64
        path = self.data.accepted/'reels/report.json'
        digest = write(path, self.data.reels)
        self.data.review['reels']['sha256'] = self.data.review['bindings'][str(path)] = digest
        with stubs(self.data), self.assertRaisesRegex(ValueError, 'reel segment/source'):
            subject._media_review(self.data.review, self.data.refs)

    def test_changed_last_video_file_fails_final_binding_check(self):
        path = Path(self.data.refs['platform-grain'][1]['previews']['comparison']['path'])
        write(path, {'changed bytes': True})
        with stubs(self.data), self.assertRaises(ValueError):
            subject.load_trial_inputs()


if __name__ == '__main__':
    unittest.main()
