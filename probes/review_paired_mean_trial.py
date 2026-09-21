"""Full paired-mean native replay review, with independent raw-mean arithmetic.

The accepted V26 stream and source membership join are deliberately reused and
identified as such. New float32 RGB is checked by a separately pinned raw-row
oracle, not by equality with an earlier candidate's RGB hashes.
"""
import argparse
from collections import Counter
from contextlib import ExitStack
from fractions import Fraction
import hashlib
import importlib.util
from pathlib import Path
import shutil
import sys
import time

import cv2
import numpy as np

from cadence.fable_grain_calibration import Document, summarize_group
from probes.accepted_context_stream import _plain
from probes.accepted_identity_stream import iter_accepted_identity
from probes.accepted_opaque_stream import iter_accepted_opaque
from probes.audit_occupancy_graph import array_sha, rgb8
from probes.audit_regression import REGRESSION_POLICY
from probes.opaque_trial_inputs import prepare_trial_case
from probes.paired_mean_audit import MEAN_ARRAYS
from probes.paired_mean_decisions import freeze_decisions
from probes.paired_mean_membership import PairedMeanMembership
from probes.paired_mean_sources import load_tables
from probes.paired_mean_trial_stage import FIELDS as MEMBERSHIP_FIELDS, SavedMembershipCandidate
from probes.regression_profile_stage import read, sha
from probes.review_bucket_pack import CASES, FIELDS as CANONICAL_FIELDS, recount, require, same_bytes
from probes.run_bucket_regression import freeze_producers, verify_files, verify_producers
from probes.run_null_component_regression import merge_bindings
from probes.run_paired_mean_trial import NEW_PRODUCERS as NATIVE_PRODUCERS, POLICY, POLICIES, verify_membership_item
from probes.run_regression import atomic_json


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = 'probes/review_paired_mean_trial_protocol.md'
NEW_PRODUCERS = {'probes/review_paired_mean_trial.py', 'eval/test_paired_mean_trial_review.py',
    PROTOCOL, 'probes/review_bucket_pack.py'}
ORACLE = ROOT/'work/regression/source-diagnostics/paired-mean-native-reviewer-v1/numerical_oracle.py'
ORACLE_REVIEW = ROOT/'work/regression/source-diagnostics/paired-mean-native-oracle-independent-review-v1/report.json'
ORACLE_REVIEW_SHA = 'b940b64f079f7920c5d69e48c38b9e9e806e74a36504a39ccc1cce1db1d185f5'
CLOCK = dict(source_fps=24, source_frames=49, output_fps=60, output_frames=121)
FAILURES = ('common_newly_bad', 'common_already_bad_amplified', 'newly_supported_bad', 'support_lost')
MAX_MEMORY = 16 << 30
MAX_OUTPUT = 512 << 20


def checked(path, expected):
    path = Path(path).resolve()
    verify_files({str(path): expected})
    return read(path)


def native_case_graph(path, report, key, name, inputs):
    """Exact native case/media roles, independently enumerated from their schema."""
    path = Path(path).resolve()
    scene, condition = key.rsplit('-', 1)
    require(report['status'] == 'complete' and report['scene_id'] == scene
        and report['condition'] == condition and report['role'] == 'regression'
        and report['clock'] == CLOCK and report['corpus_sha256'] == inputs['corpus_sha256']
        and report['regression_policy'] == REGRESSION_POLICY
        and report['policy'] == dict(POLICY, policy_name=name,
            threshold=inputs['policies'][name]['threshold']), 'native case identity, clock or policy differs')
    require(set(report['canonical_files']) == {'a', 'b'}
        and len(report['frames']) == 121, 'complete native canonical/frame registries required')
    result = {str(path): sha(path)}
    for art, item in report['canonical_files'].items():
        require(item['path'] == 'current-'+art+'.npz', 'canonical role or path differs')
        result[str(path.parent/item['path'])] = item['sha256']
    for index, row in enumerate(report['frames']):
        item = row['error_map']
        require(type(row['output_index']) is int and row['output_index'] == index
            and item['path'] == f'maps/{index:05d}.npz', 'ordered native map registry differs')
        result[str(path.parent/item['path'])] = item['sha256']
    h, w = inputs['cases'][key][7]['screen_shape']
    for variant in ('exports', 'previews'):
        require(set(report[variant]) == {'original', 'result', 'comparison'}, 'all six native videos required')
        for role, item in report[variant].items():
            suffix = '-rgb8.mp4' if variant == 'exports' else '-preview.mp4'
            target = path.parent/(role+suffix)
            require(Path(item['path']).resolve() == target, 'exact current case video role required')
            height, width = (h+48, 2*w) if role == 'comparison' else (h, w)
            count, rate = (49, 24) if role == 'original' else (121, 60)
            require(item['frames'] == count and type(item['frames']) is int
                and Fraction(item['rate']) == rate and item['width'] == width and item['height'] == height
                and item['codec'] == 'h264'
                and item['pixel_format'] == ('gbrp' if variant == 'exports' else 'yuv420p'),
                'complete native video geometry, rational rate and codec required')
            if variant == 'exports':
                require(item['decoded_pixels_exact'] is True
                    and item['decoded_pixel_sha256'] == item['input_pixel_sha256'],
                    'RGB8 source export must retain its supplied pixels')
            else:
                source = report['exports'][role]
                require(Path(item['source']).resolve() == path.parent/(role+'-rgb8.mp4')
                    and item['source_file_sha256'] == source['file_sha256']
                    and item['source_decoded_pixel_sha256'] == source['decoded_pixel_sha256']
                    and item['frame_count_preserved'] is True and item['timing_preserved'] is True
                    and item['decoded_pixels_exact'] is False,
                    'preview must bind this current RGB8 source without claiming lossless conversion')
            result[str(target)] = item['file_sha256']
    verify_files(result)
    return result


def bind_trial(trial, trial_sha256, inputs, pins_path):
    """Close both native policies and all24 source memberships before replay."""
    trial = Path(trial).resolve()
    top_path = trial/'report.json'
    top = checked(top_path, trial_sha256)
    require(top['status'] == 'complete_two_policy_native_trials' and top['policy'] == POLICY
        and set(top['results']) == set(POLICIES) and set(inputs['cases']) == CASES
        and top['native_frames'] == 2904 and top['native_videos'] == 144
        and top['all_outputs_current_candidate_only'] is True and top['artifact_free_claim'] is False,
        'completed actual all12 two-policy native trial required')
    design_path = trial/'suite-design.json'
    design = checked(design_path, top['input_bindings'][str(design_path)])
    source_bindings = merge_bindings(inputs['bindings'], {str(Path(pins_path).resolve()): sha(pins_path)})
    producers = merge_bindings(inputs['producers'], {name: sha(ROOT/name) for name in NATIVE_PRODUCERS})
    require(design['status'] == 'both_policies_all12_frozen_before_new_query_or_target'
        and design['policy'] == POLICY and design['policies'] == inputs['policies']
        and design['cases'] == sorted(CASES) and design['corpus_sha256'] == inputs['corpus_sha256']
        and design['input_bindings'] == source_bindings and design['producers'] == producers
        and design['resource_plan'] == top['resource_plan'], 'complete native design/source graph differs')
    verify_producers(trial, producers)
    require({str(p.relative_to(trial/'producers')) for p in (trial/'producers').rglob('*') if p.is_file()}
        == set(producers), 'native producer snapshot file roster differs')
    bindings = merge_bindings(source_bindings, {str(design_path): sha(design_path)})
    marker_path = trial/'both-policies-all-memberships-frozen.json'
    marker = checked(marker_path, top['input_bindings'][str(marker_path)])
    require(marker['status'] == 'all24_case_policy_memberships_complete_before_any_target'
        and marker['policy'] == POLICY and marker['policies'] == inputs['policies']
        and set(marker['cases']) == CASES and marker['suite_design_sha256'] == sha(design_path),
        'actual source-only both-policy membership marker differs')
    for key, policies in sorted(marker['cases'].items()):
        require(set(policies) == set(POLICIES), 'all24 source memberships required')
        for name, item in policies.items():
            bound = verify_membership_item(item, key, name, inputs['policies'][name]['threshold'],
                trial/'source-membership'/key)
            # The membership helper narrows its own case dependencies. The
            # enclosing design/marker retains the separate global input graph.
            bindings = merge_bindings(bindings, bound)
    require(marker['bindings'] == bindings, 'source marker closure is incomplete or inconsistent')
    bindings = merge_bindings(bindings, {str(marker_path): sha(marker_path)})
    require(top['input_bindings'] == bindings, 'complete top-level native input closure differs')
    outputs, cases = {}, {name: {} for name in POLICIES}
    for name in POLICIES:
        review = trial/name/'review'
        item = top['results'][name]
        summary_path = review/'report.json'
        require(item['path'] == str(summary_path), 'native policy result path differs')
        summary = checked(summary_path, item['sha256'])
        require(summary == item['report'] and summary['status'] == 'complete'
            and summary['policy'] == POLICY and summary['policy_name'] == name
            and summary['calibrated_policy'] == inputs['policies'][name]
            and summary['corpus_sha256'] == inputs['corpus_sha256']
            and summary['candidate'] == str(trial/name) and summary['reference'] == 'accepted V26'
            and summary['regression_policy'] == REGRESSION_POLICY and set(summary['cases']) == CASES,
            'complete matching native policy summary required')
        audit_path = review/'audit-inputs-frozen.json'
        audit = checked(audit_path, summary['audit_inputs_sha256'])
        require(audit == dict(status='complete_both_policy_memberships_before_native',
            policy=POLICY, policy_name=name, calibrated_policy=inputs['policies'][name],
            files=bindings, reference_files=inputs['reference_bindings'], producers=producers,
            regression_policy=REGRESSION_POLICY, video_requested=True), 'exact native audit freeze differs')
        policy_outputs = {}
        for key, entry in sorted(summary['cases'].items()):
            path = review/key/'report.json'
            require(entry['report_path'] == key+'/report.json', 'native case summary path differs')
            report = checked(path, entry['report_sha256'])
            graph = native_case_graph(path, report, key, name, inputs)
            expected_entry = dict(report_path=key+'/report.json', report_sha256=sha(path),
                added_pixels=report['added_pixel_occurrences'], added_nonzero=report['added_nonzero_error'],
                added_bad=report['added_bad'], full_render_supported=report['full_render_supported'])
            require(entry == expected_entry, 'native policy/case counts differ')
            replay_path = path.parent/'membership-replay.json'
            replay = read(replay_path)
            require(replay == dict(frames=121, saved_source_membership_matched=True,
                membership_report_sha256=marker['cases'][key][name]['sha256']),
                'native case must replay this exact source membership')
            policy_outputs = merge_bindings(policy_outputs, graph, {str(replay_path): sha(replay_path)})
            cases[name][key] = (path, report)
        require(summary['verified_output_bindings'] == policy_outputs,
            'complete policy output graph differs')
        require(top['cases_with_regressions'][name] == summary['cases_with_regressions'],
            'top-level quality status differs from policy summary')
        outputs = merge_bindings(outputs, policy_outputs,
            {str(audit_path): sha(audit_path), str(summary_path): sha(summary_path)})
    require(top['output_bindings'] == outputs, 'complete all24-case native output graph differs')
    bindings = merge_bindings(bindings, outputs, {str(top_path): trial_sha256},
        {str(ROOT/name): digest for name, digest in producers.items()},
        {str(trial/'producers'/name): digest for name, digest in producers.items()})
    verify_files(bindings)
    return dict(trial=str(trial), trial_sha256=trial_sha256, top=top, cases=cases,
        memberships=marker['cases'], bindings=bindings, producers=producers)


def load_oracle(expected_sha256):
    """Compile verified bytes, avoiding a stale shared bytecode cache."""
    readiness = checked(ORACLE_REVIEW, ORACLE_REVIEW_SHA)
    require(readiness['status'] == 'complete_bounded_independent_raw_mean_oracle_review'
        and readiness['findings'] == [] and readiness['all_reviewed_source_bytes_unchanged'] is True
        and readiness['bindings'].get(str(ORACLE)) == expected_sha256,
        'independently reviewed exact raw oracle bytes required')
    verify_files(readiness['bindings'])
    verify_files({str(ORACLE): expected_sha256})
    code = ORACLE.read_bytes()
    require(hashlib.sha256(code).hexdigest() == expected_sha256, 'raw oracle changed before import')
    spec = importlib.util.spec_from_file_location('_paired_mean_native_raw_oracle', ORACLE)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    exec(compile(code, str(ORACLE), 'exec'), module.__dict__)
    verify_files({str(ORACLE): expected_sha256})
    return module.RawPairedMeanOracle, merge_bindings(readiness['bindings'], {str(ORACLE_REVIEW): ORACLE_REVIEW_SHA})


def resource_plan(inputs):
    cases = {}
    for key, row in inputs['cases'].items():
        h, w = row[7]['screen_shape']; lh, lw = row[7]['local_shape']
        require(all(type(v) is int and 0 < v <= 8192 for v in (h, w, lh, lw)), 'bounded native review geometry required')
        raw = 49*lh*lw*26+49*24
        groups = len(inputs['populations'][key][1]['groups'])
        cases[key] = 6*raw+h*w*2048+lh*lw*512+groups*16384+(2 << 30)
    return dict(workers=1, case_peak_planning_bytes=cases, peak_planning_bytes=max(cases.values()),
        maximum_memory_bytes=MAX_MEMORY, output_planning_bytes=MAX_OUTPUT,
        means_two_membership_copies_one_raw_oracle_and_codecs_included=True,
        planning_bound_not_measured_peak=True)


class VideoReader:
    """Streaming pixel and exact-clock proof, with mandatory EOF/hash checks."""
    def __init__(self, item):
        import av
        self.item, self.index, self.digest, self.finished = item, 0, hashlib.sha256(), False
        self.container = av.open(item['path'])
        try:
            require(len(self.container.streams.video) == 1, 'exactly one video stream required')
            stream = self.container.streams.video[0]
            stream.codec_context.thread_count = 1
            self.rate = Fraction(item['rate'])
            require(Fraction(stream.average_rate) == self.rate
                and stream.width == item['width'] and stream.height == item['height']
                and stream.codec_context.name == item['codec']
                and stream.codec_context.format.name == item['pixel_format'], 'decoded video metadata differs')
            self.frames = iter(self.container.decode(stream))
        except BaseException:
            self.container.close()
            raise

    def take(self, expected=None):
        require(not self.finished, 'finished video reader cannot continue')
        try:
            frame = next(self.frames)
        except StopIteration as error:
            raise ValueError('video ended before the complete expected clock') from error
        require(frame.pts is not None and frame.pts*frame.time_base == Fraction(self.index, 1)/self.rate,
            'video frame is off the exact rational clock')
        pixels = frame.to_ndarray(format='bgr24')
        require(pixels.shape == (self.item['height'], self.item['width'], 3) and pixels.dtype == np.uint8,
            'decoded frame geometry or dtype changed')
        if expected is not None:
            require(same_bytes(pixels, expected), 'decoded RGB8 differs from independently replayed pixels')
        self.digest.update(memoryview(np.ascontiguousarray(pixels)).cast('B'))
        self.index += 1
        return pixels

    def finish(self):
        require(not self.finished and self.index == self.item['frames'], 'complete video frame count required')
        require(next(self.frames, None) is None, 'video has unreported extra frames')
        require(self.digest.hexdigest() == self.item['decoded_pixel_sha256'], 'decoded pixel stream hash differs')
        self.finished = True
        return dict(frames=self.index, decoded_pixel_sha256=self.digest.hexdigest(), exact_rational_clock=True)

    def close(self):
        self.container.close()


def canonical_exact(prepared, path, report):
    for art in ('a', 'b'):
        wanted = dict(prepared.drawings['current'][art], state=prepared.states['current'][art])
        item = report['canonical_files'][art]
        with np.load(path.parent/item['path'], allow_pickle=False) as archive:
            require(len(archive.files) == len(CANONICAL_FIELDS) and set(archive.files) == set(CANONICAL_FIELDS)
                and all(same_bytes(archive[name], wanted[name]) for name in CANONICAL_FIELDS),
                'accepted canonical array or historical state bits changed')


def saved_frame(item, index, joined):
    path = Path(item['path']).parent/f'{index:05d}.json'
    detail = read(path)
    array_path = path.parent/f'{index:05d}.npz'
    require(detail['archive'] == dict(path=array_path.name, sha256=sha(array_path))
        and {k: v for k, v in detail.items() if k != 'archive'} == joined.report,
        'regenerated full source membership detail differs from saved preflight')
    with np.load(array_path, allow_pickle=False) as archive:
        require(len(archive.files) == len(MEMBERSHIP_FIELDS) and set(archive.files) == MEMBERSHIP_FIELDS,
            'complete unique source membership archive required')
        arrays = {name: archive[name] for name in MEMBERSHIP_FIELDS}
    require(all(same_bytes(arrays[name], joined.arrays[name]) for name in MEMBERSHIP_FIELDS),
        'regenerated full source membership arrays differ from saved preflight')
    return arrays


def frame_metrics(frame, packet, result, row, map_path, admitted_count):
    """Recompute both baselines from actual oracle pixels, not reported totals."""
    view = packet.accepted
    image, supported, added = result.image, result.supported, result.applied
    error = np.abs(image-frame.oracle).max(-1)
    baseline_error = np.abs(frame.baseline_rgb-frame.oracle).max(-1)
    previous_error = np.abs(view.image-frame.oracle).max(-1)
    counts, _ = recount(error, supported, baseline_error, frame.baseline_supported)
    reference, detail = recount(error, supported, previous_error, view.supported)
    require(not np.any(added & view.supported) and np.array_equal(supported, view.supported | added)
        and same_bytes(image[~added], view.image[~added]), 'accepted RGB/support changed outside additions')
    if frame.coincident_original:
        require(not added.any() and same_bytes(image, frame.original_rgb), 'coincident source pixels changed')
    maximum = float(error[supported].max()) if supported.any() else None
    expected = dict(output_index=view.output_index, source_id=view.source_id, drawing_id=view.drawing_id,
        query_translation=view.position.tolist(), current_sha256=array_sha(image),
        support_sha256=array_sha(supported), baseline_sha256=array_sha(frame.baseline_rgb),
        baseline_support_sha256=array_sha(frame.baseline_supported), current_max=maximum,
        added_pixels=int(added.sum()), added_nonzero=int((added & (error != 0)).sum()),
        added_max_error=float(error[added].max()) if added.any() else None,
        added_bad=int((added & (error > 4)).sum()), coincident_original=frame.coincident_original,
        admitted_key_count=admitted_count, accepted_sha256=array_sha(view.image),
        accepted_support_sha256=array_sha(view.supported),
        baseline_comparison=counts, reference_comparison=reference)
    require(set(row) == set(expected) | {'error_map'} and all(row[k] == v for k, v in expected.items()),
        'native full RGB/geometry/source/gate frame record differs from replay')
    with np.load(map_path, allow_pickle=False) as archive:
        require(len(archive.files) == 2 and set(archive.files) == {'error', 'known'}
            and same_bytes(archive['error'], error) and same_bytes(archive['known'], supported),
            'saved native error/support map differs from full float32 replay')
    worst = None
    if maximum is not None:
        y, x = np.unravel_index(np.where(supported, error, -1).argmax(), supported.shape)
        worst = dict(maximum=maximum, output_index=view.output_index,
            screen_xy=[int(x), int(y)], drawing_id=view.drawing_id)
    return expected, worst


def comparison_pixels(key, original, image, supported):
    h, w = supported.shape
    shown = rgb8(image)
    shown[~supported] = [25, 25, 255]
    panel = np.zeros((h+48, 2*w, 3), np.uint8)
    panel[48:, :w], panel[48:, w:] = rgb8(original), shown
    for x, label in ((12, key.upper()+': ORIGINAL (24fps hold)'),
            (w+12, 'CURRENT TRIAL (60fps); red = unresolved')):
        cv2.putText(panel, label, (x, 31), cv2.FONT_HERSHEY_SIMPLEX, .60, (235, 235, 235), 1, cv2.LINE_AA)
    return shown, panel


def summarize_case(report, rows, anchors, worst):
    baseline, reference = Counter(), Counter()
    for row in rows:
        baseline.update(row['baseline_comparison']); reference.update(row['reference_comparison'])
    reasons = [label+':'+field for label, counts in (('baseline', baseline), ('reference', reference))
        for field in FAILURES if counts[field]]
    added = sum(row['added_pixels'] for row in rows)
    nonzero = sum(row['added_nonzero'] for row in rows)
    maxima = [row['added_max_error'] for row in rows if row['added_max_error'] is not None]
    statuses = {label+'_status': dict(regression_detected=any(counts[f] for f in FAILURES),
        regression_reasons=[f for f in FAILURES if counts[f]],
        complete_within_error_threshold=counts['current_bad'] == 0 and counts['current_unknown'] == 0)
        for label, counts in (('baseline', baseline), ('reference', reference))}
    expected = dict(baseline_comparison=dict(baseline), reference_comparison=dict(reference),
        added_pixel_occurrences=added, added_nonzero_error=nonzero,
        added_bad=sum(row['added_bad'] for row in rows), added_all_zero_error=nonzero == 0,
        added_max_error=max(maxima) if maxima else None, added_source_anchor_occurrences=0,
        added_intermediate_occurrences=added, full_render_supported=baseline['current_unknown'] == 0,
        regression_detected=bool(reasons), regression_reasons=reasons,
        complete_within_error_threshold=statuses['baseline_status']['complete_within_error_threshold'],
        **statuses, worst=worst or dict(maximum=None), source_anchors=anchors)
    require(len(rows) == 121 and [r['source_id'] for r in anchors] == list(range(49))
        and all(report[k] == v for k, v in expected.items()), 'complete native case aggregation differs')
    require(report['condition'] != 'clean' or added == 0, 'clean case cannot add empirical support')
    for flag in ('accepted_supported_output_exact', 'clean_pixels_and_support_unchanged',
            'canonical_coefficients_unchanged', 'all49_original_sources_verified',
            'all121_accepted_frames_consumed', 'candidate_received_only_identity_view',
            'full_admitted_unknown_mask_recounted', 'paired_estimator_output_bits_verified'):
        require(report[flag] is True, 'native audit invariant flag differs: '+flag)
    return expected


def inspect_case(inputs, pack, key, oracle_class, output):
    case, prepared, proposals, opaque_bindings = prepare_trial_case(inputs['cases'][key], inputs['opaque_cases'][key])
    means, mean_bindings = load_tables(prepared, inputs['source_cases'][key])
    bindings = merge_bindings(pack['bindings'], opaque_bindings, mean_bindings)
    callbacks, joins, decisions = {}, {}, {}
    for name in POLICIES:
        item = pack['memberships'][key][name]
        document = Document(inputs['validations'][key], collect=('key', 'status'))
        fixed, detail = freeze_decisions(inputs['populations'][key][1],
            (summarize_group(row) for row in document.scores()),
            threshold=inputs['policies'][name]['threshold'], clean_confirmed=prepared.clean_confirmed)
        receipt = item['report']['decisions']['report']
        require(document.collected == dict(key=key, status='complete')
            and receipt['detail'] == detail and receipt['decisions'] ==
                {str(i): [list(v) for v in sorted(keys)] for i, keys in fixed.items()},
            'source-only fixed calibration decision replay differs')
        decisions[name] = fixed
        callbacks[name] = SavedMembershipCandidate(means, fixed, item, bindings=bindings)
        joins[name] = PairedMeanMembership(prepared, means, v3_population=inputs['populations'][key],
            v26_reference=inputs['references']['v26'][key], bindings=bindings, admitted=fixed,
            binary_visibility_confirmed=True)
        canonical_exact(prepared, *pack['cases'][name][key])
        report = pack['cases'][name][key][1]
        require(report['fixture_kwargs'] == _plain(prepared.fit['fixture_kwargs'])
            and report['source_hashes'] == _plain(prepared.fit['source_hashes'])
            and report['source_replay'] == _plain(prepared.source_report)
            and report['source_mean_array_hashes'] == {art: {field: array_sha(getattr(table, field))
                for field in MEAN_ARRAYS} for art, table in means.items()}, 'native source/mean table metadata differs')
    references = {stage: entries[key] for stage, entries in inputs['references'].items()}
    older = iter_accepted_opaque(prepared, case.truth,
        {stage: item for stage, item in references.items() if stage not in ('v25', 'v26')},
        reference_bindings=inputs['reference_bindings'], proposals=proposals,
        opaque_bindings=opaque_bindings, v25_reference=references['v25'])
    frames = iter_accepted_identity(prepared, older, v26_reference=references['v26'],
        reference_bindings=inputs['reference_bindings'])
    rows = {name: [] for name in POLICIES}; worst = {name: None for name in POLICIES}
    anchors, oracle, art, arithmetic = [], None, None, {name: [] for name in POLICIES}
    table_checks, media = [], {}
    with ExitStack() as stack:
        readers = {}
        for name in POLICIES:
            report = pack['cases'][name][key][1]
            readers[name] = {}
            for variant in ('exports', 'previews'):
                readers[name][variant] = {}
                for role, item in report[variant].items():
                    reader = VideoReader(item)
                    stack.callback(reader.close)
                    readers[name][variant][role] = reader
        for index, (frame, packet) in enumerate(frames):
            require(index < 121 and packet.accepted.output_index == index, 'complete ordered V26 frames required')
            view = packet.accepted
            if art != view.drawing_id:
                if oracle is not None:
                    table_checks.append(oracle.verify_tables())
                    del oracle
                art = view.drawing_id
                oracle = oracle_class(means[art])
            if frame.source_changed:
                anchors.append(dict(source_id=view.source_id, original_exact=True))
            for name in POLICIES:
                item = pack['memberships'][key][name]
                joined = joins[name].join_frame(index, packet.source, view.background, view.position,
                    unoccluded=view.unoccluded)
                saved = saved_frame(item, index, joined)
                result = callbacks[name](packet)
                proof = oracle.compare_frame(packet, saved, result.image, result.supported,
                    clean_confirmed=prepared.clean_confirmed)
                require(proof['rgb_exact'] is True and proof['support_exact'] is True,
                    'independent raw mean oracle disagrees with native replay')
                arithmetic[name].append(proof)
                path, report = pack['cases'][name][key]
                row, current_worst = frame_metrics(frame, packet, result, report['frames'][index],
                    path.parent/'maps'/f'{index:05d}.npz', len(decisions[name][index]))
                rows[name].append(row)
                if current_worst is not None and (worst[name] is None
                        or current_worst['maximum'] > worst[name]['maximum']):
                    worst[name] = current_worst
                shown, panel = comparison_pixels(key, frame.original_rgb, result.image, result.supported)
                decoded = readers[name]
                if frame.source_changed:
                    decoded['exports']['original'].take(rgb8(frame.original_rgb))
                    decoded['previews']['original'].take()
                for role, pixels in (('result', shown), ('comparison', panel)):
                    decoded['exports'][role].take(pixels)
                    decoded['previews'][role].take()
        require(oracle is not None, 'accepted V26 stream was empty')
        table_checks.append(oracle.verify_tables())
        for name in POLICIES:
            media[name] = {variant: {role: reader.finish() for role, reader in values.items()}
                for variant, values in readers[name].items()}
    results = {}
    for name in POLICIES:
        item = pack['memberships'][key][name]
        require(joins[name].finish() == item['report']['membership'],
            'complete regenerated source membership receipt differs')
        callback = callbacks[name].finish()
        path, report = pack['cases'][name][key]
        require(callback == read(path.parent/'membership-replay.json'), 'complete candidate callback replay differs')
        results[name] = dict(key=key, policy=name, **summarize_case(report, rows[name], anchors, worst[name]),
            frames=rows[name], independent_raw_arithmetic=arithmetic[name], media=media[name],
            full_saved_membership_fields_regenerated=True, source_decisions_recomputed=True,
            full_float32_rgb_hashes_verified=True, full_error_and_support_maps_verified=True,
            both_baseline_counts_recomputed_from_oracle=True, original_rgb8_frames_verified=49,
            original_anchor_float32_frames_verified=25, canonical_arrays_bit_exact=True,
            raw_table_checks=table_checks, native_videos_verified=6)
        atomic_json(Path(output)/(key+'-'+name+'.json'), results[name], exclusive=True)
    verify_files(bindings)
    return results


def verify_case_proof(path, proof, key, name, native):
    """Do not let a partial inspector return publish a complete outer receipt."""
    require(read(path) == proof and proof['key'] == key and proof['policy'] == name
        and type(proof['native_videos_verified']) is int and proof['native_videos_verified'] == 6
        and [r['output_index'] for r in proof['frames']] == list(range(121))
        and [r['output_index'] for r in proof['independent_raw_arithmetic']] == list(range(121))
        and proof['original_rgb8_frames_verified'] == 49
        and proof['original_anchor_float32_frames_verified'] == 25,
        'complete disk-bound independent case proof required')
    for field in ('full_saved_membership_fields_regenerated', 'source_decisions_recomputed',
            'full_float32_rgb_hashes_verified', 'full_error_and_support_maps_verified',
            'both_baseline_counts_recomputed_from_oracle', 'canonical_arrays_bit_exact'):
        require(proof[field] is True, 'independent case proof is incomplete: '+field)
    for row, raw in zip(proof['frames'], proof['independent_raw_arithmetic'], strict=True):
        require(raw['rgb_exact'] is True and raw['support_exact'] is True
            and raw['selected_context_fields_exact'] is True
            and raw['expected_rgb_sha256'] == raw['actual_rgb_sha256'] == row['current_sha256']
            and raw['expected_support_sha256'] == raw['actual_support_sha256'] == row['support_sha256']
            and raw['selected_pixels'] == row['added_pixels'], 'incomplete raw arithmetic frame proof')
    require(proof['raw_table_checks'] and set(proof['media']) == {'exports', 'previews'},
        'complete raw table and media proofs required')
    for variant in ('exports', 'previews'):
        require(set(proof['media'][variant]) == {'original', 'result', 'comparison'}, 'all six video proofs required')
        for role, item in proof['media'][variant].items():
            expected = native[variant][role]
            require(item == dict(frames=expected['frames'], decoded_pixel_sha256=expected['decoded_pixel_sha256'],
                exact_rational_clock=True), 'complete matching video proof required')
    for field in ('baseline_comparison', 'reference_comparison', 'baseline_status', 'reference_status',
            'complete_within_error_threshold', 'added_pixel_occurrences', 'added_nonzero_error',
            'added_bad', 'full_render_supported', 'regression_detected', 'regression_reasons'):
        require(proof[field] == native[field], 'independent case/native aggregation differs: '+field)


def run(args, *, input_loader=None, inspector=None, oracle_loader=load_oracle):
    started = time.monotonic()
    output = Path(args.out).resolve(); pins_path = Path(args.pins).resolve()
    require(not output.exists(), 'fresh independent native review output required')
    # Fail an incomplete native run before the expensive accepted input loader.
    top = checked(Path(args.trial)/'report.json', args.trial_sha256)
    require(top['status'] == 'complete_two_policy_native_trials', 'both native policies must finish before review')
    if input_loader is None:
        from probes.paired_mean_trial_launch import load
        input_loader = load
    inputs = input_loader(read(pins_path))
    pack = bind_trial(args.trial, args.trial_sha256, inputs, pins_path)
    plan = resource_plan(inputs)
    require(plan['peak_planning_bytes'] <= MAX_MEMORY and shutil.disk_usage(output.parent).free >= MAX_OUTPUT,
        'pre-replay review resource refusal')
    oracle_class, oracle_bindings = oracle_loader(args.oracle_sha256)
    bindings = merge_bindings(pack['bindings'], oracle_bindings, {str(ORACLE): args.oracle_sha256})
    output.mkdir(parents=True, exist_ok=False)
    producers = freeze_producers(output, set(pack['producers']) | NEW_PRODUCERS |
        {str(ORACLE.relative_to(ROOT))})
    require(all(producers[name] == digest for name, digest in pack['producers'].items())
        and producers[str(ORACLE.relative_to(ROOT))] == args.oracle_sha256,
        'review producer changed before replay freeze')
    bindings = merge_bindings(bindings, {str(ROOT/name): digest for name, digest in producers.items()},
        {str(output/'producers'/name): digest for name, digest in producers.items()})
    frozen = output/'inputs-frozen.json'
    atomic_json(frozen, dict(status='all24_native_cases_bound_before_independent_replay',
        trial=pack['trial'], trial_report_sha256=args.trial_sha256, bindings=bindings,
        resource_plan=plan, accepted_input_loader_calls=1,
        source_archive_all12_independent_proof_required=True), exclusive=True)
    bindings = merge_bindings(bindings, {str(frozen): sha(frozen)})
    results, outputs = {name: {} for name in POLICIES}, {}
    for key in sorted(CASES):
        proof = (inspector or inspect_case)(inputs, pack, key, oracle_class, output)
        require(set(proof) == set(POLICIES), 'both policy proofs required for every case')
        for name, value in proof.items():
            path = output/(key+'-'+name+'.json')
            verify_case_proof(path, value, key, name, pack['cases'][name][key][1])
            outputs[str(path)] = sha(path)
            results[name][key] = dict(path=str(path), sha256=sha(path),
                added_pixels=value['added_pixel_occurrences'], added_nonzero=value['added_nonzero_error'],
                added_bad=value['added_bad'], current_unknown=value['baseline_comparison']['current_unknown'],
                regression_detected=value['regression_detected'])
        print(key, 'both policy full float32/maps/source membership/media verified', flush=True)
    failures = {name: [key for key, item in sorted(values.items()) if item['regression_detected']]
        for name, values in results.items()}
    require(failures == pack['top']['cases_with_regressions'], 'independent all12 policy regression status differs')
    verify_files(bindings); verify_files(outputs); verify_producers(output, producers)
    report = dict(status='complete_independent_two_policy_native_mean_review', trial=pack['trial'],
        trial_report_sha256=args.trial_sha256, cases=results, cases_with_regressions=failures,
        full_float32_frames_verified=2904, error_support_maps_verified=2904,
        native_videos_verified=144, original_rgb8_frames_verified=1176,
        distinct_source_originals_verified=588, accepted_v26_case_replays=12,
        inherited_prepare_source_passes_per_case=10,
        membership_fields_regenerated=True, independent_raw_mean_arithmetic=True,
        bindings=merge_bindings(bindings, outputs), resource_plan=plan, all_bound_files_unchanged=True,
        artifact_free_claim=False, elapsed_seconds=time.monotonic()-started,
        limitations=['Supplied scene geometry, artwork IDs, visibility and backgrounds, not automatic anime decomposition.',
            'Accepted V26 stream and full source membership join reuse their frozen reviewed implementations.',
            'Raw selected mean arithmetic is independent; source archives inherit their completed all12 original replay proof.',
            'Calibration thresholds remain retrospective heuristics, not independent probability bounds.',
            'RGB8 export pixels are checked against full replay; YUV420 previews are checked against bound decoded hashes.',
            'Passing this consistency review does not imply zero error, zero unsupported regions, or artifact-free output.'])
    atomic_json(output/'report.json', report, exclusive=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trial', type=Path, required=True)
    parser.add_argument('--trial-sha256', required=True)
    parser.add_argument('--pins', type=Path, required=True)
    parser.add_argument('--oracle-sha256', required=True)
    parser.add_argument('--out', type=Path, required=True)
    run(parser.parse_args())
