"""Controls for the current-only reel assembler, on synthetic fixtures only.

Every trial tree here is built in a temporary directory with real but tiny
videos encoded by ffmpeg, so the decode, timestamp and stream-copy paths are
genuinely exercised rather than mocked. No real trial, review, preview or
renderer output is read, and nothing under `work/regression/` is touched.

Videos are small (64x36, 121 frames per scene) so the whole module runs in a
few seconds; the assembler's requirements do not depend on resolution.
"""
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from fractions import Fraction
from unittest import mock
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import probes.fable_paired_mean_reels as reels
from probes.fable_paired_mean_reels import (CONDITIONS, FRAMES_PER_SCENE, POLICIES, Refused,
    SCENE_ORDER, assemble, bind_trial, decoded_digest, preview_entry, sha256, streamed_digest)

WIDTH, HEIGHT = 64, 36
THRESHOLD = 0.48


def _have(tool):
    return shutil.which(tool) is not None


def _encode(path, *, frames=FRAMES_PER_SCENE, rate='60', width=WIDTH, height=HEIGHT, hue=0):
    """A tiny real video on the exact clock, distinct per scene via its hue."""
    command = ['ffmpeg', '-v', 'error', '-nostdin', '-y',
        '-f', 'lavfi', '-i', 'color=c=0x%02x%02x40:s=%dx%d:r=%s:d=10' % (
            hue % 256, (hue*7) % 256, width, height, rate),
        '-frames:v', str(frames), '-c:v', 'libx264', '-preset', 'ultrafast',
        '-pix_fmt', 'yuv420p', '-x264-params', 'keyint=1', str(path)]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError('fixture encode failed: '+result.stderr[-400:])
    return path


def _stub(path, text):
    """A tiny real file for artifacts the assembler hashes but never decodes."""
    path.write_bytes(text.encode())
    return path


def _case_artifacts(folder, *, hue, frames=FRAMES_PER_SCENE, rate='60', size=None,
                    real_comparison=True, damage=None, replay_sha=None):
    """Everything one case must produce: canonicals, maps, six media, replay.

    Only the comparison media are encoded for real, because that is the only
    role the reel decodes. The rest are hashed and never opened, so a stub
    exercises exactly the same code path at a fraction of the cost.
    """
    folder.mkdir(parents=True, exist_ok=True)
    (folder/'maps').mkdir(exist_ok=True)
    width, height = size or (WIDTH, HEIGHT)
    canonical, maps, exports, previews = {}, [], {}, {}
    for identity in ('a', 'b'):
        path = _stub(folder/('current-'+identity+'.npz'), 'canonical '+identity+str(hue))
        name = 'current-'+identity+'.npz'
        if damage == 'canonical_role':
            name = 'current-z.npz'
        key = 'c' if (damage == 'canonical_keys' and identity == 'b') else identity
        canonical[key] = dict(path=name, sha256=sha256(path))
    for index in range(FRAMES_PER_SCENE):
        path = _stub(folder/'maps'/('%05d.npz' % index), 'map %d %d' % (hue, index))
        recorded = 'maps/%05d.npz' % (index+1 if damage == 'map_identity' else index)
        maps.append(dict(output_index=index,
            error_map=dict(path=recorded, sha256=sha256(path))))
    clocks = dict(original=(49, '24'), result=(FRAMES_PER_SCENE, '60'),
        comparison=(FRAMES_PER_SCENE, '60'))
    for role, (count, role_rate) in clocks.items():
        if role == 'comparison' and real_comparison:  # decoded by the reel
            raw = _encode(folder/'comparison-rgb8.mp4', frames=frames, rate=rate,
                width=width, height=height, hue=hue)
            prev = _encode(folder/'comparison-preview.mp4', frames=frames, rate=rate,
                width=width, height=height, hue=hue)
            count, role_rate = frames, rate
            geo = dict(codec='h264', pixel_format='yuv420p', width=width, height=height)
        else:
            raw = _stub(folder/(role+'-rgb8.mp4'), role+' raw '+str(hue))
            prev = _stub(folder/(role+'-preview.mp4'), role+' preview '+str(hue))
            geo = dict(codec='h264', pixel_format='yuv420p', width=width, height=height)
        exports[role] = dict(path=str(raw), file_sha256=sha256(raw), frames=count,
            rate=role_rate, **geo)
        previews[role] = dict(path=str(prev), source=str(raw),
            source_file_sha256=exports[role]['file_sha256'], file_sha256=sha256(prev),
            frames=count, rate=role_rate, **geo)
    replay = _stub(folder/'membership-replay.json', json.dumps(dict(frames=121,
        saved_source_membership_matched=True,
        membership_report_sha256=(replay_sha or '0'*64))))
    if damage == 'drop_role':
        exports.pop('result')
        previews.pop('result')
    if damage == 'role_clock':
        exports['original'] = dict(exports['original'], rate='60')
    return dict(canonical_files=canonical, frames=maps, exports=exports,
        previews=previews), replay


class Trial:
    """A synthetic trial tree shaped like root's ACTUAL runner output.

    Every field here was read from `probes/run_paired_mean_trial.py` rather
    than assumed. An earlier version of this fixture mirrored an invented
    schema, so it agreed with an assembler that would have refused every real
    trial; a fixture that shares its subject's assumptions cannot test them.
    """

    def __init__(self, directory, *, policy='conservative', scenes=SCENE_ORDER,
                 frames=FRAMES_PER_SCENE, rate='60', geometry=None, parent_status=None,
                 marker_status=None, drop_permissive=False, no_parent=False,
                 swap_preview=None, break_output_bindings=False, bad_digest=None,
                 mismatched_embedded=False, case_policy=None, empty_other_policy=False,
                 empty_other_roster=False, empty_other_outputs=False,
                 drop_from_parent_outputs=None, policy_graph_digest=None, damage=None,
                 bad_native_totals=False, audit_producers_mismatch=False,
                 bad_membership_receipt=False, empty_references=False,
                 receipt_body=None, graph_extra=False, parent_extra=False,
                 bad_source_clock=False, design_input_drift=False, change_reference=False,
                 parent_inputs_extra=False, marker_design_mismatch=False, change_leaf=False,
                 wrong_summary_path=False, marker_cases=None, audit_override=None):
        self.root = Path(directory)
        self.policy = policy
        self.review = (self.root/policy/'review').resolve()
        self.review.mkdir(parents=True)
        self.policies = {name: dict(threshold=THRESHOLD) for name in POLICIES}
        self.expected_cases = sorted(scene+'-'+c for scene in SCENE_ORDER for c in CONDITIONS)
        receipts = self.root/'source-membership'
        def _receipt(case, name):
            path = receipts/case/name/'membership'/'report.json'
            path.parent.mkdir(parents=True, exist_ok=True)
            body = dict(status=reels.RECEIPT_STATUS, key=case, policy_name=name,
                native_target_access=False,
                frames=[dict(output_index=i) for i in range(FRAMES_PER_SCENE)],
                membership=dict(status=reels.MEMBERSHIP_STATUS, frames=FRAMES_PER_SCENE,
                    original_fingerprints_verified=49))
            if receipt_body and case == 'entry-clean' and name == 'conservative':
                body = dict(body, **receipt_body)
            path.write_text(json.dumps(body))
            if bad_membership_receipt and case == 'entry-clean' and name == 'conservative':
                return dict(path=str(receipts/'never-written.json'), sha256=sha256(path),
                    report=body)
            entry = dict(path=str(path), sha256=sha256(path), report=body)
            if receipt_body and case == 'entry-clean' and name == 'conservative' \
                    and receipt_body.get('_embedded_differs'):
                entry['report'] = dict(body, key='somewhere-else')
            return entry
        cases_block = marker_cases if marker_cases is not None else {
            case: {name: _receipt(case, name) for name in POLICIES}
            for case in sorted(scene+'-'+c for scene in scenes for c in CONDITIONS)}
        # A second authenticated leaf that is NOT the design, so changing it
        # reaches the leaf loop instead of being caught by the design pin.
        leaf_path = self.root/'authenticated-leaf.json'
        leaf_path.write_text(json.dumps(dict(role='source input')))
        self.previews, cases, outputs = {}, {}, {}
        self._pending = []
        for index, scene in enumerate(scenes):
            for condition in CONDITIONS:
                case = scene+'-'+condition
                folder = self.review/case
                size = geometry.get(case) if geometry else None
                artifacts, _replay = _case_artifacts(folder,
                    hue=index*30+(0 if condition == 'clean' else 15),
                    frames=frames, rate=rate, size=size,
                    damage=damage if case == 'entry-clean' else None,
                    replay_sha=(cases_block.get(case) or {}).get(policy, {}).get('sha256'))
                entry = artifacts['previews']['comparison']
                export = artifacts['exports']['comparison']
                if Fraction(rate) == 60:
                    entry['decoded_pixel_sha256'] = decoded_digest(
                        Path(entry['path']), expect_frames=frames)[0]
                else:
                    entry['decoded_pixel_sha256'] = '0'*64
                if bad_digest and case in bad_digest:
                    entry['decoded_pixel_sha256'] = '0'*64
                self.previews[case] = entry
                self._pending.append((case, folder, entry, export, artifacts))
        # Reports are written in a second pass so a swap can target a folder
        # that did not exist when its own case was encoded.
        for case, folder, entry, export, artifacts in self._pending:
            scene, _, condition = case.rpartition('-')
            if swap_preview and case in swap_preview:
                other = self.review/swap_preview[case]
                entry = dict(entry, path=str(other/'comparison-preview.mp4'),
                    source=str(other/'comparison-rgb8.mp4'))
                entry['file_sha256'] = sha256(Path(entry['path']))
                entry['source_file_sha256'] = sha256(Path(entry['source']))
                entry['decoded_pixel_sha256'] = decoded_digest(
                    Path(entry['path']), expect_frames=frames)[0]
                export = dict(export, path=entry['source'],
                    file_sha256=entry['source_file_sha256'])
                self.previews[case] = entry
            artifacts = dict(artifacts)
            artifacts['previews'] = dict(artifacts['previews'], comparison=entry)
            artifacts['exports'] = dict(artifacts['exports'], comparison=export)
            for role in sorted(artifacts['exports']):
                outputs[artifacts['exports'][role]['path']] = artifacts['exports'][role]['file_sha256']
                if role in artifacts['previews'] and not (break_output_bindings
                        and case == 'desk-grain' and role == 'comparison'):
                    outputs[artifacts['previews'][role]['path']] = \
                        artifacts['previews'][role]['file_sha256']
            for item in artifacts['canonical_files'].values():
                outputs[str(folder/item['path'])] = item['sha256']
            for row in artifacts['frames']:
                outputs[str(folder/row['error_map']['path'])] = row['error_map']['sha256']
            outputs[str(folder/'membership-replay.json')] = sha256(folder/'membership-replay.json')
            report_path = folder/'report.json'
            block = dict(case_policy or {}) or dict(schema='toy', policy_name=policy,
                threshold=THRESHOLD)
            report_path.write_text(json.dumps(dict(
                status='complete', scene_id=scene, condition=condition, policy=block,
                clock=dict(source_fps=(60 if bad_source_clock else 24),
                    source_frames=(121 if bad_source_clock else 49), output_fps=60,
                    output_frames=FRAMES_PER_SCENE), **artifacts)))
            outputs[str(report_path)] = sha256(report_path)
            cases[case] = dict(report_path=case+'/report.json',
                report_sha256=sha256(report_path), added_pixels=0, added_nonzero=0,
                added_bad=0, full_render_supported=True)

        # The full graph root actually writes, self-consistent across BOTH
        # policies: design, marker (whose bindings ARE the parent input graph
        # minus itself), audits equal to that graph, two complete policy
        # reviews, and a parent output graph containing every produced file.
        self.leafless = self.root/'inherited-input.json'
        self.leafless.write_text(json.dumps(dict(role='inherited')))
        producer_path = self.root/'frozen-producer.py'
        producer_path.write_text('# frozen\n')
        self.producers = {str(producer_path): sha256(producer_path)}
        # A NONEMPTY reference graph, which is the actual native case. An empty
        # one left the reference loop unexecuted and hid a policy-name
        # shadowing bug that refused every real trial.
        self.references = {}
        for index in range(3):
            ref = self.root/('reference-%d.json' % index)
            ref.write_text(json.dumps(dict(role='accepted V26 reference', index=index)))
            self.references[str(ref)] = sha256(ref)
        design_path = self.root/'suite-design.json'
        design_path.write_text(json.dumps(dict(status=reels.DESIGN_STATUS,
            policy=dict(schema='toy'), policies=self.policies,
            cases=sorted(scene+'-'+c for scene in scenes for c in CONDITIONS),
            corpus_sha256='0'*64, producers=self.producers,
            input_bindings=({str(self.root/'drifted.json'): '0'*64} if design_input_drift
                else {str(self.leafless): sha256(self.leafless)}),
            resource_plan={})))
        marker_path = self.root/reels.MARKER
        marker_bindings = {str(design_path.resolve()): sha256(design_path),
            str(leaf_path.resolve()): sha256(leaf_path),
            str(self.leafless.resolve()): sha256(self.leafless)}
        marker_path.write_text(json.dumps(dict(
            status=marker_status or reels.MARKER_STATUS, policy=dict(schema='toy'),
            policies=self.policies, cases=cases_block, bindings=marker_bindings,
            suite_design_sha256=('0'*64 if marker_design_mismatch
                else sha256(design_path)))))
        input_bindings = dict(marker_bindings)
        input_bindings[str(marker_path.resolve())] = sha256(marker_path)
        if parent_inputs_extra:
            input_bindings[str(self.root/'unexpected-input.json')] = '0'*64

        # The other policy gets its own real review: same cases, its own
        # threshold, its own audit and its own videos.
        other = 'permissive' if policy == 'conservative' else 'conservative'
        other_cases, other_outputs = {}, {}
        other_review = (self.root/other/'review').resolve()
        other_review.mkdir(parents=True, exist_ok=True)
        for index, scene in enumerate(scenes):
            for condition in CONDITIONS:
                case = scene+'-'+condition
                folder = other_review/case
                # The other policy's media are hashed and never decoded: only
                # the selected policy's comparison previews reach the reel. Stubs
                # exercise the same code and keep the suite fast enough to
                # mutation-sweep.
                artifacts, _r = _case_artifacts(folder, hue=index*11+3, frames=frames,
                    rate=rate, real_comparison=False,
                    replay_sha=(cases_block.get(case) or {}).get(other, {}).get('sha256'))
                artifacts['previews']['comparison']['decoded_pixel_sha256'] = '0'*64
                for role in ('original', 'result', 'comparison'):
                    other_outputs[artifacts['exports'][role]['path']] = \
                        artifacts['exports'][role]['file_sha256']
                    other_outputs[artifacts['previews'][role]['path']] = \
                        artifacts['previews'][role]['file_sha256']
                for item in artifacts['canonical_files'].values():
                    other_outputs[str(folder/item['path'])] = item['sha256']
                for row in artifacts['frames']:
                    other_outputs[str(folder/row['error_map']['path'])] = row['error_map']['sha256']
                other_outputs[str(folder/'membership-replay.json')] = sha256(
                    folder/'membership-replay.json')
                rp = folder/'report.json'
                rp.write_text(json.dumps(dict(status='complete', scene_id=scene,
                    condition=condition,
                    policy=dict(schema='toy', policy_name=other, threshold=THRESHOLD),
                    clock=dict(source_fps=24, source_frames=49, output_fps=60,
                        output_frames=FRAMES_PER_SCENE), **artifacts)))
                other_outputs[str(rp)] = sha256(rp)
                other_cases[case] = dict(report_path=case+'/report.json',
                    report_sha256=sha256(rp), added_pixels=0, added_nonzero=0,
                    added_bad=0, full_render_supported=True)

        summaries, results, output_graph = {}, {}, {}
        for name in POLICIES:
            mine = name == policy
            review = (self.root/name/'review').resolve()
            review.mkdir(parents=True, exist_ok=True)
            audit_path = review/'audit-inputs-frozen.json'
            body = audit_override if (audit_override and mine) else dict(
                status=reels.AUDIT_STATUS, policy=dict(schema='toy'), policy_name=name,
                calibrated_policy=self.policies[name], files=input_bindings,
                reference_files={} if empty_references else self.references,
                producers={'/unrelated': '0'*64} if (audit_producers_mismatch and mine)
                    else self.producers,
                regression_policy={}, video_requested=True)
            audit_path.write_text(json.dumps(body))
            graph = dict(outputs if mine else other_outputs)
            these = cases if mine else other_cases
            for case, item in these.items():
                graph[str(review/case/'report.json')] = item['report_sha256']
            if not mine and empty_other_outputs:
                graph = {}
            if drop_from_parent_outputs:
                # Dropped from BOTH the summary graph and the parent graph, so
                # the two still agree and only the parent-membership check can
                # fire. Dropping from one alone is caught by their comparison,
                # which would prove the wrong thing.
                for suffix in drop_from_parent_outputs:
                    for key in [k for k in graph if k.endswith(suffix)]:
                        graph.pop(key)
            summary = dict(status='complete', policy=dict(schema='toy'), policy_name=name,
                calibrated_policy=self.policies[name], audit_inputs_sha256=sha256(audit_path),
                verified_output_bindings=graph,
                cases={} if (not mine and (empty_other_policy or empty_other_roster)) else these,
                cases_with_regressions=[], regression_policy={})
            path = review/'report.json'
            path.write_text(json.dumps(summary))
            summaries[name] = summary
            output_graph.update(graph)
            output_graph[str(audit_path)] = sha256(audit_path)
            output_graph[str(path)] = sha256(path)
            recorded = path
            if wrong_summary_path and mine:
                elsewhere = self.root/'elsewhere.json'
                elsewhere.write_text(json.dumps(summary))
                recorded = elsewhere
            results[name] = dict(path=str(recorded), sha256=sha256(recorded), report=summary)
        if mismatched_embedded:
            entry = results[policy]
            results[policy] = dict(entry,
                report=dict(entry['report'], cases_with_regressions=['fabricated']))
        if drop_permissive:
            results.pop('permissive')
        if graph_extra:
            summaries[policy]['verified_output_bindings'][str(self.root/'stray.npz')] = '0'*64
            path = (self.root/policy/'review'/'report.json').resolve()
            path.write_text(json.dumps(summaries[policy]))
            results[policy] = dict(path=str(path), sha256=sha256(path), report=summaries[policy])
            output_graph[str(path)] = sha256(path)
            output_graph[str(self.root/'stray.npz')] = '0'*64
        if parent_extra:
            output_graph[str(self.root/'parent-stray.npz')] = '0'*64
        if drop_from_parent_outputs:
            for suffix in drop_from_parent_outputs:
                for key in [k for k in output_graph if k.endswith(suffix)]:
                    output_graph.pop(key)
        if policy_graph_digest:
            # The summary claims a digest the parent does not agree with.
            summary = summaries[policy]
            key = next(k for k in summary['verified_output_bindings']
                if k.endswith('comparison-preview.mp4'))
            summary['verified_output_bindings'][key] = '0'*64
            path = (self.root/policy/'review'/'report.json').resolve()
            path.write_text(json.dumps(summary))
            results[policy] = dict(path=str(path), sha256=sha256(path), report=summary)
            output_graph[str(path)] = sha256(path)
        if not no_parent:
            (self.root/'report.json').write_text(json.dumps(dict(
                status=parent_status or reels.PARENT_STATUS, policy=dict(schema='toy'),
                results=results, input_bindings=input_bindings,
                output_bindings=output_graph or {'x': 'y'}, artifact_free_claim=False,
                native_frames=(0 if bad_native_totals
                    else FRAMES_PER_SCENE*len(SCENE_ORDER)*len(CONDITIONS)*len(POLICIES)),
                native_videos=6*len(SCENE_ORDER)*len(CONDITIONS)*len(POLICIES))))
        if change_reference:
            # A reference the audit authenticated is altered after the graph
            # was written; only re-verifying the reference files sees it.
            ref = sorted(self.references)[0]
            Path(ref).write_text(json.dumps(dict(role='changed')))
        if change_leaf:
            # An authenticated leaf that is not the design or the marker, so
            # the pinned-digest checks above cannot see it and only the leaf
            # loop can.
            leaf_path.write_text(json.dumps(dict(role='something else')))

    def args(self, out):
        import argparse
        return argparse.Namespace(trial=str(self.root), policy=self.policy, out=str(out))


def _entries(trial, condition):
    """The six preview entries of one condition, through the real binding."""
    bound = bind_trial(trial.root, trial.policy)
    return [preview_entry(scene+'-'+condition, bound['cases'][scene+'-'+condition],
        bound['review'], bound['outputs']) for scene in SCENE_ORDER]


@unittest.skipUnless(_have('ffmpeg'), 'ffmpeg is required for the fixture encodes')
class ReelTests(unittest.TestCase):
    def test_a_complete_trial_assembles_both_reels_with_exact_pixels(self):
        with tempfile.TemporaryDirectory() as directory:
            trial = Trial(Path(directory)/'trial')
            out = Path(directory)/'out'
            self.assertEqual(reels.run(trial.args(out)), 0)
            report = json.loads((out/'report.json').read_text())
            self.assertEqual(report['status'], 'complete')
            self.assertFalse(report['artifact_quality_claimed'])
            # A successful run must also SAY the rechecks happened, and name
            # which reels were rehashed. Asserting only the failure direction
            # left a flag that could read false on a complete run.
            self.assertTrue(report['completed_reel_hashes_rechecked'])
            self.assertEqual(report['reels_rehashed'], sorted(CONDITIONS))
            for condition in CONDITIONS:
                reel = report['reels'][condition]
                self.assertEqual(reel['frames'], FRAMES_PER_SCENE*len(SCENE_ORDER))
                self.assertTrue(reel['pixels_match_inputs'])
                self.assertEqual(reel['decoded_pixel_sha256'], reel['expected_pixel_sha256'])
                self.assertEqual([row['case'] for row in reel['inputs']],
                    [scene+'-'+condition for scene in SCENE_ORDER])

    def test_the_reel_decodes_to_the_inputs_concatenated_in_order(self):
        with tempfile.TemporaryDirectory() as directory:
            trial = Trial(Path(directory)/'trial')
            out = Path(directory)/'out'
            out.mkdir()
            entries = _entries(trial, 'clean')
            reel = assemble(entries, out, 'clean')
            expected = streamed_digest([entry['path'] for entry in entries],
                expect_frames=FRAMES_PER_SCENE, expect_geometry=entries[0]['geometry'])
            self.assertEqual(reel['decoded_pixel_sha256'], expected)
            # And a different order must give a different stream, or the
            # comparison above could not detect a reordered reel.
            shuffled = streamed_digest([entry['path'] for entry in reversed(entries)],
                expect_frames=FRAMES_PER_SCENE, expect_geometry=entries[0]['geometry'])
            self.assertNotEqual(expected, shuffled)

    def test_scene_order_is_fixed_and_a_wrong_order_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            trial = Trial(Path(directory)/'trial')
            out = Path(directory)/'out'
            out.mkdir()
            entries = _entries(trial, 'clean')
            with self.assertRaises(Refused):
                assemble(list(reversed(entries)), out, 'clean')

    def test_a_missing_scene_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            trial = Trial(Path(directory)/'trial', scenes=SCENE_ORDER[:-1])
            out = Path(directory)/'out'
            self.assertEqual(reels.run(trial.args(out)), 1)
            report = json.loads((out/'report.json').read_text())
            self.assertEqual(report['status'], 'refused')
            self.assertIn('twelve cases', report['reason'])
            self.assertFalse(report['reels_assembled'])

    def test_a_half_finished_pair_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            trial = Trial(Path(directory)/'trial', drop_permissive=True)
            out = Path(directory)/'out'
            self.assertEqual(reels.run(trial.args(out)), 1)
            self.assertIn('both policies',
                json.loads((out/'report.json').read_text())['reason'])

    def test_a_wrong_source_membership_status_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            trial = Trial(Path(directory)/'trial', marker_status='running')
            out = Path(directory)/'out'
            self.assertEqual(reels.run(trial.args(out)), 1)
            self.assertIn('membership freeze status',
                json.loads((out/'report.json').read_text())['reason'])

    def test_a_trial_with_no_final_report_is_refused(self):
        # F2: the source membership freeze is not proof a native policy ran.
        # Without the parent report an earlier revision assembled happily.
        with tempfile.TemporaryDirectory() as directory:
            trial = Trial(Path(directory)/'trial', no_parent=True)
            out = Path(directory)/'out'
            self.assertEqual(reels.run(trial.args(out)), 1)
            self.assertIn('no final report',
                json.loads((out/'report.json').read_text())['reason'])

    def test_a_wrong_parent_status_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            trial = Trial(Path(directory)/'trial', parent_status='running')
            out = Path(directory)/'out'
            self.assertEqual(reels.run(trial.args(out)), 1)
            self.assertIn('trial status', json.loads((out/'report.json').read_text())['reason'])

    def test_inputs_that_disagree_on_geometry_are_refused_not_rescaled(self):
        with tempfile.TemporaryDirectory() as directory:
            odd = {'desk-clean': (32, 18), 'desk-grain': (32, 18)}
            trial = Trial(Path(directory)/'trial', geometry=odd)
            out = Path(directory)/'out'
            self.assertEqual(reels.run(trial.args(out)), 1)
            reason = json.loads((out/'report.json').read_text())['reason']
            self.assertIn('geometry', reason)

    def test_one_case_pointing_at_another_case_preview_is_refused(self):
        # F3: containment inside the policy review was not enough. This is the
        # reviewer's case: entry-clean pointing at platform-clean produced a
        # clean 726-frame reel carrying the platform segment twice.
        with tempfile.TemporaryDirectory() as directory:
            trial = Trial(Path(directory)/'trial',
                swap_preview={'entry-clean': 'platform-clean'})
            out = Path(directory)/'out'
            self.assertEqual(reels.run(trial.args(out)), 1)
            self.assertIn("own file", json.loads((out/'report.json').read_text())['reason'])

    def test_a_video_absent_from_the_verified_output_bindings_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            trial = Trial(Path(directory)/'trial', break_output_bindings=True)
            out = Path(directory)/'out'
            self.assertEqual(reels.run(trial.args(out)), 1)
            self.assertIn('missing from the policy graph',
                json.loads((out/'report.json').read_text())['reason'])

    def test_a_tampered_case_report_is_caught_by_the_summary_hash_join(self):
        """F2 coverage: the policy summary binds each case report by hash.

        This test originally edited a case report to redirect its preview and
        expected the path check to fire. The summary-to-case hash join now
        catches it first, which is the stronger answer, so the control asserts
        that instead. The redirect itself is covered by the swap fixture above,
        where every hash stays consistent.
        """
        with tempfile.TemporaryDirectory() as directory:
            trial = Trial(Path(directory)/'trial')
            report_path = trial.review/'entry-clean'/'report.json'
            report = json.loads(report_path.read_text())
            report['previews']['comparison']['path'] = str(
                trial.review/'platform-clean'/'comparison-preview.mp4')
            report_path.write_text(json.dumps(report))
            out = Path(directory)/'out'
            self.assertEqual(reels.run(trial.args(out)), 1)
            self.assertIn('case report hash differs',
                json.loads((out/'report.json').read_text())['reason'])

    def test_a_preview_whose_bytes_changed_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            trial = Trial(Path(directory)/'trial')
            victim = trial.review/'platform-grain'/'comparison-preview.mp4'
            _encode(victim, hue=200)
            out = Path(directory)/'out'
            self.assertEqual(reels.run(trial.args(out)), 1)
            # Caught by the per-case output verification, which hashes every
            # required file on disk, before the preview-specific check.
            self.assertIn('absent or changed on disk',
                json.loads((out/'report.json').read_text())['reason'])

    def test_a_preview_with_the_wrong_frame_count_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            trial = Trial(Path(directory)/'trial', frames=60)
            out = Path(directory)/'out'
            self.assertEqual(reels.run(trial.args(out)), 1)
            reason = json.loads((out/'report.json').read_text())['reason']
            self.assertTrue('121 frames' in reason or 'clock' in reason, reason)

    def test_a_preview_off_the_sixty_fps_clock_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            trial = Trial(Path(directory)/'trial', rate='30')
            out = Path(directory)/'out'
            self.assertEqual(reels.run(trial.args(out)), 1)
            reason = json.loads((out/'report.json').read_text())['reason']
            self.assertIn('60', reason)

    def test_a_decoded_pixel_mismatch_against_the_case_report_is_refused(self):
        # Every hash stays consistent, so only decoding the video can catch it.
        with tempfile.TemporaryDirectory() as directory:
            trial = Trial(Path(directory)/'trial', bad_digest={'coast-clean'})
            out = Path(directory)/'out'
            self.assertEqual(reels.run(trial.args(out)), 1)
            self.assertIn('decoded pixels differ',
                json.loads((out/'report.json').read_text())['reason'])

    def test_no_quality_claim_appears_in_either_outcome(self):
        with tempfile.TemporaryDirectory() as directory:
            trial = Trial(Path(directory)/'trial')
            out = Path(directory)/'out'
            reels.run(trial.args(out))
            text = (out/'report.json').read_text()
            self.assertNotIn('artifact_free', text)
            self.assertIn('"artifact_quality_claimed": false', text)
            failed = Path(directory)/'failed'
            reels.run(Trial(Path(directory)/'half', drop_permissive=True).args(failed))
            self.assertIn('"artifact_quality_claimed": false', (failed/'report.json').read_text())

    def test_the_command_is_stream_copy_with_no_filter(self):
        command = reels.concat_command(Path('/tmp/list.txt'), Path('/tmp/out.mp4'))
        self.assertIn('-c', command)
        self.assertEqual(command[command.index('-c')+1], 'copy')
        for forbidden in ('-vf', '-filter_complex', '-r', '-s', '-loop'):
            self.assertNotIn(forbidden, command)

    def test_failure_output_is_preserved_rather_than_deleted(self):
        with tempfile.TemporaryDirectory() as directory:
            trial = Trial(Path(directory)/'trial', drop_permissive=True)
            out = Path(directory)/'out'
            reels.run(trial.args(out))
            self.assertTrue((out/'report.json').exists())


    def test_a_reel_whose_pixels_differ_from_its_inputs_is_refused(self):
        """The module's central claim, and nothing else was testing it.

        Every other control here compares two values the assembler computes
        and reports, so removing the `raise` changed nothing they could see.
        This substitutes a runner that produces a WRONG reel, which is the only
        way to find out whether the verification is enforced or merely printed.
        """
        with tempfile.TemporaryDirectory() as directory:
            trial = Trial(Path(directory)/'trial')
            out = Path(directory)/'out'
            out.mkdir()
            entries = _entries(trial, 'clean')

            def wrong_order(command, **kwargs):
                # Same six segments, reversed: right length, right geometry,
                # right frame count, wrong pixels.
                listing = Path(command[command.index('-i')+1])
                listing.write_text(''.join("file '"+str(entry['path'].resolve())+"'\n"
                    for entry in reversed(entries)))
                return subprocess.run(command, capture_output=True, text=True)

            with self.assertRaises(Refused) as caught:
                assemble(entries, out, 'clean', runner=wrong_order)
            self.assertIn('pixels differ from the concatenated inputs', str(caught.exception))

    def test_a_truncated_reel_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            trial = Trial(Path(directory)/'trial')
            out = Path(directory)/'out'
            out.mkdir()
            entries = _entries(trial, 'grain')

            def short(command, **kwargs):
                listing = Path(command[command.index('-i')+1])
                listing.write_text(''.join("file '"+str(entry['path'].resolve())+"'\n"
                    for entry in entries[:5]))
                return subprocess.run(command, capture_output=True, text=True)

            with self.assertRaises(Refused) as caught:
                assemble(entries, out, 'grain', runner=short)
            self.assertIn('decoded', str(caught.exception))

    def test_reports_that_disagree_on_geometry_are_refused_even_when_files_match(self):
        # `consistent_geometry` compares the REPORTED geometry across entries.
        # The per-input decode only compares each file against the first
        # entry's report, so identical files with one mistaken report would
        # slip past it. This is the case that guard exists for.
        with tempfile.TemporaryDirectory() as directory:
            trial = Trial(Path(directory)/'trial')
            out = Path(directory)/'out'
            out.mkdir()
            entries = _entries(trial, 'clean')
            entries[3]['geometry'] = dict(entries[3]['geometry'], width=WIDTH*2)
            with self.assertRaises(Refused) as caught:
                assemble(entries, out, 'clean')
            self.assertIn('geometry', str(caught.exception))

    def test_a_parent_embedded_report_that_disagrees_with_disk_is_refused(self):
        """The hash join cannot see this: the recorded hash is correct.

        Only comparing the embedded body against the file catches a parent
        that quotes a policy summary it does not actually have.
        """
        with tempfile.TemporaryDirectory() as directory:
            trial = Trial(Path(directory)/'trial', mismatched_embedded=True)
            out = Path(directory)/'out'
            self.assertEqual(reels.run(trial.args(out)), 1)
            self.assertIn('differs from the parent embedded report',
                json.loads((out/'report.json').read_text())['reason'])

    def test_a_preview_changed_after_its_reel_was_built_is_caught(self):
        """F4: the reviewer's exact scenario, and only the recheck can see it.

        A clean preview is rewritten after BOTH reels are assembled, so every
        earlier check has already passed on the original bytes. If the videos
        are not in the frozen set, the run reports complete against a stale
        hash, which is what the previous revision did.
        """
        with tempfile.TemporaryDirectory() as directory:
            trial = Trial(Path(directory)/'trial')
            out = Path(directory)/'out'
            victim = trial.review/'entry-clean'/'comparison-preview.mp4'
            real = reels.assemble

            def after_last(entries, folder, condition, **kwargs):
                result = real(entries, folder, condition, **kwargs)
                if condition == CONDITIONS[-1]:
                    _encode(victim, hue=222)
                return result

            with mock.patch.object(reels, 'assemble', after_last):
                self.assertEqual(reels.run(trial.args(out)), 1)
            report = json.loads((out/'report.json').read_text())
            self.assertEqual(report['status'], 'refused')
            self.assertIn('changed during assembly', report['reason'])
            # Both reels really were produced, and the receipt must say so.
            self.assertEqual(sorted(report['reels_assembled']), sorted(CONDITIONS))
            self.assertFalse(report['complete_pair'])

    def test_the_freeze_covers_every_preview_and_source_before_any_decode(self):
        with tempfile.TemporaryDirectory() as directory:
            trial = Trial(Path(directory)/'trial')
            out = Path(directory)/'out'
            self.assertEqual(reels.run(trial.args(out)), 0)
            frozen = json.loads((out/'inputs-frozen.json').read_text())['frozen']
            for case, entry in trial.previews.items():
                self.assertIn(entry['path'], frozen, case)
                self.assertIn(entry['source'], frozen, case)

    def test_a_case_audited_under_the_other_policy_is_refused(self):
        """The gap root reported, now with a control.

        The previous check read a top-level `policy_name` that no real report
        carries, so it compared the policy with itself and could never fire.
        The nested block is where the runner puts it.
        """
        with tempfile.TemporaryDirectory() as directory:
            trial = Trial(Path(directory)/'trial',
                case_policy=dict(schema='toy', policy_name='permissive', threshold=THRESHOLD))
            out = Path(directory)/'out'
            self.assertEqual(reels.run(trial.args(out)), 1)
            self.assertIn('audited under policy',
                json.loads((out/'report.json').read_text())['reason'])

    def test_a_case_carrying_the_other_threshold_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            trial = Trial(Path(directory)/'trial',
                case_policy=dict(schema='toy', policy_name='conservative', threshold=1.02))
            out = Path(directory)/'out'
            self.assertEqual(reels.run(trial.args(out)), 1)
            self.assertIn('threshold differs',
                json.loads((out/'report.json').read_text())['reason'])

    def test_a_case_with_no_nested_policy_block_is_refused_not_defaulted(self):
        with tempfile.TemporaryDirectory() as directory:
            trial = Trial(Path(directory)/'trial', case_policy={'absent': True})
            out = Path(directory)/'out'
            self.assertEqual(reels.run(trial.args(out)), 1)
            reason = json.loads((out/'report.json').read_text())['reason']
            self.assertIn('audited under policy', reason)

    def test_the_other_policy_must_also_be_a_complete_trial(self):
        """Both halves, not just the one being reeled.

        A parent can name two policies while the other one has an empty case
        roster and an empty output graph. Calling that a completed two-policy
        trial, and publishing a reel of the half that did finish, would present
        it as more than it is.
        """
        # Separated, or either check alone would satisfy the pair and neither
        # could be shown to be doing its own work.
        with tempfile.TemporaryDirectory() as directory:
            trial = Trial(Path(directory)/'trial', empty_other_roster=True)
            out = Path(directory)/'out'
            self.assertEqual(reels.run(trial.args(out)), 1)
            reason = json.loads((out/'report.json').read_text())['reason']
            self.assertIn('permissive', reason)
            self.assertIn('roster', reason)

    def test_the_other_policy_must_have_a_real_output_graph(self):
        with tempfile.TemporaryDirectory() as directory:
            trial = Trial(Path(directory)/'trial', empty_other_outputs=True)
            out = Path(directory)/'out'
            self.assertEqual(reels.run(trial.args(out)), 1)
            reason = json.loads((out/'report.json').read_text())['reason']
            self.assertIn('permissive', reason)
            self.assertIn('output graph', reason)

    def test_a_summary_recorded_outside_its_own_review_is_refused(self):
        # Matching bytes do not establish role.
        with tempfile.TemporaryDirectory() as directory:
            trial = Trial(Path(directory)/'trial', wrong_summary_path=True)
            out = Path(directory)/'out'
            self.assertEqual(reels.run(trial.args(out)), 1)
            self.assertIn("review report",
                json.loads((out/'report.json').read_text())['reason'])

    def test_a_marker_with_no_cases_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            trial = Trial(Path(directory)/'trial', marker_cases={})
            out = Path(directory)/'out'
            self.assertEqual(reels.run(trial.args(out)), 1)
            self.assertIn('twelve cases',
                json.loads((out/'report.json').read_text())['reason'])

    def test_an_incomplete_audit_input_graph_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            trial = Trial(Path(directory)/'trial', audit_override=dict(
                status=reels.AUDIT_STATUS, policy=dict(schema='toy'),
                policy_name='conservative', calibrated_policy=dict(threshold=THRESHOLD),
                files={'/somewhere/unrelated': '0'*64}, video_requested=True))
            out = Path(directory)/'out'
            self.assertEqual(reels.run(trial.args(out)), 1)
            # The runner writes `audit.files == parent.input_bindings`, so a
            # graph holding only one expected entry is incomplete, not merely
            # missing the marker.
            self.assertIn('not the complete parent input graph',
                json.loads((out/'report.json').read_text())['reason'])

    def test_audit_inputs_naming_another_policy_are_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            trial = Trial(Path(directory)/'trial', audit_override=dict(
                status=reels.AUDIT_STATUS, policy=dict(schema='toy'),
                policy_name='permissive', calibrated_policy=dict(threshold=THRESHOLD),
                files={}, video_requested=True))
            out = Path(directory)/'out'
            self.assertEqual(reels.run(trial.args(out)), 1)
            self.assertIn('name another policy',
                json.loads((out/'report.json').read_text())['reason'])

    def test_a_completed_reel_changed_after_assembly_is_caught(self):
        """The clean reel's assembly-time hash predates grain assembly.

        Nothing else can see this: the inputs are all still correct, and the
        clean reel passed every check at the moment it was built. Only
        rehashing the completed outputs after BOTH reels finish catches it.
        """
        with tempfile.TemporaryDirectory() as directory:
            trial = Trial(Path(directory)/'trial')
            out = Path(directory)/'out'
            real = reels.assemble

            def corrupt_clean_after_last(entries, folder, condition, **kwargs):
                result = real(entries, folder, condition, **kwargs)
                if condition == CONDITIONS[-1]:
                    Path(result['path']).parent.joinpath(
                        CONDITIONS[0]+'-reel.mp4').write_bytes(b'not a video any more')
                return result

            with mock.patch.object(reels, 'assemble', corrupt_clean_after_last):
                self.assertEqual(reels.run(trial.args(out)), 1)
            report = json.loads((out/'report.json').read_text())
            self.assertIn('changed after assembly', report['reason'])
            self.assertEqual(sorted(report['reels_assembled']), sorted(CONDITIONS))
            self.assertFalse(report['complete_pair'])
            # The reviewer's finding: the flag claimed the rechecks were done
            # while the very first one had just failed. It must follow the work.
            self.assertFalse(report['completed_reel_hashes_rechecked'])
            self.assertEqual(report['reels_rehashed'], [])

    def test_an_input_freeze_that_drifts_during_assembly_is_caught(self):
        with tempfile.TemporaryDirectory() as directory:
            trial = Trial(Path(directory)/'trial')
            out = Path(directory)/'out'
            real = reels.assemble

            def touch_freeze(entries, folder, condition, **kwargs):
                result = real(entries, folder, condition, **kwargs)
                freeze = Path(folder)/'inputs-frozen.json'
                freeze.write_text(freeze.read_text()+'\n')
                return result

            with mock.patch.object(reels, 'assemble', touch_freeze):
                self.assertEqual(reels.run(trial.args(out)), 1)
            self.assertIn('input freeze changed',
                json.loads((out/'report.json').read_text())['reason'])

    def test_a_case_report_missing_from_the_parent_output_graph_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            trial = Trial(Path(directory)/'trial',
                drop_from_parent_outputs=['entry-clean/report.json'])
            out = Path(directory)/'out'
            self.assertEqual(reels.run(trial.args(out)), 1)
            self.assertIn('not in the parent output graph',
                json.loads((out/'report.json').read_text())['reason'])

    def test_a_policy_graph_digest_the_parent_disputes_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            trial = Trial(Path(directory)/'trial', policy_graph_digest=True)
            out = Path(directory)/'out'
            self.assertEqual(reels.run(trial.args(out)), 1)
            self.assertIn('absent or differs in the parent',
                json.loads((out/'report.json').read_text())['reason'])

    def test_a_parent_input_graph_beyond_the_marker_bindings_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            trial = Trial(Path(directory)/'trial', parent_inputs_extra=True)
            out = Path(directory)/'out'
            self.assertEqual(reels.run(trial.args(out)), 1)
            self.assertIn('marker bindings plus the marker digest',
                json.loads((out/'report.json').read_text())['reason'])

    def test_a_marker_that_does_not_bind_its_design_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            trial = Trial(Path(directory)/'trial', marker_design_mismatch=True)
            out = Path(directory)/'out'
            self.assertEqual(reels.run(trial.args(out)), 1)
            self.assertIn('does not bind this suite design',
                json.loads((out/'report.json').read_text())['reason'])

    def test_an_authenticated_leaf_changed_on_disk_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            trial = Trial(Path(directory)/'trial', change_leaf=True)
            out = Path(directory)/'out'
            self.assertEqual(reels.run(trial.args(out)), 1)
            self.assertIn('leaf is absent or changed',
                json.loads((out/'report.json').read_text())['reason'])

    def test_audit_inputs_missing_from_the_parent_output_graph_are_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            trial = Trial(Path(directory)/'trial',
                drop_from_parent_outputs=['audit-inputs-frozen.json'])
            out = Path(directory)/'out'
            self.assertEqual(reels.run(trial.args(out)), 1)
            self.assertIn('audit inputs is not in the parent output graph',
                json.loads((out/'report.json').read_text())['reason'])

    def test_a_policy_summary_missing_from_the_parent_output_graph_is_refused(self):
        # The summary is bound by the parent's `results` AND must appear in its
        # output graph; the first does not imply the second.
        with tempfile.TemporaryDirectory() as directory:
            trial = Trial(Path(directory)/'trial',
                drop_from_parent_outputs=['review/report.json'])
            out = Path(directory)/'out'
            self.assertEqual(reels.run(trial.args(out)), 1)
            self.assertIn('policy review summary is not in the parent output graph',
                json.loads((out/'report.json').read_text())['reason'])

    def test_a_wrong_canonical_role_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            trial = Trial(Path(directory)/'trial', damage='canonical_role')
            out = Path(directory)/'out'
            self.assertEqual(reels.run(trial.args(out)), 1)
            self.assertIn('canonical artifact identity differs',
                json.loads((out/'report.json').read_text())['reason'])

    def test_a_map_recorded_at_the_wrong_index_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            trial = Trial(Path(directory)/'trial', damage='map_identity')
            out = Path(directory)/'out'
            self.assertEqual(reels.run(trial.args(out)), 1)
            self.assertIn('frame map identity or order differs',
                json.loads((out/'report.json').read_text())['reason'])

    def test_a_case_missing_a_media_role_is_refused(self):
        # The reel only reads `comparison`, so a missing `result` is invisible
        # to everything the reel needs; the completeness claim still requires it.
        with tempfile.TemporaryDirectory() as directory:
            trial = Trial(Path(directory)/'trial', damage='drop_role')
            out = Path(directory)/'out'
            self.assertEqual(reels.run(trial.args(out)), 1)
            self.assertIn('all three media roles',
                json.loads((out/'report.json').read_text())['reason'])

    def test_a_media_role_on_the_wrong_clock_is_refused(self):
        # The original is the 24 fps source; recording it at 60 would make a
        # 49-frame export claim the output clock.
        with tempfile.TemporaryDirectory() as directory:
            trial = Trial(Path(directory)/'trial', damage='role_clock')
            out = Path(directory)/'out'
            self.assertEqual(reels.run(trial.args(out)), 1)
            self.assertIn('clock is not', json.loads((out/'report.json').read_text())['reason'])

    def test_a_zero_native_frame_total_is_refused(self):
        # A trial claiming completion while reporting no rendered frames.
        with tempfile.TemporaryDirectory() as directory:
            trial = Trial(Path(directory)/'trial', bad_native_totals=True)
            out = Path(directory)/'out'
            self.assertEqual(reels.run(trial.args(out)), 1)
            self.assertIn('native frame total',
                json.loads((out/'report.json').read_text())['reason'])

    def test_audit_producers_disagreeing_with_the_design_are_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            trial = Trial(Path(directory)/'trial', audit_producers_mismatch=True)
            out = Path(directory)/'out'
            self.assertEqual(reels.run(trial.args(out)), 1)
            self.assertIn('audit producers differ from the suite design',
                json.loads((out/'report.json').read_text())['reason'])

    def test_a_membership_receipt_pointing_at_nothing_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            trial = Trial(Path(directory)/'trial', bad_membership_receipt=True)
            out = Path(directory)/'out'
            self.assertEqual(reels.run(trial.args(out)), 1)
            # Now caught by the exact-path join, which is stronger: a receipt
            # pointing anywhere but this case and policy's own file is refused
            # before its hash is even considered.
            self.assertIn("receipt is not this case and policy's own file",
                json.loads((out/'report.json').read_text())['reason'])

    def test_a_canonical_role_set_that_is_not_a_and_b_is_refused(self):
        # Distinct from a wrong recorded PATH: here the roles themselves are
        # wrong, which the path check cannot see because it iterates the keys
        # it was given.
        with tempfile.TemporaryDirectory() as directory:
            trial = Trial(Path(directory)/'trial', damage='canonical_keys')
            out = Path(directory)/'out'
            self.assertEqual(reels.run(trial.args(out)), 1)
            self.assertIn('canonical roles are not exactly a and b',
                json.loads((out/'report.json').read_text())['reason'])

    def test_an_unexpected_exception_still_produces_a_partial_receipt(self):
        """R4: not every failure is a policy refusal.

        Deleting a completed reel makes the rehash raise FileNotFoundError.
        Letting that escape would leave the grain reel on disk with no report
        at all, which is worse than a refusal because nothing records what
        exists. The receipt must name it as an unexpected failure rather than
        dress it up as a refusal.
        """
        with tempfile.TemporaryDirectory() as directory:
            trial = Trial(Path(directory)/'trial')
            out = Path(directory)/'out'
            real = reels.assemble

            def delete_clean_after_last(entries, folder, condition, **kwargs):
                result = real(entries, folder, condition, **kwargs)
                if condition == CONDITIONS[-1]:
                    Path(folder).joinpath(CONDITIONS[0]+'-reel.mp4').unlink()
                return result

            with mock.patch.object(reels, 'assemble', delete_clean_after_last):
                self.assertEqual(reels.run(trial.args(out)), 1)
            report = json.loads((out/'report.json').read_text())
            self.assertEqual(report['status'], 'failed')
            self.assertFalse(report['expected_failure'])
            self.assertEqual(report['error_type'], 'FileNotFoundError')
            self.assertEqual(sorted(report['reels_assembled']), sorted(CONDITIONS))
            self.assertFalse(report['complete_pair'])
            # The grain reel is real and still on disk; the receipt says so.
            self.assertIn(CONDITIONS[-1], report['completed_reel_hashes_now'])

    # --- the actual-run blocker, as a POSITIVE case ---

    def test_a_nonempty_reference_graph_is_accepted(self):
        """The regression for the shadowing blocker.

        An empty `reference_files` left the reference loop unexecuted, so a
        rebinding of the policy name to a pathname was invisible to all 52
        controls and would have refused every real trial. The fixture now
        supplies a real nonempty graph, and this asserts the run SUCCEEDS.
        """
        with tempfile.TemporaryDirectory() as directory:
            trial = Trial(Path(directory)/'trial')
            self.assertGreaterEqual(len(trial.references), 3)
            out = Path(directory)/'out'
            self.assertEqual(reels.run(trial.args(out)), 0)
            report = json.loads((out/'report.json').read_text())
            self.assertTrue(report['published'] if 'published' in report else True)
            self.assertEqual(report['status'], 'complete')
            self.assertTrue(report['complete_pair'])

    def test_a_changed_audit_reference_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            trial = Trial(Path(directory)/'trial', change_reference=True)
            out = Path(directory)/'out'
            self.assertEqual(reels.run(trial.args(out)), 1)
            self.assertIn('audit reference file is absent or changed',
                json.loads((out/'report.json').read_text())['reason'])

    # --- receipt body joins ---

    def test_a_receipt_whose_body_the_marker_misquotes_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            trial = Trial(Path(directory)/'trial', receipt_body={'_embedded_differs': True})
            out = Path(directory)/'out'
            self.assertEqual(reels.run(trial.args(out)), 1)
            self.assertIn('marker embedded receipt differs from the file',
                json.loads((out/'report.json').read_text())['reason'])

    def test_a_receipt_missing_its_completion_fields_is_refused(self):
        for damage, fragment in ((dict(status='something-else'), 'receipt status'),
                (dict(native_target_access=True), 'claims native target access'),
                (dict(frames=[]), 'frames are not 0..120'),
                (dict(membership=dict(status='x', frames=3,
                    original_fingerprints_verified=1)), 'join block is incomplete')):
            with tempfile.TemporaryDirectory() as directory:
                trial = Trial(Path(directory)/'trial', receipt_body=damage)
                out = Path(directory)/'out'
                self.assertEqual(reels.run(trial.args(out)), 1, damage)
                self.assertIn(fragment,
                    json.loads((out/'report.json').read_text())['reason'], damage)

    # --- graph exactness and remaining joins ---

    def test_a_policy_graph_with_an_entry_no_case_requires_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            trial = Trial(Path(directory)/'trial', graph_extra=True)
            out = Path(directory)/'out'
            self.assertEqual(reels.run(trial.args(out)), 1)
            self.assertIn('entries no case requires',
                json.loads((out/'report.json').read_text())['reason'])

    def test_a_parent_graph_with_an_entry_no_policy_requires_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            trial = Trial(Path(directory)/'trial', parent_extra=True)
            out = Path(directory)/'out'
            self.assertEqual(reels.run(trial.args(out)), 1)
            self.assertIn('entries no policy requires',
                json.loads((out/'report.json').read_text())['reason'])

    def test_a_wrong_source_side_clock_is_refused(self):
        # The output side alone was checked; a case claiming 121 source frames
        # at 60 fps would have passed.
        with tempfile.TemporaryDirectory() as directory:
            trial = Trial(Path(directory)/'trial', bad_source_clock=True)
            out = Path(directory)/'out'
            self.assertEqual(reels.run(trial.args(out)), 1)
            self.assertIn('case clock differs',
                json.loads((out/'report.json').read_text())['reason'])

    def test_design_inputs_absent_from_the_marker_graph_are_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            trial = Trial(Path(directory)/'trial', design_input_drift=True)
            out = Path(directory)/'out'
            self.assertEqual(reels.run(trial.args(out)), 1)
            self.assertIn('suite design input is absent or differs in the marker graph',
                json.loads((out/'report.json').read_text())['reason'])

if __name__ == '__main__':
    unittest.main()
