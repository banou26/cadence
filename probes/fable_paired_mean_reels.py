"""Assemble current-only comparison reels from one completed policy review.

Implements `work/fable/PAIRED_MEAN_REELS_PROTOCOL.md`. It joins the six
per-scene comparison previews that root's renderer already produced into one
clean reel and one grain reel, by stream copy, and then proves the join changed
no pixel.

It renders nothing, scores nothing, admits nothing and compares no policy with
any other. Each preview already carries that policy's result beside the
original, and a preview belonging to a different trial or policy is refused
rather than skipped, which is what makes the output current-only.

The reel is not a quality claim. No field here asserts the video is artifact
free, and an ordinary regression review must assemble exactly like any other.

Three things can fail, and each is meant to:

- An input that is not 121 frames at exactly 60 rational fps, on the exact
  output clock, or whose decoded pixels disagree with the case report that
  names it.
- Inputs that disagree on codec, pixel format or geometry. Stream copy cannot
  reconcile that, so it is refused rather than quietly re-encoded.
- The assembled reel decoding to anything other than the six inputs' pixels
  concatenated in order. Producing a file proves nothing; this is the check
  that makes the pixel claim a measurement.

    OPENBLAS_NUM_THREADS=1 ./py -m probes.fable_paired_mean_reels \
      --trial <trial dir> --policy conservative --out work/fable/reels-v1
"""
import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ROOT = Path(__file__).resolve().parents[1]
POLICIES = ('conservative', 'permissive')
MARKER = 'both-policies-all-memberships-frozen.json'
MARKER_STATUS = 'all24_case_policy_memberships_complete_before_any_target'
PARENT_STATUS = 'complete_two_policy_native_trials'
DESIGN_STATUS = 'both_policies_all12_frozen_before_new_query_or_target'
AUDIT_STATUS = 'complete_both_policy_memberships_before_native'
RECEIPT_STATUS = 'complete_paired_mean_membership_archive'
MEMBERSHIP_STATUS = 'complete_source_context_membership_join'
PRODUCERS = ('probes/fable_paired_mean_reels.py', 'eval/test_fable_paired_mean_reels.py',
    'work/fable/PAIRED_MEAN_REELS_PROTOCOL.md')
SCENE_ORDER = ('entry', 'platform', 'desk', 'coast', 'forest-scout', 'courtyard-lift')
CONDITIONS = ('clean', 'grain')
FPS = Fraction(60)
FRAMES_PER_SCENE = 121
GEOMETRY_KEYS = ('codec', 'pixel_format', 'width', 'height')
MEDIA_ROLES = ('original', 'result', 'comparison')
# The runner's own clocks: the original is the 24 fps source, the result and
# the side-by-side comparison are the 60 fps output.
ROLE_CLOCK = dict(original=(49, Fraction(24)), result=(FRAMES_PER_SCENE, FPS),
    comparison=(FRAMES_PER_SCENE, FPS))
CANONICAL = ('a', 'b')


class Refused(Exception):
    """A binding or a requirement did not hold. Nothing is assembled."""


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def _join(condition, message):
    return Refused(condition+': '+message)


def bind_trial(trial, policy):
    """Bind the whole graph root actually writes, with no fallback anywhere.

    Parent, suite design, source marker, per-policy audit inputs, BOTH policy
    summaries with complete rosters, and every case joined to its own key. Each
    field below was read from `probes/run_paired_mean_trial.py`. A missing
    field is a refusal, never a default: an absent value that silently becomes
    the value being checked for is how the previous revision's case-policy
    check came to be unfailable.
    """
    trial = Path(trial).resolve()
    if policy not in POLICIES:
        raise Refused('unknown policy '+repr(policy))
    parent_path = trial/'report.json'
    if not parent_path.exists():
        raise Refused('trial carries no final report; no native trial has completed')
    parent = json.loads(parent_path.read_text())
    if parent.get('status') != PARENT_STATUS:
        raise Refused('trial status is '+repr(parent.get('status'))+', not '+PARENT_STATUS)
    results = parent.get('results') or {}
    if set(results) != set(POLICIES):
        raise Refused('trial results do not bind both policies: '+repr(sorted(results)))
    inputs = parent.get('input_bindings') or {}
    outputs_graph = parent.get('output_bindings') or {}
    if not inputs or not outputs_graph:
        raise Refused('trial parent carries no input or output binding graph')

    def in_graph(path, graph, what):
        """A file must appear in the named PARENT graph at its own digest."""
        key = str(Path(path).resolve())
        expected = graph.get(key)
        if expected is None:
            raise Refused(what+' is not in the parent output graph: '+key)
        if not Path(path).exists():
            raise Refused(what+' is absent: '+key)
        actual = sha256(path)
        if actual != expected:
            raise Refused(what+' differs from the parent output digest: '+key)
        return actual

    def bound_at(path, graph, what):
        """A file's hash must equal the digest the PARENT recorded, not its own."""
        key = str(Path(path).resolve())
        expected = graph.get(key)
        if expected is None:
            raise Refused(what+' is not in the parent graph: '+key)
        if not Path(path).exists():
            raise Refused(what+' is absent: '+key)
        actual = sha256(path)
        if actual != expected:
            raise Refused(what+' differs from the parent pinned digest: '+key)
        return actual

    bound = {str(parent_path): sha256(parent_path)}
    design_path = trial/'suite-design.json'
    bound[str(design_path)] = bound_at(design_path, inputs, 'suite design')
    design = json.loads(design_path.read_text())
    if design.get('status') != DESIGN_STATUS:
        raise Refused('suite design status is '+repr(design.get('status')))
    marker_path = trial/MARKER
    bound[str(marker_path)] = bound_at(marker_path, inputs, 'source membership freeze')
    membership = json.loads(marker_path.read_text())
    if membership.get('status') != MARKER_STATUS:
        raise Refused('source membership freeze status is '+repr(membership.get('status')))
    expected_cases = {scene+'-'+condition for scene in SCENE_ORDER for condition in CONDITIONS}
    marker_cases = membership.get('cases') or {}
    if set(marker_cases) != expected_cases:
        raise Refused('source membership freeze does not carry the twelve cases')
    for case, item in marker_cases.items():
        if set(item or {}) != set(POLICIES):
            raise Refused('source membership lacks both policies for '+case)
    policies = membership.get('policies') or {}
    if set(policies) != set(POLICIES):
        raise Refused('source membership freeze does not carry both policies')
    if design.get('policies') != policies or sorted(design.get('cases') or []) != sorted(expected_cases):
        raise Refused('suite design and source membership disagree on policies or cases')
    if membership.get('suite_design_sha256') != bound[str(design_path)]:
        raise Refused('source membership freeze does not bind this suite design')
    # The parent input graph IS the marker's own bindings plus the marker.
    # A non-empty graph carrying one expected entry is not the same graph.
    marker_bindings = membership.get('bindings')
    if not isinstance(marker_bindings, dict):
        raise Refused('source membership freeze carries no bindings')
    expected_inputs = dict(marker_bindings)
    expected_inputs[str(marker_path)] = bound[str(marker_path)]
    if inputs != expected_inputs:
        raise Refused('parent input graph is not the marker bindings plus the marker digest')
    for name, digest in sorted(marker_bindings.items()):
        if not Path(name).exists() or sha256(name) != digest:
            raise Refused('authenticated input leaf is absent or changed: '+name)
        bound[name] = digest

    if parent.get('native_frames') != FRAMES_PER_SCENE*len(SCENE_ORDER)*len(CONDITIONS)*len(POLICIES):
        raise Refused('parent native frame total is '+repr(parent.get('native_frames')))
    if parent.get('native_videos') != len(MEDIA_ROLES)*2*len(SCENE_ORDER)*len(CONDITIONS)*len(POLICIES):
        raise Refused('parent native video total is '+repr(parent.get('native_videos')))
    design_inputs = design.get('input_bindings') or {}
    if not design_inputs:
        raise Refused('suite design carries no input bindings')
    # The marker's bindings are the design's plus the design itself, so every
    # design entry must appear in the marker graph at the same digest.
    for name, digest in sorted(design_inputs.items()):
        if marker_bindings.get(name) != digest:
            raise Refused('suite design input is absent or differs in the marker graph: '+name)
    for name, digest in sorted((design.get('producers') or {}).items()):
        if not Path(name).exists() or sha256(name) != digest:
            raise Refused('suite design producer is absent or changed: '+name)
    for case, item in sorted(marker_cases.items()):
        for name, receipt in sorted((item or {}).items()):
            path = receipt.get('path')
            expected = trial/'source-membership'/case/name/'membership'/'report.json'
            if not path or Path(path).resolve() != expected.resolve():
                raise Refused('source membership receipt is not this case and policy\'s own '
                    'file: '+case+' '+name)
            if not Path(path).exists() or sha256(path) != receipt.get('sha256'):
                raise Refused('source membership receipt is absent or changed: '+case+' '+name)
            body = json.loads(Path(path).read_text())
            # Path and hash say WHICH file this is; they say nothing about what
            # it contains. The marker's embedded copy must equal the file, and
            # the file must carry the runner's own completion fields.
            if receipt.get('report') != body:
                raise Refused('marker embedded receipt differs from the file: '+case+' '+name)
            if body.get('status') != RECEIPT_STATUS:
                raise Refused('membership receipt status is '+repr(body.get('status'))
                    +': '+case+' '+name)
            if body.get('key') != case:
                raise Refused('source membership receipt names another case: '+case+' '+name)
            if body.get('native_target_access') is not False:
                raise Refused('membership receipt claims native target access: '+case+' '+name)
            indices = [row.get('output_index') for row in (body.get('frames') or [])]
            if indices != list(range(FRAMES_PER_SCENE)):
                raise Refused('membership receipt frames are not 0..120: '+case+' '+name)
            block = body.get('membership') or {}
            if (block.get('status') != MEMBERSHIP_STATUS
                    or block.get('frames') != FRAMES_PER_SCENE
                    or block.get('original_fingerprints_verified') != 49):
                raise Refused('membership receipt join block is incomplete: '+case+' '+name)
            bound[str(Path(path).resolve())] = receipt['sha256']
    summaries, audits, all_cases, policy_graphs = {}, {}, {}, {}
    for name in POLICIES:
        entry = results[name]
        path = Path(entry['path']).resolve()
        if path != trial/name/'review'/'report.json':
            raise Refused('policy result path is not this policy\'s review report: '+name)
        if not path.exists():
            raise Refused('policy review summary is absent: '+name)
        actual = sha256(path)
        if actual != entry.get('sha256'):
            raise Refused('policy review summary hash differs from the parent: '+name)
        summary = json.loads(path.read_text())
        if summary != entry.get('report'):
            raise Refused('policy review summary differs from the parent embedded report: '+name)
        if summary.get('status') != 'complete' or summary.get('policy_name') != name:
            raise Refused('policy review is not a completed '+name+' review')
        if not isinstance(summary.get('policy'), dict):
            raise Refused('policy block is not a dictionary: '+name)
        if summary.get('calibrated_policy') != policies[name]:
            raise Refused('policy calibrated policy differs from the frozen source: '+name)
        if set(summary.get('cases') or {}) != expected_cases:
            raise Refused('policy case roster is not exactly the twelve expected: '+name)
        graph = summary.get('verified_output_bindings') or {}
        if not graph:
            raise Refused('policy has an empty verified output graph: '+name)
        # The summary's own graph must be part of the parent's, digest for digest.
        for key, digest in sorted(graph.items()):
            if outputs_graph.get(key) != digest:
                raise Refused('policy output binding is absent or differs in the parent: '
                    +name+' '+key)
        in_graph(path, outputs_graph, 'policy review summary')
        bound[str(path)] = actual

        review = (trial/name/'review').resolve()
        audit_path = review/'audit-inputs-frozen.json'
        if not audit_path.exists() or sha256(audit_path) != summary['audit_inputs_sha256']:
            raise Refused('audit inputs are absent or differ from the policy summary: '+name)
        in_graph(audit_path, outputs_graph, 'audit inputs')
        audit = json.loads(audit_path.read_text())
        if audit.get('status') != AUDIT_STATUS:
            raise Refused('audit inputs status is '+repr(audit.get('status'))+': '+name)
        if audit.get('policy_name') != name:
            raise Refused('audit inputs name another policy: '+repr(audit.get('policy_name')))
        if audit.get('calibrated_policy') != policies[name]:
            raise Refused('audit inputs disagree with the frozen calibrated policy: '+name)
        # The runner writes audit.files == parent.input_bindings, so anything
        # less is an incomplete graph however many entries it happens to hold.
        if (audit.get('files') or {}) != inputs:
            raise Refused('audit input graph is not the complete parent input graph: '+name)
        if audit.get('video_requested') is not True:
            raise Refused('audit inputs did not request video: '+name)
        # Bodies joined to their actual owners, not merely surrounded by
        # correct hashes.
        if audit.get('producers') != (design.get('producers') or {}):
            raise Refused('audit producers differ from the suite design: '+name)
        for owner, label in ((parent, 'parent'), (design, 'suite design'),
                (membership, 'source membership')):
            if audit.get('policy') != owner.get('policy'):
                raise Refused('audit policy body differs from the '+label+': '+name)
        # Distinct target: reusing `name` here rebound the POLICY to a
        # pathname and corrupted every lookup after it. The fixture had an
        # empty reference set, so the loop never ran and nothing saw it.
        for reference, digest in sorted((audit.get('reference_files') or {}).items()):
            if not Path(reference).exists() or sha256(reference) != digest:
                raise Refused('audit reference file is absent or changed: '+reference)
        if audit.get('regression_policy') != summary.get('regression_policy'):
            raise Refused('audit regression policy differs from the summary: '+name)
        bound[str(audit_path)] = summary['audit_inputs_sha256']

        # BOTH policies' case files are opened. Registry keys alone would let
        # the other policy keep twelve names over absent or wrong files.
        cases, expected_graph = {}, {}
        for case in sorted(expected_cases):
            item = summary['cases'][case]
            if item.get('report_path') != case+'/report.json':
                raise Refused('case report path differs in the summary: '+name+' '+case)
            case_path = review/case/'report.json'
            if not case_path.exists():
                raise Refused('case report is absent: '+name+' '+case)
            case_actual = sha256(case_path)
            if case_actual != item.get('report_sha256'):
                raise Refused('case report hash differs from the policy summary: '+name+' '+case)
            in_graph(case_path, outputs_graph, 'case report')
            report = json.loads(case_path.read_text())
            scene, _, condition = case.rpartition('-')
            if report.get('status') != 'complete':
                raise Refused('case report is not complete: '+name+' '+case)
            if report.get('scene_id') != scene or report.get('condition') != condition:
                raise Refused('case scene or condition differs from its key: '+name+' '+case)
            block = report.get('policy')
            if not isinstance(block, dict):
                raise Refused('case policy block is not a dictionary: '+name+' '+case)
            if block.get('policy_name') != name:
                raise Refused('case was audited under policy '
                    +repr(block.get('policy_name'))+', not '+name+': '+case)
            if block.get('threshold') != policies[name].get('threshold'):
                raise Refused('case threshold differs from the frozen policy: '+name+' '+case)
            clock = report.get('clock') or {}
            if (clock.get('output_frames') != FRAMES_PER_SCENE or clock.get('output_fps') != 60
                    or clock.get('source_frames') != 49 or clock.get('source_fps') != 24):
                raise Refused('case clock differs: '+name+' '+case)
            required = verify_case_graph(review, case, report, graph, outputs_graph)
            required[str((review/case/'membership-replay.json').resolve())] = verify_replay(
                review, case, name, marker_cases)
            # Every verified leaf is retained for the final recheck, not just
            # the comparison media the reel happens to consume.
            for leaf, digest in required.items():
                bound[leaf] = digest if digest is not None else graph[leaf]
            expected_graph.update({leaf: bound[leaf] for leaf in required})
            bound[str(case_path)] = case_actual
            cases[case] = report
        # No arbitrary extras: the policy graph is exactly its cases' required
        # entries, and nothing else.
        extra = sorted(set(graph)-set(expected_graph))
        if extra:
            raise Refused('policy output graph carries entries no case requires: '
                +name+' '+repr([Path(e).name for e in extra[:4]]))
        missing = sorted(set(expected_graph)-set(graph))
        if missing:
            raise Refused('policy output graph is missing required entries: '+name)
        policy_graphs[name] = dict(expected_graph)
        policy_graphs[name][str(path)] = actual
        policy_graphs[name][str(audit_path)] = summary['audit_inputs_sha256']
        summaries[name], audits[name], all_cases[name] = summary, audit, cases

    combined = {}
    for name in POLICIES:
        combined.update(policy_graphs[name])
    extra = sorted(set(outputs_graph)-set(combined))
    if extra:
        raise Refused('parent output graph carries entries no policy requires: '
            +repr([Path(e).name for e in extra[:4]]))
    missing = sorted(set(combined)-set(outputs_graph))
    if missing:
        raise Refused('parent output graph is missing required entries')

    summary = summaries[policy]
    review = (trial/policy/'review').resolve()
    outputs = summary['verified_output_bindings']
    cases = all_cases[policy]

    return dict(trial=str(trial), policy=policy, parent=parent, summary=summary, cases=cases,
        bound=bound, review=review, outputs=outputs, membership=membership, design=design,
        audit=audits[policy], policies=policies)


def required_case_entries(review, case, report):
    """The exact set of output files this case must have produced.

    Reconstructed rather than read from a registry: a policy could otherwise
    omit its canonicals, its maps, its replay or four of its six media and
    still satisfy a check that only looks at what it declared.
    """
    folder = (Path(review)/case).resolve()
    entries = {str(folder/'report.json'): None}
    canonical = report.get('canonical_files') or {}
    if set(canonical) != set(CANONICAL):
        raise Refused('case canonical roles are not exactly a and b: '+case)
    for identity, item in sorted(canonical.items()):
        if item.get('path') != 'current-'+identity+'.npz':
            raise Refused('canonical artifact identity differs: '+case+' '+identity)
        entries[str(folder/item['path'])] = item['sha256']
    frames = report.get('frames') or []
    if len(frames) != FRAMES_PER_SCENE:
        raise Refused('case does not carry 121 output frames: '+case)
    for index, row in enumerate(frames):
        item = row.get('error_map') or {}
        if row.get('output_index') != index or item.get('path') != 'maps/%05d.npz' % index:
            raise Refused('frame map identity or order differs: '+case+' at '+str(index))
        entries[str(folder/item['path'])] = item['sha256']
    exports, previews = report.get('exports') or {}, report.get('previews') or {}
    if set(exports) != set(MEDIA_ROLES) or set(previews) != set(MEDIA_ROLES):
        raise Refused('case does not carry all three media roles: '+case)
    for role in MEDIA_ROLES:
        raw, preview = exports[role], previews[role]
        raw_path, preview_path = Path(raw['path']).resolve(), Path(preview['path']).resolve()
        if raw_path != folder/(role+'-rgb8.mp4'):
            raise Refused('export is not this role\'s own file: '+case+' '+role)
        if preview_path != folder/(role+'-preview.mp4'):
            raise Refused('preview is not this role\'s own file: '+case+' '+role)
        if Path(preview.get('source', '')).resolve() != raw_path:
            raise Refused('preview source is not its own export: '+case+' '+role)
        if preview.get('source_file_sha256') != raw.get('file_sha256'):
            raise Refused('preview source hash differs from its export: '+case+' '+role)
        count, rate = ROLE_CLOCK[role]
        for label, item in (('export', raw), ('preview', preview)):
            if int(item.get('frames', -1)) != count:
                raise Refused('%s %s is not %d frames: %s' % (role, label, count, case))
            if Fraction(str(item.get('rate'))) != rate:
                raise Refused('%s %s clock is not %s: %s' % (role, label, rate, case))
        entries[str(raw_path)] = raw['file_sha256']
        entries[str(preview_path)] = preview['file_sha256']
    entries[str(folder/'membership-replay.json')] = None
    return entries


def verify_replay(review, case, policy, receipts):
    """The case's replay must join back to that case and policy's receipt.

    Existence and a matching hash were not enough: a correctly hashed replay
    belonging to another case would have satisfied both.
    """
    path = (Path(review)/case/'membership-replay.json').resolve()
    body = json.loads(path.read_text())
    if set(body) != {'frames', 'saved_source_membership_matched', 'membership_report_sha256'}:
        raise Refused('membership replay fields differ: '+case)
    if body.get('frames') != FRAMES_PER_SCENE:
        raise Refused('membership replay is not 121 frames: '+case)
    if body.get('saved_source_membership_matched') is not True:
        raise Refused('membership replay did not match its saved source: '+case)
    receipt = (receipts.get(case) or {}).get(policy) or {}
    if body.get('membership_report_sha256') != receipt.get('sha256'):
        raise Refused('membership replay does not bind this case and policy\'s receipt: '+case)
    return sha256(path)


def verify_case_graph(review, case, report, graph, outputs_graph):
    """Every required entry must be in the policy graph and the parent graph."""
    required = required_case_entries(review, case, report)
    missing = sorted(name for name in required if name not in graph)
    if missing:
        raise Refused('case output entries missing from the policy graph: '
            +case+' '+repr([Path(n).name for n in missing[:4]]))
    for name, digest in sorted(required.items()):
        recorded = graph[name]
        if digest is not None and recorded != digest:
            raise Refused('case output digest differs from the case report: '
                +case+' '+Path(name).name)
        if outputs_graph.get(name) != recorded:
            raise Refused('case output entry is absent or differs in the parent graph: '
                +case+' '+Path(name).name)
        if not Path(name).exists() or sha256(name) != recorded:
            raise Refused('case output file is absent or changed on disk: '
                +case+' '+Path(name).name)
    return required


def preview_entry(case, report, review, outputs):
    """The exact current case's comparison preview, joined to its own source.

    Directory containment alone let one case point at another's preview: a
    reel could then carry the platform segment twice and still decode to 726
    frames on a clean clock. The join is therefore to the exact path this case
    must own, to its own comparison RGB8 export, and to the policy's verified
    output bindings.
    """
    previews, exports = report.get('previews') or {}, report.get('exports') or {}
    entry, export = previews.get('comparison'), exports.get('comparison')
    if not entry or not export:
        raise Refused('case has no comparison preview or export: '+case)
    folder = (review/case).resolve()
    path, source = Path(entry['path']).resolve(), Path(entry.get('source', '')).resolve()
    if path != folder/'comparison-preview.mp4':
        raise Refused('comparison preview is not this case\'s own file: '+case)
    if source != folder/'comparison-rgb8.mp4':
        raise Refused('preview source is not this case\'s own export: '+case)
    if Path(export['path']).resolve() != source:
        raise Refused('export path differs from the preview source: '+case)
    if entry.get('source_file_sha256') != export.get('file_sha256'):
        raise Refused('preview source hash differs from the export: '+case)
    # The per-case graph verification in `bind_trial` already requires both
    # of these in the policy and parent graphs at these digests, so a check
    # here could never fire on its own and is deliberately not repeated.
    if not path.exists():
        raise Refused('comparison preview is absent: '+case)
    actual = sha256(path)
    if actual != entry['file_sha256']:
        raise Refused('comparison preview hash differs from its report: '+case)
    if int(entry.get('frames', -1)) != FRAMES_PER_SCENE:
        raise Refused('comparison preview is not 121 frames: '+case)
    if Fraction(str(entry.get('rate'))) != FPS:
        raise Refused('comparison preview rate is not exactly 60: '+case)
    return dict(case=case, path=path, source=source, file_sha256=actual,
        source_file_sha256=export['file_sha256'],
        decoded_pixel_sha256=entry['decoded_pixel_sha256'],
        geometry={key: entry.get(key) for key in GEOMETRY_KEYS})


def decode_into(path, digest, *, expect_frames, expect_geometry=None, offset=0):
    """Decode one video into a running digest, checking its clock and geometry.

    Reused shape from the preserved assembler's `decoded_frames`: every
    presentation timestamp must sit exactly on `index/FPS` under the stream's
    own time base, so a rounded or drifting clock cannot pass as exact.
    `offset` lets a segment be checked at its position within a joined reel.
    """
    import av
    count, geometry = 0, None
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_count = 1
        if Fraction(stream.average_rate) != FPS:
            raise Refused('decoded rate is not exactly 60: '+str(path))
        geometry = dict(codec=stream.codec_context.name,
            pixel_format=stream.codec_context.pix_fmt,
            width=stream.codec_context.width, height=stream.codec_context.height)
        if expect_geometry is not None and geometry != expect_geometry:
            raise Refused('decoded geometry differs from the report: '+str(path))
        for index, frame in enumerate(container.decode(stream)):
            if frame.pts is None or frame.pts*frame.time_base != Fraction(index+offset, 1)/FPS:
                raise Refused('timestamp is not on the exact output clock: '+str(path))
            digest.update(frame.to_ndarray(format='bgr24').tobytes())
            count += 1
    if count != expect_frames:
        raise Refused('decoded %d frames, expected %d: %s' % (count, expect_frames, path))
    return count, geometry


def decoded_digest(path, *, expect_frames, expect_geometry=None, offset=0):
    """One video's own pixel digest, for comparison with its case report."""
    digest = hashlib.sha256()
    count, geometry = decode_into(path, digest, expect_frames=expect_frames,
        expect_geometry=expect_geometry, offset=offset)
    return digest.hexdigest(), count, geometry


def streamed_digest(paths, *, expect_frames, expect_geometry):
    """The pixel stream a correct reel must decode to.

    One running digest over the inputs decoded in order, which is the same
    quantity the reel's own decode produces. Hashing the inputs' hex digests
    together would be a different value entirely and could never match, so the
    comparison has to be built this way to mean anything.
    """
    digest = hashlib.sha256()
    for path in paths:
        decode_into(path, digest, expect_frames=expect_frames, expect_geometry=expect_geometry)
    return digest.hexdigest()


def consistent_geometry(entries):
    """Stream copy cannot join inputs that disagree, so refuse rather than fix."""
    first = entries[0]['geometry']
    for entry in entries[1:]:
        if entry['geometry'] != first:
            raise Refused('inputs disagree on codec or geometry: '
                +entries[0]['case']+' vs '+entry['case'])
    if any(value is None for value in first.values()):
        raise Refused('input geometry is incompletely reported')
    return first


def concat_command(listing, output):
    return ['ffmpeg', '-v', 'error', '-nostdin', '-n', '-f', 'concat', '-safe', '0',
        '-i', str(listing), '-c', 'copy', '-fflags', '+genpts', str(output)]


def assemble(entries, out, condition, *, runner=subprocess.run):
    """Join one condition's six previews by stream copy, then prove the pixels."""
    if [entry['case'] for entry in entries] != [scene+'-'+condition for scene in SCENE_ORDER]:
        raise Refused('scene order differs for '+condition)
    geometry = consistent_geometry(entries)
    inputs = []
    for entry in entries:
        digest, _count, _geometry = decoded_digest(entry['path'],
            expect_frames=FRAMES_PER_SCENE, expect_geometry=geometry)
        if digest != entry['decoded_pixel_sha256']:
            raise Refused('decoded pixels differ from the case report: '+entry['case'])
        inputs.append(digest)
    listing = out/(condition+'-inputs.txt')
    listing.write_text(''.join("file '"+str(entry['path'].resolve())+"'\n" for entry in entries))
    reel = out/(condition+'-reel.mp4')
    result = runner(concat_command(listing, reel), capture_output=True, text=True)
    if result.returncode != 0 or not reel.exists():
        raise Refused('stream copy failed for '+condition+': '+(result.stderr or '')[:400])
    # Producing the file proves nothing, so decode the inputs again as one
    # stream and require the reel to decode to exactly that.
    expected = streamed_digest([entry['path'] for entry in entries],
        expect_frames=FRAMES_PER_SCENE, expect_geometry=geometry)
    actual, frames, reel_geometry = decoded_digest(reel,
        expect_frames=FRAMES_PER_SCENE*len(SCENE_ORDER), expect_geometry=geometry)
    if actual != expected:
        raise Refused('reel pixels differ from the concatenated inputs: '+condition)
    return dict(condition=condition, path=str(reel), frames=frames, geometry=reel_geometry,
        file_sha256=sha256(reel), decoded_pixel_sha256=actual,
        expected_pixel_sha256=expected, pixels_match_inputs=True,
        inputs=[dict(case=entry['case'], path=str(entry['path']),
            file_sha256=entry['file_sha256'],
            decoded_pixel_sha256=entry['decoded_pixel_sha256']) for entry in entries],
        listing=str(listing))


def run(args):
    out = Path(args.out)
    out.mkdir(parents=True)
    completed, frozen, rechecked, rechecked_reels = {}, {}, False, []
    try:
        bound = bind_trial(args.trial, args.policy)
        entries = {}
        for condition in CONDITIONS:
            entries[condition] = [preview_entry(scene+'-'+condition,
                bound['cases'][scene+'-'+condition], bound['review'], bound['outputs'])
                for scene in SCENE_ORDER]
        # F4: every video is frozen BEFORE the first decode, alongside the JSON
        # closure. Rehashing only reports let a preview change after its reel
        # was built while the run still reported complete on a stale hash.
        frozen = dict(bound['bound'])
        for condition in CONDITIONS:
            for entry in entries[condition]:
                frozen[str(entry['path'])] = entry['file_sha256']
                frozen[str(entry['source'])] = entry['source_file_sha256']
        # This probe's own producers are part of what produced the reel, so
        # they are frozen and rechecked like any other input.
        for name in PRODUCERS:
            frozen[str(ROOT/name)] = sha256(ROOT/name)
        freeze_path = out/'inputs-frozen.json'
        freeze_path.write_text(json.dumps(dict(trial=str(args.trial),
            policy=args.policy, frozen=frozen), sort_keys=True, indent=1)+'\n')
        # The freeze itself must not move during assembly either.
        freeze_digest = sha256(freeze_path)
        for condition in CONDITIONS:
            completed[condition] = assemble(entries[condition], out, condition)
        recheck = {name: sha256(Path(name)) for name in frozen}
        changed = sorted(name for name in frozen if recheck[name] != frozen[name])
        if changed:
            raise Refused('bound inputs changed during assembly: '+repr(changed[:4]))
        if sha256(freeze_path) != freeze_digest:
            raise Refused('the input freeze changed during assembly')
        # Every completed reel is rehashed AFTER both finish: the clean reel's
        # assembly-time hash predates grain assembly entirely, so a clean reel
        # altered while grain was building would be published at a stale value.
        outputs = {}
        for condition, reel in sorted(completed.items()):
            final = sha256(Path(reel['path']))
            if final != reel['file_sha256']:
                raise Refused('completed '+condition+' reel changed after assembly')
            outputs[reel['path']] = final
            rechecked_reels.append(condition)
        # Set only once every reel has actually been rehashed. Setting it
        # before the loop reported the checks as done when the first one failed.
        rechecked = len(rechecked_reels) == len(completed)
    except Exception as error:
        # R4: ANY failure, not only a Refused one. A clean reel vanishing
        # during grain assembly raises FileNotFoundError, and letting that
        # escape leaves a real grain reel on disk with no accounting at all,
        # which is worse than a refusal because nothing records what exists.
        # The exception type is reported so an unexpected one is visible as
        # unexpected rather than presented as a policy refusal.
        (out/'report.json').write_text(json.dumps(dict(
            schema='fable_paired_mean_reels_v1',
            status='refused' if isinstance(error, Refused) else 'failed',
            reason=str(error), error_type=type(error).__name__,
            expected_failure=isinstance(error, Refused),
            policy=args.policy, trial=str(args.trial),
            reels_assembled=sorted(completed), reels_expected=list(CONDITIONS),
            complete_pair=False,
            completed_reels={name: dict(path=reel['path'], frames=reel['frames'],
                assembly_time_sha256=reel['file_sha256'],
                decoded_pixel_sha256=reel['decoded_pixel_sha256'])
                for name, reel in sorted(completed.items())},
            frozen_inputs=frozen, artifact_quality_claimed=False,
            completed_reel_hashes_rechecked=rechecked,
            reels_rehashed=sorted(rechecked_reels),
            completed_reel_hashes_now={name: sha256(Path(reel['path']))
                for name, reel in sorted(completed.items()) if Path(reel['path']).exists()}),
            sort_keys=True, indent=1)+'\n')
        print(('refused: ' if isinstance(error, Refused) else 'failed: ')+str(error))
        if completed:
            print('preserved partial reels:', ', '.join(sorted(completed)))
        return 1
    summary = dict(schema='fable_paired_mean_reels_v1', status='complete',
        trial=str(args.trial), policy=args.policy, scene_order=list(SCENE_ORDER),
        frames_per_scene=FRAMES_PER_SCENE, output_fps=str(FPS),
        frozen_inputs=frozen, recheck=recheck, output_bindings=outputs,
        input_freeze_sha256=freeze_digest, completed_reel_hashes_rechecked=rechecked,
        reels_rehashed=sorted(rechecked_reels),
        producers={name: frozen[str(ROOT/name)] for name in PRODUCERS},
        reels=completed, reels_assembled=sorted(completed), complete_pair=True,
        parent_status=bound['parent']['status'],
        source_membership_status=bound['membership']['status'],
        current_only='previews are joined to the exact case folder, that case\'s own '
            'comparison RGB8 export and the policy verified output bindings; no other trial, '
            'policy or case is read, referenced or compared',
        artifact_quality_claimed=False,
        limitations=['A reel presents previews root already rendered; it is not evidence of '
            'quality and asserts nothing about artifacts.',
            'Pixel equality is with the inputs, which makes the join lossless, not the render '
            'correct.',
            'The source membership freeze is a SOURCE freeze; completion of both native '
            'policies comes from the trial parent report, not from that marker.'])
    (out/'report.json').write_text(json.dumps(summary, sort_keys=True, indent=1)+'\n')
    for condition, reel in sorted(completed.items()):
        print(condition, 'reel', reel['frames'], 'frames', reel['file_sha256'][:8])
    print('complete; quality is not claimed')
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trial', required=True)
    parser.add_argument('--policy', required=True, choices=POLICIES)
    parser.add_argument('--out', required=True)
    return run(parser.parse_args())


if __name__ == '__main__':
    raise SystemExit(main())
