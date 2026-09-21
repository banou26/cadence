"""Source-only membership archives and an exact saved-mask native callback.

All-case acceptance/calibration authentication, global ordering, resource limits
and producer freezes belong to the outer runner. This module never chooses a
threshold, and the membership phase never invokes a target renderer.
"""
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from cadence.contextual_composite import ContextualCompositeResult
from cadence.fable_grain_calibration import Document, summarize_group
from cadence.fable_grain_overlay import overlay_frame
from cadence.inverse_drawing import CompositeObservation
from probes.audit_occupancy_graph import array_sha
from probes.audit_v15_scenes import geometry, inside
from probes.paired_mean_decisions import freeze_decisions
from probes.paired_mean_membership import PairedMeanMembership
from probes.regression_profile_stage import read, sha
from probes.run_bucket_regression import verify_files
from probes.run_null_component_regression import merge_bindings
from probes.run_regression import atomic_json


PROTOCOL = 'probes/paired_mean_trial_stage_protocol.md'
NEW_PRODUCERS = {'probes/paired_mean_trial_stage.py', 'eval/test_paired_mean_trial_stage.py', PROTOCOL}
FIELDS = {'admitted', 'v3_eligible', 'v3_unknown', 'v26_known', 'query_bits', 'held_bits',
    'query_exterior', 'held_exterior', 'query_censored', 'held_censored', 'group_index', 'reason'}


def query_inputs(case):
    """Expose only supplied background and binary visibility, never truth RGB."""
    front = np.asarray(case.truth._occluder[1])
    if front.shape != tuple(case.screen_shape) or not np.all((front == 0) | (front == 1)):
        raise ValueError('supplied binary foreground visibility required')
    background_at = case.truth.background_at
    return SimpleNamespace(visibility=front == 0, background=lambda index: background_at(index/60))


def decision_receipt(prepared, population, validation, threshold, output, bindings):
    """Exhaust one authenticated score stream, retaining every group and reason."""
    validation = Path(validation).resolve()
    if bindings.get(str(validation)) != sha(validation):
        raise ValueError('bound complete calibration score file required')
    document = Document(validation, collect=('key', 'status'))
    decisions, detail = freeze_decisions(population,
        (summarize_group(row) for row in document.scores()), threshold=threshold,
        clean_confirmed=prepared.clean_confirmed)
    key = prepared.fit['scene_id']+'-'+prepared.fit['condition']
    if document.collected != dict(key=key, status='complete') or population['key'] != key:
        raise ValueError('complete matching source score identity required')
    verify_files({str(validation): bindings[str(validation)]})
    report = dict(status='complete_fixed_source_decisions', key=key,
        validation=dict(path=str(validation), sha256=bindings[str(validation)]),
        decisions={str(index): [list(row) for row in sorted(keys)] for index, keys in decisions.items()},
        detail=detail, native_target_access=False)
    output = Path(output).resolve()
    atomic_json(output, report, exclusive=True)
    return decisions, dict(path=str(output), sha256=sha(output), report=report)


def collect_membership(prepared, means, provider, *, population, v26_reference,
                       bindings, decisions, decision_item, output):
    """Save every field of all121 joins after the outer all12 source freeze."""
    output = Path(output).resolve()
    if output.exists():
        raise ValueError('fresh per-policy membership directory required')
    decision_path = Path(decision_item['path']).resolve()
    verify_files({str(decision_path): decision_item['sha256']})
    expected_decisions = {str(i): [list(row) for row in sorted(keys)] for i, keys in decisions.items()}
    if (read(decision_path) != decision_item['report']
            or decision_item['report']['decisions'] != expected_decisions):
        raise ValueError('disk-bound complete source decisions required')
    join = PairedMeanMembership(prepared, means, v3_population=population,
        v26_reference=v26_reference, bindings=bindings, admitted=decisions,
        binary_visibility_confirmed=True)
    output.mkdir(parents=True)
    rows, files, previous, original = [], {}, None, None
    for index in range(121):
        sid, _art, position = geometry(index, prepared.matrices, prepared.identities)
        if sid != previous:
            original = prepared.source.source_observation(sid)
            if type(original) is not CompositeObservation:
                original = CompositeObservation(**vars(original))
            previous = sid
        value = join.join_frame(index, original, provider.background(index), position,
            unoccluded=provider.visibility)
        array_path = output/f'{index:05d}.npz'
        detail_path = output/f'{index:05d}.json'
        np.savez_compressed(array_path, **value.arrays)
        detail = value.report
        detail['archive'] = dict(path=array_path.name, sha256=sha(array_path))
        atomic_json(detail_path, detail, exclusive=True)
        files = merge_bindings(files, {str(array_path): sha(array_path), str(detail_path): sha(detail_path)})
        rows.append(dict(output_index=index, path=detail_path.name, sha256=sha(detail_path),
            selected_occurrences=detail['selected_occurrences']))
    complete = join.finish()
    bound = merge_bindings(complete['input_bindings'],
        {str(decision_path): decision_item['sha256']})
    verify_files(bound)
    verify_files(files)
    report = dict(status='complete_paired_mean_membership_archive', key=join.key,
        decisions=decision_item, membership=complete, frames=rows,
        input_bindings=bound, output_bindings=files, native_target_access=False)
    path = output/'report.json'
    atomic_json(path, report, exclusive=True)
    return dict(path=str(path), sha256=sha(path), report=report)


class SavedMembershipCandidate:
    """Copy only overlay payload pixels after joining the exact frozen context.

    The referee independently checks the paired estimator, complete selected
    mask and all protected RGB. This callback adds the missing binding to the
    earlier source-only pixel-membership archive; no errors or oracle inputs.
    """

    def __init__(self, means, decisions, item, *, bindings):
        self.path = Path(item['path']).resolve()
        verify_files({str(self.path): item['sha256']})
        self.report = read(self.path)
        if (self.report != item['report'] or bindings.get(str(self.path)) != item['sha256']
                or self.report['status'] != 'complete_paired_mean_membership_archive'
                or [row['output_index'] for row in self.report['frames']] != list(range(121))
                or self.report['native_target_access'] is not False):
            raise ValueError('complete outer-bound source membership required')
        self.bindings = merge_bindings(self.report['input_bindings'], self.report['output_bindings'],
            {str(self.path): item['sha256']})
        if any(bindings.get(name) != digest for name, digest in self.bindings.items()):
            raise ValueError('outer native freeze omitted source membership closure')
        verify_files(self.bindings)
        expected = {str(i): [list(row) for row in sorted(keys)] for i, keys in decisions.items()}
        decision = self.report['decisions']
        if (self.bindings.get(str(Path(decision['path']).resolve())) != decision['sha256']
                or sha(decision['path']) != decision['sha256']
                or read(decision['path']) != decision['report']
                or decision['report']['decisions'] != expected):
            raise ValueError('native decisions differ from source-frozen decisions')
        self.means = dict(means)
        self.decisions = {i: frozenset(keys) for i, keys in decisions.items()}
        self.index, self.failed, self.finished = 0, False, False

    def __call__(self, packet):
        if self.failed or self.finished:
            raise ValueError('failed or finished candidate cannot continue')
        try:
            result = self._frame(packet)
        except BaseException:
            self.failed = True
            raise
        self.index += 1
        return result

    def _frame(self, packet):
        view = packet.accepted
        index = view.output_index
        if type(index) is not int or index != self.index or index >= 121:
            raise ValueError('candidate requires all121 native frames exactly once in order')
        row = self.report['frames'][index]
        path = inside(row['path'], self.path.parent)
        if (row['path'] != f'{index:05d}.json'
                or self.bindings.get(str(path)) != row['sha256']):
            raise ValueError('exact ordered detail path and hash must be in outer membership freeze')
        verify_files({str(path): row['sha256']})
        detail = read(path)
        if (detail['output_index'] != index or detail['source_id'] != view.source_id
                or detail['drawing_id'] != view.drawing_id
                or detail['source_fingerprint'] != packet.source_fingerprint
                or detail['query'] != view.position.tolist()
                or detail['held'] != packet.source.local_to_screen[:2, 2].tolist()
                or detail['query_background_sha256'] != array_sha(view.background)
                or detail['held_background_sha256'] != array_sha(packet.source.background)
                or detail['query_visibility_sha256'] != array_sha(view.unoccluded)
                or detail['held_visibility_sha256'] != array_sha(packet.source.unoccluded)
                or detail['arrays']['v26_known'] != array_sha(view.supported)
                or set(detail['arrays']) != FIELDS):
            raise ValueError('native source/art/pose/background/visibility/support membership differs')
        target = inside(detail['archive']['path'], path.parent)
        if self.bindings.get(str(target)) != detail['archive']['sha256']:
            raise ValueError('source membership array container absent from outer freeze')
        verify_files({str(target): detail['archive']['sha256']})
        with np.load(target, allow_pickle=False) as archive:
            if len(archive.files) != len(FIELDS) or set(archive.files) != FIELDS:
                raise ValueError('exact unique full membership field schema required')
            admitted = archive['admitted']
        if (admitted.dtype != bool or admitted.shape != view.supported.shape
                or array_sha(admitted) != detail['arrays']['admitted']
                or int(admitted.sum()) != detail['selected_occurrences']
                or detail['selected_occurrences'] != row['selected_occurrences']):
            raise ValueError('exact saved per-pixel admitted mask required')
        verify_files({str(target): detail['archive']['sha256'], str(path): row['sha256']})
        if not self.decisions[index]:
            if admitted.any():
                raise ValueError('empty source decision cannot admit pixels')
            return ContextualCompositeResult(view.image.copy(), view.supported.copy(), admitted, {})
        result = overlay_frame(self.means[view.drawing_id], packet.source,
            view.background, view.position, unoccluded=view.unoccluded,
            supported=view.supported, admitted=self.decisions[index])
        if (set(result.keys) != {'query_bits', 'held_bits', 'query_exterior', 'held_exterior'}
                or not np.array_equal(result.filled, admitted)
                or any(array_sha(value) != detail['arrays'][name] for name, value in result.keys.items())):
            raise ValueError('native paired-mean context or exact admitted membership differs')
        image = view.image.copy()
        image[result.filled] = result.image[result.filled]
        return ContextualCompositeResult(image, result.support, result.filled, {})

    def finish(self):
        if self.failed or self.finished or self.index != 121:
            raise ValueError('complete successful all121 candidate stream required')
        verify_files(self.bindings)
        self.finished = True
        return dict(frames=121, saved_source_membership_matched=True,
            membership_report_sha256=self.bindings[str(self.path)])
