"""Exact source-context membership join from fixed V3 populations to V26 masks.

One case, one frame at a time. No query image, error array, threshold, score,
native renderer or all-case loader belongs to this module.
"""
from collections import Counter
from dataclasses import dataclass, replace
import hashlib
import json
from pathlib import Path
from types import MappingProxyType

import numpy as np

from cadence.contextual_composite import observation_fingerprint
from cadence.inverse_drawing import CompositeObservation, _readonly
from cadence.observed_context_means import _extent, _position, _translation
from probes.accepted_context_stream import PreparedAcceptedContext, _plain
from probes.audit_occupancy_graph import array_sha
from probes.audit_v15_scenes import geometry, inside
from probes.context_mean_contrast import mean_contrast_stencil
from probes.moving_context_validation import POLICY as V3_POLICY
from probes.paired_mean_audit import MEAN_ARRAYS, freeze_contract
from probes.regression_profile_stage import read, sha
from probes.run_bucket_regression import verify_files
from probes.run_null_component_regression import merge_bindings


PROTOCOL = 'probes/paired_mean_membership_protocol.md'
NEW_PRODUCERS = {'probes/paired_mean_membership.py', 'eval/test_paired_mean_membership.py', PROTOCOL}
COUNTS = ('unknown', 'eligible', 'occluded_unknown', 'query_missing_context',
    'held_missing_context', 'query_censored', 'held_censored')
REASONS = dict(admitted=0, clean_disabled=1, original_disabled=2, accepted_known=3,
    occluded=4, query_missing=5, held_missing=6, query_censored=7,
    held_censored=8, not_admitted=9)
MAX_WORKING_BYTES = 8 << 30


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _json(value):
    return json.dumps(_plain(value), sort_keys=True, separators=(',', ':'), allow_nan=False)


def _digest(value):
    return hashlib.sha256(_json(value).encode('ascii')).hexdigest()


def _hash(value):
    return isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def _stencil_hash(value):
    if value.size:
        return array_sha(value)
    return hashlib.sha256(value.dtype.str.encode()+str(value.shape).encode()).hexdigest()


def _counts(value):
    return (set(value) == set(COUNTS)
        and all(type(v) is int and v >= 0 for v in value.values()))


def _bound_record(item, bindings):
    path, report = item
    path = Path(path).resolve()
    _require(bindings.get(str(path)) == sha(path) and read(path) == _plain(report),
        'pinned caller-bound report bytes differ')
    return path, json.loads(_json(report))


def _known(supported, position, visible, outside):
    result = np.full(visible.shape, outside, bool)
    pair = _extent(position, supported.shape, visible.shape)
    if pair is not None:
        result[pair[1]] = supported[pair[0]]
    result |= ~visible
    return result


def _canvas(position, shape, screen):
    result = np.zeros(screen, bool)
    pair = _extent(position, shape, screen)
    if pair is not None:
        result[pair[1]] = True
    return result


def _key(row):
    return int(row[0]), int(row[1]), bool(row[2]), bool(row[3])


@dataclass(frozen=True, slots=True)
class MembershipFrame:
    output_index: int
    arrays: object
    _report_json: str

    @property
    def report(self):
        return json.loads(self._report_json)


class PairedMeanMembership:
    """Stateful all121 membership verifier; exhaust and finish before publication.

    Caller bindings must come from the independently authenticated V3/V26 graph.
    Mean tables must already have complete source-only collection approval.
    Their own-source rows are additionally checked against all49 supplied held
    originals during this stream. The helper never calls a source/query factory.
    """

    def __init__(self, prepared, means, *, v3_population, v26_reference, bindings,
                 admitted, binary_visibility_confirmed, maximum_working_bytes=MAX_WORKING_BYTES):
        _require(isinstance(prepared, PreparedAcceptedContext)
            and binary_visibility_confirmed is True
            and type(maximum_working_bytes) is int and maximum_working_bytes > 0,
            'prepared sources, explicit binary visibility and positive resource limit required')
        verify_files(prepared.input_bindings)
        self._clean = prepared.clean_confirmed
        self._fit = json.loads(_json(prepared.fit))
        self.key = self._fit['scene_id']+'-'+self._fit['condition']
        _require(prepared.clean_confirmed is (self._fit['condition'] == 'clean')
            and len(prepared.identities) == 49 and set(prepared.identities) == {'a', 'b'}
            and set(self._fit['source_hashes']) == {str(i) for i in range(49)}
            and tuple(prepared.source.source_ids) == tuple(range(49)),
            'complete fixed49 source and clean contract required')
        self._screen = tuple(prepared.source.screen_shape)
        self._local = tuple(prepared.source.local_shape)
        self._matrices = _readonly(prepared.matrices)
        _require(self._matrices.shape == (49, 3, 3), 'complete source matrix roster required')
        self._translations = _readonly(np.stack([_translation(m) for m in self._matrices]))
        self._identities = tuple(prepared.identities)
        tables, self._admitted, table_hashes = freeze_contract(prepared, means, admitted)
        all_bindings = dict(bindings)
        self._v3_path, self._v3 = _bound_record(v3_population, all_bindings)
        self._v26_path, self._v26 = _bound_record(v26_reference, all_bindings)
        source_bytes = sum(getattr(table, name).nbytes for table in tables.values() for name in MEAN_ARRAYS)
        group_count = len(self._v3.get('groups', []))
        _require(group_count <= np.iinfo(np.int32).max, 'group IDs exceed int32 representation')
        self.resource_estimate = (3*source_bytes + 512*int(np.prod(self._screen))
            + 4096*group_count + 8*(len(_json(self._v3))+len(_json(self._v26))))
        _require(self.resource_estimate <= maximum_working_bytes,
            'source snapshots and one-frame membership work exceed declared resource limit')
        self._tables = {art: replace(table) for art, table in tables.items()}
        self._table_hashes = table_hashes
        self._canonical = {}
        for art in ('a', 'b'):
            value = prepared.drawings['current'][art]['supported']
            _require(value.dtype == bool and value.shape == self._local,
                'unchanged canonical support of the local shape required')
            self._canonical[art] = _readonly(value)
        self._bindings = merge_bindings(dict(prepared.input_bindings),
            {str(self._v3_path): all_bindings[str(self._v3_path)],
             str(self._v26_path): all_bindings[str(self._v26_path)]})
        self._validate_metadata(all_bindings)
        verify_files(self._bindings)
        self._next, self._failed, self._finished = 0, False, False
        self._source_ids, self._totals, self._selected = set(), Counter(), Counter()
        self._frame_receipts = []

    def _validate_metadata(self, bindings):
        pop, native, spec = self._v3, self._v26, self._v3['spec']
        _require(pop['status'] == 'all_patterns_and_anchor_geometry_frozen'
            and pop['key'] == spec['key'] == self.key and pop['policy'] == V3_POLICY
            and pop['source_hashes'] == spec['source_hashes'] == self._fit['source_hashes']
            and pop['source_roster'] == list(self._identities)
            and spec['outside_known'] == self._fit['outside_known']
            and spec['fixture_kwargs'] == self._fit['fixture_kwargs']
            and spec['condition'] == self._fit['condition']
            and pop['source_patterns_select_on_null_residual_values'] is False,
            'V3 full source/art/exterior contract differs')
        _require(native['status'] == 'complete'
            and native['scene_id']+'-'+native['condition'] == self.key
            and native['fixture_kwargs'] == self._fit['fixture_kwargs']
            and native['source_hashes'] == self._fit['source_hashes']
            and native['clock'] == dict(source_fps=24, source_frames=49, output_fps=60, output_frames=121),
            'complete caller-authenticated V26 source/support metadata required')
        _require([r['output_index'] for r in pop['frames']] == list(range(121))
            and [r['output_index'] for r in native['frames']] == list(range(121))
            and all(type(r['output_index']) is int for r in (*pop['frames'], *native['frames']))
            and all(len(spec[name]) == 121 and all(_hash(v) for v in spec[name]) for name in
                ('expected_canonical_support_hashes', 'expected_accepted_support_hashes')),
            'complete ordered all121 frame/support registries required')
        geometry_item = pop['geometry']
        path = inside(geometry_item['path'], self._v3_path.parent)
        _require(bindings.get(str(path)) == geometry_item['sha256'], 'bound V3 source geometry required')
        self._bindings = merge_bindings(self._bindings, {str(path): geometry_item['sha256']})
        verify_files({str(path): geometry_item['sha256']})
        with np.load(path, allow_pickle=False) as archive:
            translations, identities = archive['translations'], archive['drawing_ids']
        _require(translations.dtype == np.int64 and translations.shape == (49, 2)
            and translations.tobytes() == self._translations.tobytes()
            and identities.shape == (49,) and identities.dtype.kind == 'U'
            and identities.tolist() == list(self._identities), 'all49 V3 source geometry/art differs')
        self._groups = [[] for _ in range(121)]
        last = None
        for number, group in enumerate(pop['groups']):
            index, sid = group['output_index'], group['source_id']
            _require(type(index) is int and 0 <= index < 121 and type(sid) is int,
                'bounded original group output/source IDs required')
            expected_sid, art, position = geometry(index, self._matrices, self._identities)
            bits, exterior = group['bits'], group['exterior']
            allowed = sum(1 << value for value in self._tables[art].source_ids)
            _require(sid == expected_sid and group['drawing_id'] == art
                and group['query'] == position.tolist() and group['held'] == self._translations[sid].tolist()
                and all(type(v) is int for v in (*group['query'], *group['held']))
                and len(bits) == len(exterior) == 2
                and all(type(v) is int and v >= 0 and not v & ~allowed for v in bits)
                and all(type(v) is bool for v in exterior)
                and all((bit == 0 if ext else bit != 0) for bit, ext in zip(bits, exterior, strict=True))
                and (not any(exterior) or self._tables[art].outside_known)
                and type(group['occurrences']) is int and group['occurrences'] > 0,
                'V3 group identity/geometry/source-bit/exterior/mass differs')
            key = (bits[0], bits[1], exterior[0], exterior[1])
            order = (index, *key)
            _require(last is None or last < order, 'V3 group order must be complete, unique and canonical')
            last = order
            self._groups[index].append((number, key, group))
        totals = Counter()
        self._mask_paths = []
        for index, (frame, row) in enumerate(zip(pop['frames'], native['frames'], strict=True)):
            sid, art, position = geometry(index, self._matrices, self._identities)
            _require(_counts(frame['counts'])
                and all(_hash(frame[name]) for name in ('support_sha256', 'query_bits_sha256', 'held_bits_sha256'))
                and frame['support_sha256'] == spec['expected_canonical_support_hashes'][index]
                and sum(g['occurrences'] for _, _, g in self._groups[index]) == frame['counts']['eligible']
                and type(row['source_id']) is int and row['source_id'] == sid and row['drawing_id'] == art
                and row['query_translation'] == position.tolist()
                and all(type(v) is int for v in row['query_translation'])
                and row['coincident_original'] is (index % 5 == 0)
                and _hash(row['support_sha256']) and _hash(row['accepted_support_sha256']),
                'V3/V26 ordered frame identity or complete group mass differs')
            if not self._clean:
                _require(row['accepted_support_sha256'] == spec['expected_accepted_support_hashes'][index]
                    == frame['support_sha256'], 'V3 grain accepted support differs from V26 incoming V25')
                if index % 5:
                    _require(row['support_sha256'] == frame['support_sha256'],
                        'V26 intermediate grain support must equal V3 accepted support')
            _require(self._admitted[index] <= {key for _, key, _ in self._groups[index]},
                'admitted keys absent from this exact frame population')
            item = row['error_map']
            path = inside(item['path'], self._v26_path.parent)
            _require(item['path'] == f'maps/{index:05d}.npz'
                and bindings.get(str(path)) == item['sha256'], 'all121 bound V26 known-mask containers required')
            self._bindings = merge_bindings(self._bindings, {str(path): item['sha256']})
            self._mask_paths.append(path)
            totals.update(frame['counts'])
        _require(_counts(pop['totals']) and dict(totals) == pop['totals'], 'V3 complete frame totals differ')

    def _original(self, original, sid, art):
        _require(type(original) is CompositeObservation and original.source_id == sid
            and original.drawing_id == art and original.time == sid/24
            and observation_fingerprint(original) == self._fit['source_hashes'][str(sid)]
            and np.array_equal(_translation(original.local_to_screen), self._translations[sid])
            and not original.known_opaque.any() and not original.known_transparent.any(),
            'complete held original fingerprint/art/clock/geometry differs')
        table = self._tables[art]
        number = table.source_ids.index(sid)
        visible = np.zeros(self._local, bool)
        pair = _extent(self._translations[sid], self._local, self._screen)
        if pair is not None:
            local, screen = pair
            visible[local] = original.unoccluded[screen]
            selected = original.unoccluded[screen]
            for name in ('image', 'background'):
                _require(getattr(table, name)[number][local][selected].tobytes()
                    == getattr(original, name)[screen][selected].tobytes(),
                    'held original pixel row differs from authenticated source table')
        _require(np.array_equal(table.visible[number], visible), 'held original source visibility differs')
        self._source_ids.add(sid)

    def join_frame(self, output_index, original, background, position, *, unoccluded):
        """Verify one source-only context and return immutable membership evidence."""
        _require(not self._failed and not self._finished, 'failed or completed join cannot continue')
        try:
            result = self._join_frame(output_index, original, background, position, unoccluded)
        except BaseException:
            self._failed = True
            raise
        self._next += 1
        return result

    def _join_frame(self, index, original, background, position, visible):
        _require(type(index) is int and index == self._next and index < 121,
            'join requires every output frame exactly once in order')
        sid, art, expected_position = geometry(index, self._matrices, self._identities)
        position = _position(position)
        _require(np.array_equal(position, expected_position), 'supplied query geometry differs from fixed source clock')
        _require(type(original) is CompositeObservation
            and isinstance(background, np.ndarray) and background.dtype == np.float32
            and background.shape == (*self._screen, 3)
            and isinstance(visible, np.ndarray) and visible.dtype == bool and visible.shape == self._screen,
            'typed original, native float32 background and boolean query visibility required')
        original = replace(original)
        background, visible = _readonly(background), _readonly(visible)
        self._original(original, sid, art)
        table = self._tables[art]
        query = table.query(background, position, unoccluded=visible)
        held = table.query(original.background, self._translations[sid], unoccluded=original.unoccluded)
        own_visible = original.unoccluded & _canvas(self._translations[sid], self._local, self._screen)
        _require(not np.any(own_visible & ((held.source_bits & (np.uint64(1) << np.uint64(sid))) == 0)),
            'visible held canvas lacks its own source membership, including censored/supported pixels')
        expected = self._v3['frames'][index]
        _require(array_sha(query.source_bits) == expected['query_bits_sha256']
            and array_sha(held.source_bits) == expected['held_bits_sha256'],
            'full-screen V3 query/held context-bit correspondence differs')
        qknown = _known(self._canonical[art], position, visible, table.outside_known)
        hknown = _known(self._canonical[art], self._translations[sid], original.unoccluded, table.outside_known)
        unknown = ~(qknown & hknown)
        _require(array_sha(~unknown) == expected['support_sha256'], 'full V3 canonical-only support differs')
        eligible = unknown & visible & query.available & held.available
        counts = dict(unknown=int(unknown.sum()), eligible=int(eligible.sum()),
            occluded_unknown=int((unknown & ~visible).sum()),
            query_missing_context=int((unknown & visible & ~query.exterior & (query.source_bits == 0)).sum()),
            held_missing_context=int((unknown & visible & ~held.exterior & (held.source_bits == 0)).sum()),
            query_censored=int((unknown & visible & ~query.exterior & query.censored).sum()),
            held_censored=int((unknown & visible & ~held.exterior & held.censored).sum()))
        _require(counts == expected['counts'], 'complete V3 unknown/eligible/unavailable counts differ')
        key_pixels = np.column_stack((query.source_bits[eligible], held.source_bits[eligible],
            query.exterior[eligible], held.exterior[eligible])).astype(np.uint64)
        key_pixels[key_pixels[:, 2] != 0, 0] = 0
        key_pixels[key_pixels[:, 3] != 0, 1] = 0
        unique, inverse, masses = np.unique(key_pixels, axis=0, return_inverse=True, return_counts=True)
        wanted = self._groups[index]
        _require([_key(row) for row in unique] == [key for _, key, _ in wanted]
            and masses.tolist() == [group['occurrences'] for _, _, group in wanted],
            'complete per-frame V3 source-context groups or occurrence masses differ')
        path = self._mask_paths[index]
        verify_files({str(path): self._bindings[str(path)]})
        with np.load(path, allow_pickle=False) as archive:
            _require(set(archive.files) == {'known', 'error'}, 'known-mask container schema differs')
            known = archive['known']
        _require(known.dtype == bool and known.shape == self._screen
            and array_sha(known) == self._v26['frames'][index]['support_sha256'],
            'actual V26 known-only mask differs from bound support hash')
        verify_files({str(path): self._bindings[str(path)]})
        anchor, clean = index % 5 == 0, self._clean
        _require(not np.any(~unknown & ~known), 'V26 must retain all canonical-only supported pixels')
        _require(not anchor or known.all(), 'every actual V26 original anchor must be fully observed')
        if not clean and not anchor:
            _require(np.array_equal(known, ~unknown), 'grain intermediate membership changed from accepted V3')
        group_index = np.full(self._screen, -1, np.int32)
        selected = np.zeros(self._screen, bool)
        if wanted:
            numbers = np.array([number for number, _, _ in wanted], np.int32)
            group_index[eligible] = numbers[inverse]
            admitted = np.array([key in self._admitted[index] for _, key, _ in wanted], bool)
            selected[eligible] = admitted[inverse]
        selected &= ~known
        if clean or anchor:
            _require(not selected.any(), 'clean and original frames must not add membership')
        reasons = np.full(self._screen, REASONS['not_admitted'], np.uint8)
        if clean or anchor:
            reasons[:] = REASONS['clean_disabled' if clean else 'original_disabled']
        else:
            remaining = np.ones(self._screen, bool)
            for name, mask in (('accepted_known', known), ('occluded', ~visible),
                    ('query_missing', ~query.exterior & (query.source_bits == 0)),
                    ('held_missing', ~held.exterior & (held.source_bits == 0)),
                    ('query_censored', query.censored), ('held_censored', held.censored)):
                chosen = remaining & mask
                reasons[chosen] = REASONS[name]
                remaining &= ~chosen
            reasons[selected] = REASONS['admitted']
        unknown_masses = np.bincount(inverse[~known[eligible]], minlength=len(wanted))
        selected_masses = np.bincount(inverse[selected[eligible]], minlength=len(wanted))
        group_reports = []
        for offset, (number, key, group) in enumerate(wanted):
            ids = [np.array([s for s in range(49) if key[side] & (1 << s)], np.int64) for side in (0, 1)]
            stencil = mean_contrast_stencil(self._translations, position, self._translations[sid], *ids)
            group_reports.append(dict(group_index=number, key=list(key), v3_occurrences=group['occurrences'],
                v26_unknown_occurrences=int(unknown_masses[offset]), admitted=key in self._admitted[index],
                selected_occurrences=int(selected_masses[offset]),
                paired_stencil_hashes={name: _stencil_hash(getattr(stencil, name))
                    for name in ('source_ids', 'offsets', 'weights')}))
        arrays = dict(admitted=selected, v3_eligible=eligible, v3_unknown=unknown, v26_known=known,
            query_bits=query.source_bits, held_bits=held.source_bits, query_exterior=query.exterior,
            held_exterior=held.exterior, query_censored=query.censored, held_censored=held.censored,
            group_index=group_index, reason=reasons)
        arrays = MappingProxyType({name: _readonly(value) for name, value in arrays.items()})
        report = dict(output_index=index, source_id=sid, drawing_id=art, query=position.tolist(),
            held=self._translations[sid].tolist(), source_fingerprint=self._fit['source_hashes'][str(sid)],
            clean_disabled=clean, coincident_original=anchor, v3_counts=counts,
            query_background_sha256=array_sha(background), held_background_sha256=array_sha(original.background),
            query_visibility_sha256=array_sha(visible), held_visibility_sha256=array_sha(original.unoccluded),
            arrays={name: array_sha(value) for name, value in arrays.items()}, groups=group_reports,
            selected_occurrences=int(selected.sum()),
            reason_counts={name: int((reasons == value).sum()) for name, value in REASONS.items()})
        self._totals.update(counts)
        self._selected['original' if anchor else 'intermediate'] += int(selected.sum())
        self._frame_receipts.append(dict(output_index=index, report_sha256=_digest(report),
            selected_occurrences=report['selected_occurrences']))
        return MembershipFrame(index, arrays, _json(report))

    def finish(self):
        """Complete only after all121 contexts/all49 originals and final closure."""
        _require(not self._failed and not self._finished and self._next == 121
            and self._source_ids == set(range(49)), 'incomplete/failed membership stream cannot complete')
        _require(dict(self._totals) == self._v3['totals'] and self._selected['original'] == 0,
            'complete retained population or original-noop totals differ')
        verify_files(self._bindings)
        _require(self._table_hashes == {art: {name: array_sha(getattr(table, name)) for name in MEAN_ARRAYS}
            for art, table in self._tables.items()}, 'private source evidence changed during membership join')
        self._finished = True
        return dict(status='complete_source_context_membership_join', key=self.key, frames=121,
            original_fingerprints_verified=49, groups=len(self._v3['groups']), v3_totals=dict(self._totals),
            selected_by_time=dict(self._selected), frame_receipts=self._frame_receipts.copy(),
            input_bindings=dict(self._bindings), mean_array_hashes=self._table_hashes,
            source_translation_sha256=array_sha(self._translations),
            canonical_support_hashes={art: array_sha(value) for art, value in self._canonical.items()},
            admitted_keys_sha256=_digest({str(i): [list(key) for key in sorted(values)]
                for i, values in self._admitted.items()}), resource_estimate_bytes=self.resource_estimate,
            query_image_composed=False, error_array_access=False, scoring_or_threshold_selection=False,
            native_admission_or_quality_claim=False, binary_visibility_confirmed=True)
