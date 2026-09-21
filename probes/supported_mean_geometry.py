"""Freeze supported-context grain measurements without reading residual values."""
from collections.abc import Mapping
from dataclasses import dataclass, field
import json
from types import MappingProxyType

import numpy as np

from cadence.clean_opaque_components import _array_sha
from probes.accepted_context_stream import _plain
from probes.audit_v15_scenes import geometry
from probes.chunked_context_scoring import FrozenContrastGroup
from probes import moving_context_validation as contrast
from probes import moving_context_validation_fast as search


PROTOCOL = 'probes/supported_mean_geometry_protocol.md'
NEW_PRODUCERS = set(search.NEW_PRODUCERS) | {
    'probes/supported_mean_geometry.py', 'eval/test_supported_mean_geometry.py', PROTOCOL,
    'probes/chunked_context_scoring.py', 'eval/test_chunked_context_scoring.py',
    'probes/accepted_context_stream.py', 'probes/audit_v15_scenes.py',
    'cadence/clean_opaque_components.py',
}
SEARCH = MappingProxyType(dict(search_cap=8192, train_cap=256, validation_cap=128, gap=8))
POLICY = dict(schema='supported_context_mean_geometry_v1', source_frames=49,
    output_frames=121, source_fps=24, output_fps=60,
    population='complete candidate groups from fresh accepted-V26 supported census',
    stencils=['paired', 'fixed_screen', 'wrong_held_offset'],
    search=dict(SEARCH), control_anchors='same primary anchors and guarded bands',
    all49_translations_define_search_axis=True, absolute_source_ids_preserved=True,
    both_exterior_groups_retained=True, empty_stencil_is_native_identity=False,
    original_residual_access=False, target_or_error_access=False,
    prior_scores_reused=False, threshold_selected=False, artifact_bound_claimed=False,
    complete_census_authentication_required_by_caller=True,
    all12_geometry_freeze_required_before_scoring=True)


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _integer(value, minimum, maximum, name):
    _require(not isinstance(value, (bool, np.bool_)) and isinstance(value, (int, np.integer))
        and minimum <= int(value) <= maximum, name+' requires a bounded integer')
    return int(value)


def _pair(value, name):
    _require(isinstance(value, (list, tuple)) and len(value) == 2,
        name+' requires two integer coordinates')
    return tuple(_integer(v, -(1 << 63), (1 << 63)-1, name) for v in value)


def _immutable(array):
    return np.frombuffer(array.tobytes(), dtype=array.dtype).reshape(array.shape)


@dataclass(frozen=True)
class SupportedMeanGeometry:
    """One immutable complete source geometry shared by every case group.

    The caller authenticates the census, source fingerprints and certified-null
    bitset. This class checks/copies that large bitset once, not once per group.
    It provides no original/target RGB, residual provider or scoring interface.
    """
    case_id: str
    translations: np.ndarray = field(repr=False)
    drawing_ids: np.ndarray = field(repr=False)
    known_bits: np.ndarray = field(repr=False)
    hashes: Mapping = field(init=False, repr=False)

    def __post_init__(self):
        _require(type(self.case_id) is str and bool(self.case_id.strip()), 'explicit case identity required')
        t, ids, known = (np.asarray(v) for v in (self.translations, self.drawing_ids, self.known_bits))
        _require(t.dtype == np.int64 and t.shape == (49, 2)
            and all(int(float(v)) == int(v) for v in t.ravel()),
            'complete49 float64-roundtrippable integer source translations required')
        _require(ids.dtype == np.dtype('<U1') and ids.shape == (49,)
            and set(ids.tolist()) <= {'a', 'b'}, 'complete49 ordered artwork identities required')
        _require(known.dtype == np.uint64 and known.ndim == 2 and min(known.shape) > 0
            and known.size <= 4_194_304 and not np.any(known >> np.uint64(49)),
            'bounded current source-null certification with only49 source bits required')
        for name, value in (('translations', t), ('drawing_ids', ids), ('known_bits', known)):
            object.__setattr__(self, name, _immutable(value))
        object.__setattr__(self, 'hashes', MappingProxyType({name: _array_sha(getattr(self, name))
            for name in ('translations', 'drawing_ids', 'known_bits')}))

    def freeze_group(self, contract, group_key, occurrences, *, group_id):
        """Return immutable scoring geometry plus detached search/identity records.

        Only a complete, unoccluded candidate group may enter. Empty observed
        contexts, missing held-self membership and disabled frames are refused.
        Exact exterior and cancelling groups retain their occurrence mass even
        when they require no anchors. Controls never receive alternate anchors.
        """
        _require(isinstance(contract, Mapping), 'explicit collected frame contract required')
        contract = json.loads(json.dumps(_plain(contract), allow_nan=False))
        index = _integer(contract['output_index'], 0, 120, 'output index')
        sid = _integer(contract['held_source_id'], 0, 48, 'held source ID')
        count = _integer(occurrences, 1, self.known_bits.size, 'group occurrence count')
        group_id = _integer(group_id, 0, (1 << 63)-1, 'group ID')
        q, h = _pair(contract['query_position'], 'query position'), _pair(contract['held_position'], 'held position')
        _require(contract['case_id'] == self.case_id and contract['clean'] is False
            and contract['anchor'] is False and index % 5 != 0 and sid == index*24//60
            and contract['screen_shape'] == list(self.known_bits.shape)
            and contract['context_membership_confirmed'] is True
            and type(contract['exterior_confirmed']) is bool,
            'supported candidate requires matching case/clock/geometry and confirmed context')
        for field_name in ('accepted_support_provenance', 'context_provenance'):
            _require(type(contract[field_name]) is str and bool(contract[field_name].strip()),
                'explicit current support and original-context provenance required')
        art = str(self.drawing_ids[sid])
        all_art_ids = [i for i, value in enumerate(self.drawing_ids) if value == art]
        _require(contract['drawing_id'] == art and contract['source_ids'] == all_art_ids
            and all(type(value) is int for value in contract['source_ids'])
            and h == tuple(map(int, self.translations[sid])),
            'complete same-art absolute IDs and actual held translation required')
        matrices = np.repeat(np.eye(3)[None], 49, axis=0)
        matrices[:, :2, 2] = self.translations
        try:
            with np.errstate(invalid='raise', over='raise'):
                _, _, expected_q = geometry(index, matrices, self.drawing_ids.tolist())
        except FloatingPointError as error:
            raise ValueError('query translation exceeds integer geometry') from error
        _require(q == tuple(map(int, expected_q)), 'query translation differs from complete original clock')
        key = np.asarray(group_key)
        _require(key.dtype == np.uint64 and key.shape == (4,) and np.all(key[2:] <= 1),
            'exact four-word context group and binary exterior flags required')
        bits, exterior = tuple(map(int, key[:2])), tuple(map(bool, key[2:]))
        allowed = sum(1 << i for i in all_art_ids)
        for selected, outside in zip(bits, exterior):
            _require(not selected & ~allowed and ((selected == 0) == outside),
                'empty context requires explicit exterior; all observed IDs must match artwork')
        _require(exterior[1] or bool(bits[1] & (1 << sid)), 'observed held side must contain its own original')
        if any(exterior):
            _require(contract['exterior_confirmed'] is True
                and type(contract['exterior_provenance']) is str
                and bool(contract['exterior_provenance'].strip()), 'independent exterior certification required')
        # Subtractions inside the shared stencil helper must not wrap int64.
        for selected, position in ((bits[0], q), (bits[1], h), (bits[1], q)):
            for source_id in contrast.ids_from_bits(selected):
                for axis in (0, 1):
                    delta = int(self.translations[source_id, axis])-position[axis]
                    _require(-(1 << 63) <= delta < (1 << 63), 'source offset exceeds int64 arithmetic')
        variants = contrast.stencils(self.translations, q, h, bits)
        training, validation, search_record = search.select_anchors(
            self.known_bits, self.translations, variants[0], **SEARCH)
        anchors = np.concatenate((training, validation))
        available = np.ones((len(anchors), 3), bool)
        for mode, stencil in enumerate(variants[1:], 1):
            in_band = np.concatenate([search.footprint_in_band(xy, stencil, search_record['axis'], band)
                for xy, band in zip((training, validation), search_record['bands'])])
            available[:, mode] = search.footprint_available(self.known_bits, anchors, stencil) & in_band
        group = FrozenContrastGroup(group_id, count, anchors, len(training), variants, available,
            search_record['axis'], search_record['bands'])
        identity = dict(case_id=self.case_id, output_index=index, group_id=group_id,
            drawing_id=art, held_source_id=sid, query=list(q), held=list(h),
            source_ids=all_art_ids, bits=list(bits), exterior=list(exterior), occurrences=count,
            source_geometry_hashes=dict(self.hashes),
            accepted_support_provenance=contract['accepted_support_provenance'],
            context_provenance=contract['context_provenance'],
            exterior_provenance=contract['exterior_provenance'],
            empty_noise_stencil_is_native_identity=False)
        return group, json.loads(json.dumps(search_record)), identity
