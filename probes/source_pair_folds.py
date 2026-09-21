"""Exact own-endpoint background groups for whole-source diagnostic holdouts.

This constructs ORIGINAL-pair folds, not a native-output population or a test
of novel interpolated backgrounds. The caller supplies registered per-texel
source paths and original censoring; no RGB, fitted opacity or losses are read.
"""
import numpy as np

from cadence.inverse_drawing import _readonly


REASONS = ('query_endpoint_missing', 'held_endpoint_missing',
    'query_context_censored', 'held_context_censored', 'artwork_change',
    'no_training_sources')


def build_source_pair_folds(background_bits, visible, censored, *, source_ids,
                            drawing_ids, endpoint_indices):
    """Group each side by its OWN endpoint and exclude their union scene-wide.

    ``background_bits`` is exact uint32 N,2,T,3 encoding finite float32 BGR in
    [0,255]. Visibility and original-composite censoring are boolean N,2,T.
    Absolute chronological source IDs are in [0,63], without renumbering their
    bit positions; drawing IDs give the artwork at each of the T originals.
    Integer N,2 endpoint indices identify distinct query and held originals.

    Every visible same-art bit-identical B belongs to its endpoint group,
    INCLUDING censored members. Missing endpoints, censored context members,
    artwork changes or no remaining training originals make the row unavailable.
    Reasons can overlap. Such rows retain context evidence but have fold_id -1,
    never a usable empty-exclusion fallback. Eligible means a structurally
    defined fold, not sufficient calibration, support, rank or prediction quality.

    Fold keys are sorted exact uint64 unions. CSR members retain stable input
    row order within each key. The result neither certifies input registration
    nor treats empty contexts as known exterior; both require separate evidence.
    """
    b, v, c = map(np.asarray, (background_bits, visible, censored))
    if (b.ndim != 4 or b.shape[1] != 2 or b.shape[-1] != 3
            or b.dtype != np.uint32 or not 2 <= b.shape[2] <= 64
            or v.shape != b.shape[:-1] or v.dtype != bool
            or c.shape != v.shape or c.dtype != bool):
        raise ValueError('uint32 N,2,T,3 background words and matching boolean masks required, 2<=T<=64')
    colors = np.ascontiguousarray(b).view(np.float32)
    if not np.isfinite(colors).all() or np.any((colors < 0) | (colors > 255)):
        raise ValueError('background words must encode finite float32 BGR in [0,255]')
    rows, _, times, _ = b.shape
    ids = tuple(source_ids)
    if (len(ids) != times
            or any(not isinstance(i, (int, np.integer)) or isinstance(i, (bool, np.bool_))
                   or not 0 <= int(i) <= 63 for i in ids)
            or any(a >= b for a, b in zip(ids, ids[1:]))):
        raise ValueError('one strictly increasing absolute source ID in [0,63] per original required')
    ids = tuple(map(int, ids))
    arts = tuple(drawing_ids)
    if len(arts) != times or any(not isinstance(art, str) or not art.strip() for art in arts):
        raise ValueError('one nonempty artwork ID per original required')
    endpoints = np.asarray(endpoint_indices)
    if (endpoints.shape != (rows, 2) or endpoints.dtype.kind not in 'iu'
            or np.any(endpoints < 0) or np.any(endpoints >= times)
            or np.any(endpoints[:, 0] == endpoints[:, 1])):
        raise ValueError('distinct in-bounds integer N,2 original endpoint indices required')
    endpoints = endpoints.astype(np.int64, copy=False)
    bits = np.zeros((rows, 2), np.uint64)
    endpoint_visible = np.zeros((rows, 2), bool)
    context_censored = np.zeros((rows, 2), bool)
    endpoint_art = np.empty((rows, 2), object)
    row_index = np.arange(rows)
    art_array = np.asarray(arts, object)
    for side in range(2):
        index = endpoints[:, side]
        endpoint_visible[:, side] = v[row_index, side, index]
        endpoint_art[:, side] = art_array[index]
        wanted = b[row_index, side, index]
        for t, source_id in enumerate(ids):
            match = (endpoint_visible[:, side] & v[:, side, t]
                & (endpoint_art[:, side] == arts[t])
                & np.all(b[:, side, t] == wanted, axis=-1))
            bits[:, side] |= match.astype(np.uint64) << np.uint64(source_id)
            context_censored[:, side] |= match & c[:, side, t]
    excluded = bits[:, 0] | bits[:, 1]
    allowed = np.uint64(sum(1 << source_id for source_id in ids))
    reasons = dict(query_endpoint_missing=~endpoint_visible[:, 0],
        held_endpoint_missing=~endpoint_visible[:, 1],
        query_context_censored=context_censored[:, 0],
        held_context_censored=context_censored[:, 1],
        artwork_change=endpoint_art[:, 0] != endpoint_art[:, 1],
        no_training_sources=excluded == allowed)
    eligible = ~np.logical_or.reduce([reasons[name] for name in REASONS])
    members = np.flatnonzero(eligible).astype(np.int64)
    keys, group_id, counts = np.unique(excluded[members], return_inverse=True, return_counts=True)
    fold_id = np.full(rows, -1, np.int64)
    fold_id[members] = group_id
    members = members[np.argsort(group_id, kind='stable')]
    pointers = np.concatenate((np.zeros(1, np.int64), np.cumsum(counts, dtype=np.int64)))
    arrays = dict(context_bits=bits, excluded_bits=excluded, endpoint_visible=endpoint_visible,
        context_censored=context_censored, eligible=eligible, fold_id=fold_id,
        fold_keys=keys, fold_ptr=pointers, fold_members=members)
    return dict(schema='own_original_endpoint_source_folds_v1',
        arrays={name: _readonly(value) for name, value in arrays.items()},
        reasons={name: _readonly(value) for name, value in reasons.items()},
        counts=dict(rows=rows, eligible=int(eligible.sum()), unavailable=int((~eligible).sum()),
            folds=len(keys), reasons={name: int(value.sum()) for name, value in reasons.items()}),
        source_ids=list(ids), drawing_ids=list(arts),
        context_equality='exact float32 bit patterns, not numeric equality or tolerance',
        exclusion_scope='whole original source IDs, including all artwork and nuisance fitting',
        eligibility_semantics='structurally defined exclusion, not fit sufficiency or correctness',
        source_path_registration_verified_here=False, original_censoring_verified_here=False,
        known_exterior_inferred=False, novel_interpolated_background_tested=False,
        native_population_covered=False, threshold_selected=False)
