"""Full-screen adjacent-original fold census from archived source contexts.

No source image, fitted alpha, native support or error array is used here.
This is an original-pair denominator, not intermediate-frame validation.
"""
import numpy as np

from cadence.inverse_drawing import _readonly
from probes.moving_context_validation import extent


FLAGS = {name: 1 << index for index, name in enumerate((
    'artwork_change', 'query_outside_canvas', 'held_outside_canvas',
    'query_endpoint_missing', 'held_endpoint_missing',
    'query_context_censored', 'held_context_censored', 'no_training_sources'))}


def _shape(value, label):
    value = tuple(value)
    if (len(value) != 2 or any(not isinstance(v, (int, np.integer))
            or isinstance(v, (bool, np.bool_)) or v <= 0 for v in value)):
        raise ValueError(label+' must be two positive integers')
    return tuple(map(int, value))


def validate_sources(records, source_ids, drawing_ids, positions, screen_shape):
    """Validate complete canonical source paths and their viewport geometry.

    Records map artwork to chronological (absolute ID, uint32 BGR words,
    boolean visible, boolean censored) tuples. File provenance is owned by the
    caller. Invisible background placeholders never establish a context.
    """
    screen = _shape(screen_shape, 'screen shape')
    ids, arts, poses = tuple(source_ids), tuple(drawing_ids), np.asarray(positions)
    if (not 2 <= len(ids) <= 64
            or any(not isinstance(i, (int, np.integer)) or isinstance(i, (bool, np.bool_))
                or not 0 <= int(i) <= 63 for i in ids)
            or any(a >= b for a, b in zip(ids, ids[1:]))):
        raise ValueError('2..64 chronological absolute source IDs in [0,63] required')
    ids = tuple(map(int, ids))
    if (len(arts) != len(ids) or any(not isinstance(a, str) or not a for a in arts)
            or set(records) != set(arts) or poses.shape != (len(ids), 2)
            or poses.dtype.kind not in 'iu'
            or any(not -(1 << 63) <= int(p) < (1 << 63) for p in poses.ravel())):
        raise ValueError('complete artwork roster and signed-64-bit integer poses required')
    local, by_id = None, {}
    for art, rows in records.items():
        expected = [sid for sid, identity in zip(ids, arts) if identity == art]
        if [row[0] for row in rows] != expected:
            raise ValueError('source records must exactly match the chronological artwork roster')
        for sid, background, visible, censored in rows:
            b, v, c = map(np.asarray, (background, visible, censored))
            if (b.ndim != 3 or b.shape[-1] != 3 or b.dtype != np.uint32
                    or v.shape != b.shape[:2] or v.dtype != bool
                    or c.shape != v.shape or c.dtype != bool):
                raise ValueError('uint32 canonical BGR words and boolean source masks required')
            shape = _shape(v.shape, 'canonical shape')
            local = shape if local is None else local
            if shape != local:
                raise ValueError('one canonical shape is required')
            values = np.ascontiguousarray(b).view(np.float32)
            if not np.isfinite(values).all() or np.any((values < 0) | (values > 255)):
                raise ValueError('source backgrounds must encode finite float32 values in [0,255]')
            allowed = np.zeros(local, bool)
            placement = extent(poses[ids.index(sid)], local, screen)
            if placement is not None:
                allowed[placement[0]] = True
            if np.any(v & ~allowed):
                raise ValueError('a source canonical sample marked visible lies offscreen')
            by_id[sid] = (art, b, v, c)
    return ids, arts, poses, screen, local, by_id


def _endpoint_context(sid, rows, original, position, screen, local):
    _, wanted, visible, _ = original
    bits, censored = np.zeros(local, np.uint64), np.zeros(local, bool)
    for other_id, background, other_visible, other_censored in rows:
        match = visible & other_visible & np.all(background == wanted, axis=-1)
        bits |= match.astype(np.uint64) << np.uint64(other_id)
        censored |= match & other_censored
    if np.any(visible & ((bits & (np.uint64(1) << np.uint64(sid))) == 0)):
        raise ValueError('visible original endpoint lacks its own source membership')
    result = dict(bits=np.zeros(screen, np.uint64), censored=np.zeros(screen, bool),
        inside=np.zeros(screen, bool))
    placement = extent(position, local, screen)
    if placement is not None:
        canonical, destination = placement
        result['bits'][destination] = bits[canonical]
        result['censored'][destination] = censored[canonical]
        result['inside'][destination] = True
    return result


def iter_original_pair_population(records, *, source_ids, drawing_ids, positions, screen_shape):
    """Yield every screen coordinate for every adjacent original pair, once.

    Q is the later original and H the preceding original, without time rounding
    or skipping drawing changes. Each side's group uses its OWN endpoint's
    canonical texel and exact float32 B words, including censored matches.
    Eligible pixels have flags == 0. Their excluded fold is query_bits | held_bits;
    both endpoint IDs necessarily belong to it. Fold counts are exact, unsampled.

    Outside-canvas endpoints remain explicitly untested, even if upstream knows
    that exterior to be transparent. Canonical-only archives cannot disambiguate
    all exterior visibility/censor states. Missing canonical endpoints, censored
    groups and artwork changes stay in the full denominator. Global training
    availability is structural only: remaining artwork, calibration, rank and
    fitted support are not checked. No fold fit or source/native score runs here.

    Input arrays must remain immutable during iteration. Only the current and
    previous endpoint context maps are retained; output arrays are read-only.
    """
    ids, arts, poses, screen, local, originals = validate_sources(
        records, source_ids, drawing_ids, positions, screen_shape)
    allowed = np.uint64(sum(1 << sid for sid in ids))
    previous = _endpoint_context(ids[0], records[arts[0]], originals[ids[0]], poses[0], screen, local)
    for index in range(1, len(ids)):
        sid, art = ids[index], arts[index]
        current = _endpoint_context(sid, records[art], originals[sid], poses[index], screen, local)
        q, h = current, previous
        excluded = q['bits'] | h['bits']
        tests = dict(artwork_change=np.full(screen, art != arts[index-1], bool),
            query_outside_canvas=~q['inside'], held_outside_canvas=~h['inside'],
            query_endpoint_missing=q['inside'] & (q['bits'] == 0),
            held_endpoint_missing=h['inside'] & (h['bits'] == 0),
            query_context_censored=q['censored'], held_context_censored=h['censored'],
            no_training_sources=excluded == allowed)
        flags = np.zeros(screen, np.uint8)
        for name, flag in FLAGS.items():
            flags |= tests[name].astype(np.uint8) * flag
        eligible = flags == 0
        own = np.uint64((1 << sid) | (1 << ids[index-1]))
        if np.any((excluded[eligible] & own) != own):
            raise ValueError('both scored originals must be excluded scene-wide')
        keys, counts = np.unique(excluded[eligible], return_counts=True)
        remaining = np.ones(screen, bool)
        partitions = {}
        for name in FLAGS:
            partitions[name] = int(np.count_nonzero(remaining & tests[name]))
            remaining &= ~tests[name]
        partitions['eligible'] = int(eligible.sum())
        if sum(partitions.values()) != flags.size or int(counts.sum()) != partitions['eligible']:
            raise ValueError('complete original-pair denominator was not preserved')
        arrays = dict(query_bits=q['bits'], held_bits=h['bits'], flags=flags,
            fold_keys=keys, fold_counts=counts.astype(np.int64))
        yield dict(query_source_id=sid, held_source_id=ids[index-1],
            query_drawing_id=art, held_drawing_id=arts[index-1],
            query_position_xy=poses[index].tolist(), held_position_xy=poses[index-1].tolist(),
            counts=dict(total_pixels=flags.size, eligible=partitions['eligible'],
                unavailable=flags.size-partitions['eligible'], folds=len(keys),
                partitions=partitions, overlapping_flags={name: int(mask.sum()) for name, mask in tests.items()}),
            arrays={name: _readonly(value) for name, value in arrays.items()})
        previous = current
