"""Source/context-only census and exterior validation of paired context means.

No candidate pixels, fitted colors, old noise moments or query artwork are
read. The supplied query background/registration/foreground visibility are
explicit inputs, not recovered scene decomposition.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing
from pathlib import Path
import shutil
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cadence.fable_grain_context import support_mask
from probes.audit_occupancy_graph import array_sha
from probes.audit_v15_scenes import geometry
from probes.context_mean_contrast import (MeanContrastStencil, contrast_moments,
    mean_contrast_stencil, sample_contrasts, score_contrasts)
from probes.fable_grain_context_census import CASE_KEYS, bind_cases
from probes.probe_v15_multiscene import source_only
from probes.v15_scene_pipeline import observation_hash


PROTOCOL = 'probes/moving_context_validation_protocol.md'
NEW_PRODUCERS = ('probes/moving_context_validation.py',
    'eval/test_moving_context_validation.py', 'probes/context_mean_contrast.py',
    'eval/test_context_mean_contrast.py', 'cadence/fable_grain_context.py',
    'probes/fable_grain_context_census.py', PROTOCOL)
POLICY = dict(schema='moving_context_mean_validation_v1',
    population='all canonical-only unknown occurrences, all121 frames, all12 cases',
    clean_population='zero-noise canonical-only control, not accepted clean unknowns',
    source_context='same supplied artwork and canonical coordinate; uint32 RGB bits',
    means='uniform over every exact visible uncensored context observation',
    censored_context='any matching observation at RGB0 or255 makes the side unavailable',
    exterior='empty mean only for declared outside-canvas unoccluded exact background',
    group_selection='all context bit pairs, no outcome-selected group omission',
    nuisance='original float64(I)-float64(B) at certified unoccluded exterior only',
    bands='two perpendicular half-screen bands, eight-pixel separating gap',
    anchor_search_cap=8192, training_cap=256, validation_cap=128, gap_pixels=8,
    minimum_training=2, minimum_validation=1,
    controls=['fixed_screen', 'wrong_held_offset'],
    control_positions='same primary anchors, separately certified complete footprint',
    all_groups_and_anchors_frozen_before_any_contrast_scoring=True,
    anchor_selection='geometry, visibility and fixed endpoint-censoring rule; not contrast values',
    target_rgb_or_artwork_read=False, fitted_rgba_read=False, error_maps_read=False,
    old_noise_moments_read=False, candidate_rendered=False, admission_threshold=None,
    spatial_stationarity_is_assumed=True, independent_sample_count_claimed=False,
    artifact_bound_claimed=False)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).write_text(json.dumps(value, sort_keys=True, indent=1, allow_nan=False)+'\n')


def save_arrays(path, **arrays):
    with Path(path).open('xb') as stream:
        np.savez_compressed(stream, **arrays)
    return dict(path=Path(path).name, sha256=sha(path))


def verify(bindings):
    for name, expected in bindings.items():
        if sha(name) != expected:
            raise ValueError('bound file changed: '+str(name))


def snapshot_sources(output, bindings):
    """Preserve the live source dependency subset, not native input archives."""
    snapshots = {}
    for name, digest in sorted(bindings.items()):
        try:
            relative = Path(name).resolve().relative_to(ROOT)
        except ValueError:
            continue
        if relative.parts[0] not in ('cadence', 'probes', 'eval', 'tools'):
            continue
        target = output/'producers'/relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(name, target)
        snapshots[str(target)] = digest
    verify(snapshots)
    return snapshots


def integer_position(value):
    value = np.asarray(value)
    if (value.shape != (2,) or value.dtype.kind not in 'fiu'
            or not np.isfinite(value).all() or np.any(value != np.rint(value))
            or any(not -(1 << 63) <= int(v) < (1 << 63) for v in value)):
        raise ValueError('finite whole-pixel query translation required')
    return np.array([int(v) for v in value], np.int64)


def source_position(matrix):
    value = np.asarray(matrix)
    if (value.shape != (3, 3) or not np.isfinite(value).all()
            or not np.array_equal(value[:2, :2], np.eye(2))
            or not np.array_equal(value[2], [0, 0, 1])):
        raise ValueError('translation-only source geometry required')
    return integer_position(value[:2, 2])


def extent(position, shape, screen):
    dx, dy = map(int, integer_position(position))
    h, w = shape
    sh, sw = screen
    x0, x1, y0, y1 = max(0, -dx), min(w, sw-dx), max(0, -dy), min(h, sh-dy)
    if x0 >= x1 or y0 >= y1:
        return None
    return np.s_[y0:y1, x0:x1], np.s_[y0+dy:y1+dy, x0+dx:x1+dx]


def canvas(position, shape, screen):
    result = np.zeros(screen, bool)
    pair = extent(position, shape, screen)
    if pair is not None:
        result[pair[1]] = True
    return result


def screen_arrays(obs):
    image, background, visible = map(np.asarray, (obs.image, obs.background, obs.unoccluded))
    if (image.ndim != 3 or image.shape[-1] != 3 or image.dtype != np.float32
            or background.shape != image.shape or background.dtype != np.float32
            or visible.shape != image.shape[:2] or visible.dtype != bool
            or not np.isfinite(image).all() or not np.isfinite(background).all()
            or np.any(image < 0) or np.any(image > 255)
            or np.any(background < 0) or np.any(background > 255)):
        raise ValueError('bounded original float32 RGB and boolean visibility required')
    return image, background, visible


def context_bits(records, background, position, visible, local_shape):
    """Exact same-art context masks; records are privately copied originals."""
    background, visible = np.asarray(background), np.asarray(visible)
    if (background.ndim != 3 or background.shape[-1] != 3 or background.dtype != np.float32
            or visible.shape != background.shape[:2] or visible.dtype != bool
            or not np.isfinite(background).all() or np.any(background < 0) or np.any(background > 255)):
        raise ValueError('bounded query float32 background and boolean visibility required')
    bits, censored = np.zeros(visible.shape, np.uint64), np.zeros(visible.shape, bool)
    pair = extent(position, local_shape, visible.shape)
    if pair is None:
        return bits, censored
    local, screen = pair
    query_bits = np.ascontiguousarray(background[screen]).view(np.uint32)
    for sid, source_bits, source_visible, source_censored in records:
        match = (source_visible[local] & visible[screen]
            & np.all(source_bits[local] == query_bits, axis=-1))
        bits[screen] |= match.astype(np.uint64) << np.uint64(sid)
        censored[screen] |= match & source_censored[local]
    return bits, censored


def source_tables(facade, expected, outside_known):
    if tuple(facade.source_ids) != tuple(range(49)):
        raise ValueError('complete49-source original roster required')
    records = {identity: [] for identity in facade.drawing_ids}
    if (set(outside_known) != set(records)
            or any(type(value) is not bool for value in outside_known.values())):
        raise ValueError('explicit boolean exterior contracts for every artwork required')
    positions, identities, fingerprints = [], [], {}
    known = np.zeros(facade.screen_shape, np.uint64)
    for sid in facade.source_ids:
        obs = facade.source_observation(sid)
        digest = observation_hash(obs)
        if (obs.source_id != sid or obs.time != sid/24
                or digest != expected[str(sid)] or obs.drawing_id not in records
                or facade.drawing_id_at_source(sid) != obs.drawing_id):
            raise ValueError('original source fingerprint or identity changed')
        image, background, visible = screen_arrays(obs)
        position = source_position(obs.local_to_screen)
        positions.append(position)
        identities.append(obs.drawing_id)
        fingerprints[str(sid)] = digest
        local_visible = np.zeros(facade.local_shape, bool)
        local_b = np.zeros((*facade.local_shape, 3), np.uint32)
        local_censored = np.zeros(facade.local_shape, bool)
        censored = ((image == 0) | (image == 255)).any(-1)
        pair = extent(position, facade.local_shape, facade.screen_shape)
        if pair is not None:
            local, screen = pair
            local_visible[local] = visible[screen]
            local_b[local] = np.ascontiguousarray(background[screen]).view(np.uint32)
            local_censored[local] = censored[screen]
        records[obs.drawing_id].append((sid, local_b, local_visible, local_censored))
        null = (visible & ~canvas(position, facade.local_shape, facade.screen_shape) & ~censored
            if outside_known[obs.drawing_id] else np.zeros(facade.screen_shape, bool))
        known |= null.astype(np.uint64) << np.uint64(sid)
    return records, np.array(positions, np.int64), np.array(identities), known, fingerprints


def classify(query, held, visible):
    """Both observed sides are means, even when a canonical fit is supported."""
    unknown = ~(query['known'] & held['known'])
    qext, hext = query['exterior'], held['exterior']
    qavailable = qext | ((query['bits'] != 0) & ~query['censored'])
    havailable = hext | ((held['bits'] != 0) & ~held['censored'])
    eligible = unknown & visible & qavailable & havailable
    counts = dict(unknown=int(unknown.sum()), eligible=int(eligible.sum()),
        occluded_unknown=int((unknown & ~visible).sum()),
        query_missing_context=int((unknown & visible & ~qext & (query['bits'] == 0)).sum()),
        held_missing_context=int((unknown & visible & ~hext & (held['bits'] == 0)).sum()),
        query_censored=int((unknown & visible & ~qext & query['censored']).sum()),
        held_censored=int((unknown & visible & ~hext & held['censored']).sum()))
    pair = np.column_stack((np.where(qext, 0, query['bits'])[eligible],
        np.where(hext, 0, held['bits'])[eligible], qext[eligible], hext[eligible])).astype(np.uint64)
    rows, counts_per_row = np.unique(pair, axis=0, return_counts=True)
    return rows, counts_per_row.astype(np.int64), counts, unknown


def ids_from_bits(bits):
    return np.array([i for i in range(64) if int(bits) & (1 << i)], np.int64)


def stencils(translations, query, held, bits):
    qids, hids = (ids_from_bits(value) for value in bits)
    return (mean_contrast_stencil(translations, query, held, qids, hids),
        mean_contrast_stencil(np.zeros_like(translations), [0, 0], [0, 0], qids, hids),
        mean_contrast_stencil(translations, query, query, qids, hids))


def footprint_available(known, anchors, stencil):
    h, w = known.shape
    valid = np.ones(len(anchors), bool)
    for sid, delta in zip(stencil.source_ids, stencil.offsets):
        x = anchors[:, 0].astype(object)+int(delta[0])
        y = anchors[:, 1].astype(object)+int(delta[1])
        good = (x >= 0) & (x < w) & (y >= 0) & (y < h)
        selected = np.flatnonzero(valid & good)
        valid &= good
        if len(selected):
            valid[selected] &= (known[np.asarray(y[selected], np.int64), np.asarray(x[selected], np.int64)]
                & (np.uint64(1) << np.uint64(sid))) != 0
        if not valid.any():
            break
    return valid


def footprint_in_band(anchors, stencil, axis, band):
    if not len(stencil.weights):
        return np.ones(len(anchors), bool)
    coordinate = anchors[:, axis].astype(object)
    return ((coordinate+int(stencil.offsets[:, axis].min()) >= band[0])
        & (coordinate+int(stencil.offsets[:, axis].max()) < band[1]))


def select_anchors(known, translations, stencil, *, search_cap=8192, train_cap=256,
                   validation_cap=128, gap=8):
    """Bounded footprint search over supplied null/censoring certification."""
    if min(search_cap, train_cap, validation_cap) < 1 or gap < 0:
        raise ValueError('positive anchor budgets and nonnegative gap required')
    spans = np.ptp(np.asarray(translations), axis=0)
    axis = 1 if spans[0] >= spans[1] else 0
    h, w = known.shape
    dimensions = np.array([w, h], np.int64)
    midpoint = int(dimensions[axis])//2
    bands = ((0, max(0, midpoint-gap//2)),
        (min(int(dimensions[axis]), midpoint+(gap-gap//2)), int(dimensions[axis])))
    if not len(stencil.weights):
        return (np.empty((0, 2), np.int64), np.empty((0, 2), np.int64),
            dict(axis=axis, bands=bands, algebraic_cancellation=True, searched=[0, 0], found=[0, 0]))
    minimum, maximum = stencil.offsets.min(0), stencil.offsets.max(0)
    results, searched, found = [], [], []
    for (start, stop), cap in zip(bands, (train_cap, validation_cap)):
        low, high = np.maximum(0, -minimum), np.minimum(dimensions, dimensions-maximum)
        low[axis] = max(int(low[axis]), start-int(minimum[axis]))
        high[axis] = min(int(high[axis]), stop-int(maximum[axis]))
        size = np.maximum(0, high-low)
        count = int(size[0])*int(size[1])
        flat = (np.arange(count, dtype=np.int64) if count <= search_cap else
            np.linspace(0, count-1, search_cap, dtype=np.int64))
        anchors = (np.column_stack((flat % int(size[0]), flat//int(size[0])))+low
            if count else np.empty((0, 2), np.int64))
        valid = anchors[footprint_available(known, anchors, stencil)]
        searched.append(len(anchors)); found.append(len(valid))
        indices = (np.arange(len(valid)) if len(valid) <= cap else
            np.linspace(0, len(valid)-1, cap, dtype=np.int64))
        results.append(valid[indices])
    return (*results, dict(axis=axis, bands=bands, algebraic_cancellation=False,
        searched=searched, found=found, unavailable_is_bounded_search_only=True))


def collect_case(task):
    spec, directory = task
    import cv2
    from eval.regression_fixture import make_regression_case
    cv2.setNumThreads(1)
    started = time.monotonic()
    print(spec['key'], 'source/context collection started', flush=True)
    directory.mkdir(parents=True, exist_ok=False)
    case = make_regression_case(**spec['fixture_kwargs'])
    if case.source_fps != 24:
        raise ValueError('fixed original source clock required')
    facade = source_only(case)
    records, translations, identities, known_bits, hashes = source_tables(
        facade, spec['source_hashes'], spec['outside_known'])
    support = {}
    for identity, name in spec['support_files'].items():
        with np.load(name, allow_pickle=False) as archive:
            support[identity] = archive['supported'].copy()
        if support[identity].dtype != bool or support[identity].shape != case.local_shape:
            raise ValueError('canonical support shape or dtype changed')
    front = np.asarray(case.truth._occluder[1])
    if front.shape != case.screen_shape or not np.all((front == 0) | (front == 1)):
        raise ValueError('supplied binary foreground visibility required')
    visible = front == 0
    matrices = [case.source_local_to_screen(i) for i in range(49)]
    if any(not np.array_equal(source_position(m), t) for m, t in zip(matrices, translations)):
        raise ValueError('query source registration differs from originals')
    groups, frames, totals, previous = [], [], Counter(), None
    held_side = None
    for index in range(121):
        sid, identity, position = geometry(index, matrices, identities.tolist())
        position = integer_position(position)
        if identity != identities[sid]:
            raise ValueError('query supplied artwork differs from held original')
        if sid != previous:
            obs = facade.source_observation(sid)
            if observation_hash(obs) != hashes[str(sid)]:
                raise ValueError('held original changed during context extraction')
            bits, censored = context_bits(records[identity], obs.background, translations[sid],
                obs.unoccluded, case.local_shape)
            k, inside, _ = support_mask(support[identity], translations[sid],
                case.screen_shape, front, spec['outside_known'][identity])
            held_side = dict(known=k, bits=bits, censored=censored,
                exterior=(~inside & obs.unoccluded) if spec['outside_known'][identity] else np.zeros_like(inside))
            previous = sid
        background = case.truth.background_at(index/60)
        bits, censored = context_bits(records[identity], background, position, visible, case.local_shape)
        k, inside, _ = support_mask(support[identity], position, case.screen_shape, front,
            spec['outside_known'][identity])
        query = dict(known=k, bits=bits, censored=censored,
            exterior=(~inside & visible) if spec['outside_known'][identity] else np.zeros_like(inside))
        rows, masses, counts, unknown = classify(query, held_side, visible)
        support_hash = array_sha(~unknown)
        if support_hash != spec['expected_canonical_support_hashes'][index]:
            raise ValueError('canonical support control differs')
        if spec['condition'] == 'grain' and support_hash != spec['expected_accepted_support_hashes'][index]:
            raise ValueError('grain accepted support control differs')
        totals.update(counts)
        for row, mass in zip(rows, masses):
            if any(int(row[side]) == 0 and not bool(row[side+2]) for side in (0, 1)):
                raise ValueError('absent context must not become exact cancellation')
            groups.append(dict(output_index=index, source_id=int(sid), drawing_id=identity,
                query=position.tolist(), held=translations[sid].tolist(), bits=[int(row[0]), int(row[1])],
                exterior=[bool(row[2]), bool(row[3])], occurrences=int(mass)))
        frames.append(dict(output_index=index, support_sha256=support_hash, counts=counts,
            query_bits_sha256=array_sha(bits), held_bits_sha256=array_sha(held_side['bits'])))
    del records, case, facade
    train, validation, train_ptr, validation_ptr, masks, searches = [], [], [0], [0], [], []
    for row in groups:
        variants = stencils(translations, row['query'], row['held'], row['bits'])
        tx, vx, search = select_anchors(known_bits, translations, variants[0])
        train.append(tx); validation.append(vx)
        train_ptr.append(train_ptr[-1]+len(tx)); validation_ptr.append(validation_ptr[-1]+len(vx))
        anchors = np.concatenate((tx, vx))
        controls = []
        for s in variants[1:]:
            in_band = np.concatenate([footprint_in_band(a, s, search['axis'], band)
                for a, band in zip((tx, vx), search['bands'])])
            controls.append(footprint_available(known_bits, anchors, s) & in_band)
        masks.append(np.column_stack(controls))
        searches.append(search)
    arrays = save_arrays(directory/'geometry.npz', translations=translations, drawing_ids=identities,
        known_bits=known_bits, train_xy=np.concatenate(train) if train else np.empty((0, 2), np.int64),
        validation_xy=np.concatenate(validation) if validation else np.empty((0, 2), np.int64),
        train_ptr=np.array(train_ptr, np.int64), validation_ptr=np.array(validation_ptr, np.int64),
        control_available=np.concatenate(masks) if masks else np.empty((0, 2), bool))
    report = dict(status='all_patterns_and_anchor_geometry_frozen', key=spec['key'], policy=POLICY,
        source_hashes=hashes, source_roster=identities.tolist(), spec=spec,
        groups=groups, searches=searches, frames=frames, totals=dict(totals), geometry=arrays,
        supplied_query_access=['background_at', 'binary occluder alpha', 'integer registration'],
        source_patterns_select_on_null_residual_values=False,
        elapsed_seconds=time.monotonic()-started)
    write(directory/'population.json', report)
    print(spec['key'], 'population frozen', len(groups), 'groups', totals['eligible'],
        'eligible occurrences', round(report['elapsed_seconds'], 2), 'seconds', flush=True)
    return dict(path=str((directory/'population.json').resolve()), sha256=sha(directory/'population.json'),
        geometry_path=str((directory/'geometry.npz').resolve()), geometry_sha256=arrays['sha256'])


def _load_population(item):
    verify({item['path']: item['sha256'], item['geometry_path']: item['geometry_sha256']})
    report = read(item['path'])
    if report['status'] != 'all_patterns_and_anchor_geometry_frozen' or report['policy'] != POLICY:
        raise ValueError('fixed source/context population required')
    with np.load(item['geometry_path'], allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in archive.files}
    return report, arrays


def _group_data(report, arrays):
    result, pointer = [], 0
    for g, row in enumerate(report['groups']):
        tx = arrays['train_xy'][arrays['train_ptr'][g]:arrays['train_ptr'][g+1]]
        vx = arrays['validation_xy'][arrays['validation_ptr'][g]:arrays['validation_ptr'][g+1]]
        anchors = np.concatenate((tx, vx))
        variants = stencils(arrays['translations'], row['query'], row['held'], row['bits'])
        control = arrays['control_available'][pointer:pointer+len(anchors)]
        pointer += len(anchors)
        available = np.column_stack((np.ones(len(anchors), bool), control))
        result.append(dict(anchors=anchors, training=len(tx), stencils=variants,
            available=available, values=np.zeros((3, len(anchors), 3), np.float64)))
    if pointer != len(arrays['control_available']):
        raise ValueError('control-availability registry shape differs')
    return result


def score_case(task):
    item, global_freeze = task
    import cv2
    cv2.setNumThreads(1)
    started = time.monotonic()
    verify(global_freeze)
    report, arrays = _load_population(item)
    print(report['key'], 'null replay started after global pattern freeze', flush=True)
    from eval.regression_fixture import make_regression_case
    facade = source_only(make_regression_case(**report['spec']['fixture_kwargs']))
    groups = _group_data(report, arrays)
    directory = Path(item['path']).parent
    evidence, source_hashes = {}, {}
    for sid in range(49):
        obs = facade.source_observation(sid)
        digest = observation_hash(obs)
        if (digest != report['source_hashes'][str(sid)] or obs.drawing_id != report['source_roster'][sid]
                or not np.array_equal(source_position(obs.local_to_screen), arrays['translations'][sid])):
            raise ValueError('source/null replay differs from frozen population')
        source_hashes[str(sid)] = digest
        image, background, visible = screen_arrays(obs)
        censored = ((image == 0) | (image == 255)).any(-1)
        null = (visible & ~canvas(arrays['translations'][sid], facade.local_shape, facade.screen_shape) & ~censored
            if report['spec']['outside_known'][obs.drawing_id] else np.zeros(facade.screen_shape, bool))
        if not np.array_equal(null, (arrays['known_bits'] & (np.uint64(1) << np.uint64(sid))) != 0):
            raise ValueError('certified-null/censoring geometry changed')
        null_bits = null.astype(np.uint64)
        parts, coordinates = [], []
        for group in groups:
            for mode, stencil in enumerate(group['stencils']):
                rows = stencil.source_ids == sid
                if not rows.any():
                    continue
                anchors = group['anchors'][group['available'][:, mode]]
                if not len(anchors):
                    continue
                partial = MeanContrastStencil(np.zeros(rows.sum(), np.int64),
                    stencil.offsets[rows], stencil.weights[rows])
                if not footprint_available(null_bits, anchors, partial).all():
                    raise ValueError('uncertified residual access attempted')
                coords = anchors[:, None]+partial.offsets[None]
                coordinates.append(coords.reshape(-1, 2))
                parts.append((group, mode, anchors, partial))
        h, w = facade.screen_shape
        points = np.concatenate(coordinates) if coordinates else np.empty((0, 2), np.int64)
        flat = np.unique(points[:, 1]*w+points[:, 0])
        del points, coordinates
        xy = np.column_stack((flat % w, flat//w))
        original, b = image[xy[:, 1], xy[:, 0]], background[xy[:, 1], xy[:, 0]]
        residual = np.zeros((1, h, w, 3), np.float64)
        residual[0, xy[:, 1], xy[:, 0]] = original.astype(np.float64)-b.astype(np.float64)
        evidence[str(sid)] = save_arrays(directory/f'null-source-{sid:02}.npz', xy=xy,
            original=original, background=b)
        for group, mode, anchors, partial in parts:
            # Every source sample was checked above. Avoid repeatedly scanning
            # the complete screen's certification bitmap for each small group.
            xy = anchors[:, None]+partial.offsets[None]
            contribution = np.einsum('knc,n->kc', residual[0, xy[..., 1], xy[..., 0]], partial.weights)
            group['values'][mode, group['available'][:, mode]] += contribution
        if sid % 12 == 0:
            print(report['key'], 'null source', sid, 'samples', len(flat), flush=True)
    scores, output_arrays = [], {}
    names = ('paired', 'fixed_screen', 'wrong_held_offset')
    for g, (row, group) in enumerate(zip(report['groups'], groups)):
        modes = {}
        for mode, name in enumerate(names):
            valid = group['available'][:, mode]
            ntrain = group['training']
            training = group['values'][mode, :ntrain][valid[:ntrain]]
            validation = group['values'][mode, ntrain:][valid[ntrain:]]
            output_arrays[f'g{g}_{name}'] = group['values'][mode]
            if not len(group['stencils'][mode].weights):
                modes[name] = dict(status='exact_algebraic_cancellation', measured_samples=0,
                    geometric_training_anchors=len(training), geometric_validation_anchors=len(validation),
                    predicted_contrast=[0., 0., 0.], not_native_image_equality=True)
                if mode and len(validation):
                    reference = group['values'][0, ntrain:][valid[ntrain:]]
                    maximum = np.abs(reference).max(1)
                    modes[name]['primary_target_validation'] = dict(samples=len(reference),
                        predicted_rmse=[0., 0., 0.], validation_mean=reference.mean(0).tolist(),
                        validation_rmse=np.sqrt(np.mean(reference**2, axis=0)).tolist(),
                        maximum_absolute_error=float(maximum.max()), bad_over_four=int((maximum > 4).sum()))
            elif len(training) < POLICY['minimum_training'] or len(validation) < POLICY['minimum_validation']:
                modes[name] = dict(status='insufficient_certified_anchors_in_bounded_search',
                    training=len(training), validation=len(validation))
            else:
                model = contrast_moments(training)
                reference = group['values'][0, ntrain:][valid[ntrain:]]
                modes[name] = dict(status='empirically_scored',
                    target='primary paired contrast at matched certified validation anchors',
                    training_model={key: value.tolist() if isinstance(value, np.ndarray) else value
                        for key, value in model.items()},
                    **score_contrasts(model, reference))
                if mode:
                    modes[name]['own_control_validation'] = score_contrasts(model, validation)
        scores.append(dict(group=g, occurrences=row['occurrences'], modes=modes))
    values = save_arrays(directory/'contrasts.npz', **output_arrays)
    totals = {}
    for name in names:
        count, mass = Counter(), Counter()
        for row in scores:
            status = row['modes'][name]['status']
            count[status] += 1; mass[status] += row['occurrences']
        totals[name] = dict(group_counts=dict(count), occurrence_counts=dict(mass))
    result = dict(status='complete', key=report['key'], policy=POLICY, population=item,
        source_hashes=source_hashes, scores=scores, contrasts=values, null_evidence=evidence,
        totals=totals, elapsed_seconds=time.monotonic()-started,
        all49_originals_replayed=True, old_noise_moments_read=False,
        source_residual_association='float64(original)-float64(background); time-ordered float64 contrast sum',
        native_render_arithmetic_reproduced=False)
    write(directory/'validation.json', result)
    verify(global_freeze)
    print(report['key'], 'validation complete', totals['paired'],
        round(result['elapsed_seconds'], 2), 'seconds', flush=True)
    return dict(path=str((directory/'validation.json').resolve()), sha256=sha(directory/'validation.json'))


def load_inputs(directory, independent):
    """Metadata approval plus exact source/support/producer closure, without RGBA loads.

    Previously independently audited native videos/maps are not re-read. Their
    completed report is bound; this study rechecks only its source dependency
    subset and canonical support inputs.
    """
    directory, independent = Path(directory).resolve(), Path(independent).resolve()
    approval = read(independent)
    if (approval.get('status') != 'complete' or Path(approval['review']).resolve() != directory/'review'
            or approval.get('cases_with_regressions') != []
            or approval.get('cases_with_nonzero_added_error') != []
            or approval.get('all_added_support_exact') is not True
            or approval.get('all_bound_files_unchanged') is not True
            or set(approval.get('cases', {})) != set(CASE_KEYS)):
        raise ValueError('complete independently accepted V23 source reference required')
    cases, inputs = bind_cases(directory, ROOT/'work/regression/runs/v16-context-v2-gates/review/report.json')
    marker = read(directory/'all-fits-frozen.json')
    design_path = directory/'suite-design.json'
    if (marker.get('status') != 'complete' or marker.get('suite_design_sha256') != sha(design_path)
            or marker.get('all_candidates_fixed_before_any_oracle_scoring') is not True):
        raise ValueError('complete accepted source design required')
    inputs[str(design_path)] = sha(design_path)
    producers = {}
    for name, digest in marker['producers'].items():
        producers[str(ROOT/name)] = digest
        producers[str(directory/'producers'/name)] = digest
    verify(producers)
    for name, digest in inputs.items():
        if approval['bindings'].get(name) != digest:
            raise ValueError('source/support input absent from accepted independent closure: '+name)
    verify(inputs)
    inputs.update(producers)
    inputs[str(independent)] = sha(independent)
    return cases, inputs


def run(args):
    output = Path(args.out).resolve()
    if output.exists() or not 1 <= args.workers <= 2:
        raise ValueError('fresh output and one or two workers required')
    cases, bindings = load_inputs(args.run, args.independent)
    bindings.update({str(ROOT/name): sha(ROOT/name) for name in NEW_PRODUCERS})
    output.mkdir(parents=True)
    started = time.monotonic()
    snapshots = snapshot_sources(output, bindings)
    write(output/'inputs-frozen.json', dict(policy=POLICY, cases=cases, bindings=bindings,
        producer_snapshots=snapshots,
        source_and_producer_closure_frozen_before_context_collection=True))
    frozen = {**snapshots, str(output/'inputs-frozen.json'): sha(output/'inputs-frozen.json')}
    context = multiprocessing.get_context('spawn')
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=context) as pool:
        items = list(pool.map(collect_case, [(cases[k], output/k) for k in CASE_KEYS]))
    registry = dict(zip(CASE_KEYS, items))
    for item in items:
        frozen[item['path']] = item['sha256']
        frozen[item['geometry_path']] = item['geometry_sha256']
    verify(bindings); verify(frozen)
    marker = output/'all-patterns-frozen.json'
    write(marker, dict(status='all12_source_patterns_and_geometry_frozen_before_contrasts',
        policy=POLICY, cases=registry, files=frozen))
    frozen[str(marker)] = sha(marker)
    print('all12 populations/anchor geometry frozen', sha(marker), flush=True)
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=context) as pool:
        scored = list(pool.map(score_case, [(item, frozen) for item in items]))
    outputs = {}
    for item in scored:
        outputs[item['path']] = item['sha256']
        report = read(item['path'])
        for row in [report['contrasts'], *report['null_evidence'].values()]:
            outputs[str(Path(item['path']).parent/row['path'])] = row['sha256']
    verify(bindings); verify(frozen); verify(outputs)
    write(output/'report.json', dict(status='complete', policy=POLICY,
        cases=dict(zip(CASE_KEYS, scored)), population_cases=registry,
        bindings=bindings, frozen_files=frozen, output_files=outputs,
        all12_patterns_frozen_before_any_contrasts=True, elapsed_seconds=time.monotonic()-started,
        native_candidate_rendered=False, all_bound_files_unchanged=True))
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', default='work/regression/runs/v23-clean-null-prior-v1')
    parser.add_argument('--independent', default='work/regression/v23-diagnostics/independent-v2/report.json')
    parser.add_argument('--out', required=True)
    parser.add_argument('--workers', type=int, default=2)
    return run(parser.parse_args())


if __name__ == '__main__':
    raise SystemExit(main())
