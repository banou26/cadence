"""Original-only availability of certified exterior donors at frozen proposals.

No coefficient, fitted weight, residual RGB, query image or error coordinate
selects a texel. Every frozen raw-profile selected texel is counted, including
proposals assigned zero weight by the native source fit.
"""
import argparse
from pathlib import Path
import time

import cv2
import numpy as np

from probes.probe_v15_multiscene import source_only
from probes.run_regression import ROOT, validate_pack
from probes.v15_scene_pipeline import SceneStream
from probes.validate_screen_noise import array_hash, bind, inside, read, sha, write


RADII = (1, 4, 16)
CARDINAL = np.array([[-1, 0], [1, 0], [0, -1], [0, 1]], np.int64)
PROTOCOL = 'work/regression/source-diagnostics/spatial-donor-availability-v1/PROTOCOL.md'
PRODUCERS = ('probes/census_spatial_donors.py', 'eval/test_spatial_donor_census.py',
    'probes/validate_screen_noise.py', PROTOCOL)
POLICY = dict(schema='original_exterior_cardinal_donor_census_v1', radii=list(RADII),
    cardinal_order=['left', 'right', 'up', 'down'],
    selection='every frozen raw V17 selected texel, regardless of fitted segment weight',
    center='same-art source, on screen and unoccluded',
    donor='on screen, unoccluded, strictly outside whole canonical canvas with outside_known authorization',
    estimated_alpha_or_silhouette_nulls=False, residual_rgb_read=False,
    native_error_or_output_coordinates_read=False, model_fitted=False, model_selection=False,
    source_count=49, workers=1)
PACKET_FIELDS = ('screen_xy', 'source_ids', 'translations', 'variable_ids', 'visible',
    'known_null', 'selected_counts')


def array_equal(left, right, label):
    if array_hash(left) != array_hash(right):
        raise ValueError(label+' differs')


def cardinal_exterior(local_xy, local_shape, radius):
    xy = np.asarray(local_xy)
    if (xy.dtype != np.int64 or xy.ndim != 2 or xy.shape[1] != 2
            or type(radius) is not int or radius not in RADII
            or np.any(xy < 0) or np.any(xy >= [local_shape[1], local_shape[0]])):
        raise ValueError('selected in-canvas int64 coordinates and fixed radius required')
    donors = xy[:, None]+radius*CARDINAL
    outside = np.any((donors < 0) | (donors >= [local_shape[1], local_shape[0]]), axis=-1)
    return donors, outside


def available_donors(local_xy, shift, visibility, local_shape, radius, outside_known):
    donors, exterior = cardinal_exterior(local_xy, local_shape, radius)
    visibility, shift = np.asarray(visibility), np.asarray(shift)
    if (visibility.dtype != bool or visibility.ndim != 2 or shift.dtype != np.int64
            or shift.shape != (2,) or type(outside_known) is not bool):
        raise ValueError('original bool visibility, integer translation and explicit exterior contract required')
    screen = donors+shift
    height, width = visibility.shape
    on_screen = np.all((screen >= 0) & (screen < [width, height]), axis=-1)
    available = np.zeros(exterior.shape, bool)
    rows, directions = np.nonzero(on_screen & exterior & outside_known)
    xy = screen[rows, directions]
    available[rows, directions] = visibility[xy[:, 1], xy[:, 0]]
    return available


def bound_arrays(parent, item, fields, checked):
    path = bind(checked, inside(parent, item['path']), item['sha256'])
    with np.load(path, allow_pickle=False) as source:
        return {name: source[name] for name in fields}


def source_inputs(directory):
    """Read only the frozen source/selection registry, never native reviews."""
    checked = {}
    marker_path = bind(checked, directory/'all-fits-frozen.json')
    marker = read(marker_path)
    design = read(bind(checked, directory/'suite-design.json', marker['suite_design_sha256']))
    validate_pack(marker['cases']); validate_pack(design['cases'])
    if (marker.get('status') != 'complete' or marker.get('all_candidates_fixed_before_any_oracle_scoring') is not True
            or marker['policy'] != design['policy'] or marker['producers'] != design['producers']):
        raise ValueError('complete all12 fixed source/selection design required')
    for name, digest in marker['producers'].items():
        bind(checked, ROOT/name, digest)
        bind(checked, directory/'producers'/name, digest)
    cases = {}
    for key, item in sorted(marker['cases'].items()):
        path = bind(checked, inside(directory, item['fit_path']), item['fit_sha256'])
        meta = read(path)
        base = read(bind(checked, meta['base_fit_path'], meta['base_fit_sha256']))
        proposal_path = bind(checked, meta['proposal_fit_path'], meta['proposal_fit_sha256'])
        proposal = read(proposal_path)
        if (meta.get('key') != key or meta.get('status') != 'frozen_before_any_target_scoring'
                or meta['policy'] != marker['policy'] or base['key'] != key or proposal['key'] != key
                or meta.get('source_only_observation_facade') is not True
                or meta.get('target_artwork_access_by_fitter') is not False):
            raise ValueError('bound source fit identity differs')
        for name in ('source_hashes', 'fixture_kwargs', 'local_shape', 'screen_shape', 'outside_known'):
            if meta[name] != base[name] or meta[name] != proposal[name]:
                raise ValueError('original source/artwork contracts differ')
        if set(meta['source_hashes']) != {str(i) for i in range(49)} or set(meta['outside_known']) != {'a', 'b'}:
            raise ValueError('full49 source and both artwork identities required')
        selected = {}
        for identity in ('a', 'b'):
            selected[identity] = bound_arrays(path.parent, meta['evidence']['selected-'+identity], ['selected'], checked)['selected']
            old = bound_arrays(proposal_path.parent, proposal['files']['profile-result-'+identity], ['selected'], checked)['selected']
            array_equal(selected[identity], old, 'raw proposal selection')
            if selected[identity].dtype != bool or selected[identity].shape != tuple(meta['local_shape']):
                raise ValueError('boolean full-canvas selection required')
        packet_report_path = bind(checked, inside(path.parent, meta['evidence']['source-packet-report']['path']),
            meta['evidence']['source-packet-report']['sha256'])
        packet_report = read(packet_report_path)
        packet = bound_arrays(path.parent, meta['evidence']['source-packet'], PACKET_FIELDS, checked)
        expected_keys = [[identity, int(y), int(x)] for identity in ('a', 'b')
            for y, x in np.argwhere(selected[identity])]
        if packet_report['variable_keys'] != expected_keys:
            raise ValueError('packet source/art variable order differs from all selected texels')
        array_equal(packet['source_ids'], np.arange(49, dtype=np.int64), 'packet source IDs')
        n, k = len(packet['screen_xy']), len(expected_keys)
        if (packet['screen_xy'].dtype != np.int64 or packet['screen_xy'].shape != (n, 2)
                or packet['translations'].dtype != np.int64 or packet['translations'].shape != (49, 2)
                or packet['variable_ids'].dtype != np.int32 or packet['variable_ids'].shape != (n, 49)
                or any(packet[name].dtype != bool or packet[name].shape != (n, 49) for name in ('visible', 'known_null'))
                or packet['selected_counts'].dtype != np.int64 or packet['selected_counts'].shape != (k,)
                or len(packet_report['drawing_ids']) != 49):
            raise ValueError('source-only packet geometry schema differs')
        cases[key] = (meta, expected_keys, packet, packet_report['drawing_ids'])
    return cases, checked


def census_case(facade, meta, keys, packet, drawing_ids):
    stream = SceneStream(facade)
    if (list(stream.source_ids) != list(range(49)) or stream.local_shape != tuple(meta['local_shape'])
            or stream.screen_shape != tuple(meta['screen_shape'])):
        raise ValueError('original source clock or canvas shape changed')
    count = len(keys)
    xy = np.asarray([[key[2], key[1]] for key in keys], np.int64).reshape(count, 2)
    owners = np.asarray([0 if key[0] == 'a' else 1 for key in keys], np.uint8)
    states = np.zeros((count, 49), np.uint8)
    masks = np.zeros((count, 49, 3), np.uint8)
    geometry_masks = np.zeros((count, 3), np.uint8)
    bit_weights = np.array([1, 2, 4, 8], np.uint8)
    for j, radius in enumerate(RADII):
        _, exterior = cardinal_exterior(xy, stream.local_shape, radius)
        geometry_masks[:, j] = np.sum(exterior*bit_weights, axis=-1, dtype=np.uint8)
    height, width = stream.screen_shape
    packet_xy = packet['screen_xy']
    if np.any(packet_xy < 0) or np.any(packet_xy >= [width, height]):
        raise ValueError('packet screen coordinate outside original screen')
    flat = packet_xy[:, 1]*width+packet_xy[:, 0]
    if len(np.unique(flat)) != len(flat):
        raise ValueError('packet contains duplicate screen rows')
    lookup = np.full(height*width, -1, np.int32)
    lookup[flat] = np.arange(len(flat), dtype=np.int32)
    for observation in stream():
        source_id = observation.source_id
        if (stream.expected[source_id] != meta['source_hashes'][str(source_id)]
                or observation.drawing_id != drawing_ids[source_id]):
            raise ValueError('original source fingerprint or artwork identity changed')
        shift = observation.local_to_screen[:2, 2].astype(np.int64)
        array_equal(shift, packet['translations'][source_id], 'original translation')
        ids = np.flatnonzero(owners == (0 if observation.drawing_id == 'a' else 1))
        screen_xy = xy[ids]+shift
        on_screen = np.all((screen_xy >= 0) & (screen_xy < [width, height]), axis=-1)
        states[ids, source_id] = 1
        on_ids = ids[on_screen]
        screen_xy = screen_xy[on_screen]
        visible = observation.unoccluded[screen_xy[:, 1], screen_xy[:, 0]]
        states[on_ids, source_id] = 2
        visible_ids, visible_xy = on_ids[visible], screen_xy[visible]
        states[visible_ids, source_id] = 3
        expected_ids = np.full(len(packet_xy), -1, np.int32)
        rows = lookup[visible_xy[:, 1]*width+visible_xy[:, 0]]
        if np.any(rows < 0):
            raise ValueError('frozen packet omitted a selected visible original occurrence')
        expected_ids[rows] = visible_ids
        array_equal(expected_ids, packet['variable_ids'][:, source_id], 'selected source occurrence identity')
        local_packet = packet_xy-shift
        exterior = np.any((local_packet < 0) | (local_packet >= [stream.local_shape[1], stream.local_shape[0]]), axis=-1)
        unoccluded = observation.unoccluded[packet_xy[:, 1], packet_xy[:, 0]]
        outside = meta['outside_known'][observation.drawing_id]
        array_equal(unoccluded & (~exterior | outside), packet['visible'][:, source_id], 'packet original visibility')
        array_equal(unoccluded & exterior & outside, packet['known_null'][:, source_id], 'packet exterior-null certification')
        for j, radius in enumerate(RADII):
            available = available_donors(xy[visible_ids], shift, observation.unoccluded,
                stream.local_shape, radius, outside)
            masks[visible_ids, source_id, j] = np.sum(available*bit_weights, axis=-1, dtype=np.uint8)
    counts = (states == 3).sum(1, dtype=np.int64)
    array_equal(counts, packet['selected_counts'], 'complete selected source occurrence counts')
    cardinal_counts = np.array([i.bit_count() for i in range(16)], np.uint8)
    donor_counts, geometric_counts = cardinal_counts[masks], cardinal_counts[geometry_masks]
    summaries = {}
    for identity, label in ((None, 'all'), (0, 'a'), (1, 'b')):
        use = np.ones(count, bool) if identity is None else owners == identity
        selected_states, selected_counts = states[use], donor_counts[use]
        eligible = selected_states == 3
        radii = {}
        for j, radius in enumerate(RADII):
            available = selected_counts[:, :, j]
            unique_maximum = np.where(eligible, available, 0).max(1) if use.any() else np.empty(0, np.uint8)
            radii[str(radius)] = dict(
                geometric_exterior_cardinal_histogram=np.bincount(geometric_counts[use, j], minlength=5).tolist(),
                visible_source_donor_count_histogram=np.bincount(available[eligible], minlength=5).tolist(),
                unique_texel_max_donor_count_histogram=np.bincount(unique_maximum, minlength=5).tolist(),
                unique_texels_ever_with_any_donor=int((unique_maximum > 0).sum()),
                total_eligible_donor_source_occurrences=int(available[eligible].sum()))
        summaries[label] = dict(selected_texels=int(use.sum()),
            unique_texels_ever_visible=int(eligible.any(1).sum()),
            visible_source_occurrences=int(eligible.sum()), offscreen_same_art_occurrences=int((selected_states == 1).sum()),
            occluded_same_art_occurrences=int((selected_states == 2).sum()), radii=radii)
    return dict(canonical_xy=xy, drawing_index=owners, source_ids=np.arange(49, dtype=np.int64),
        center_state=states, donor_bitmasks=masks, geometric_exterior_bitmasks=geometry_masks,
        visible_counts=counts), summaries


def run(args):
    from eval.regression_fixture import make_regression_case

    start = time.monotonic()
    directory, out = args.run.resolve(), args.out.resolve()
    if out.exists():
        raise ValueError('fresh source-only census directory required')
    cv2.setNumThreads(1)
    cases, checked = source_inputs(directory)
    producers = {name: sha(bind(checked, ROOT/name)) for name in PRODUCERS}
    out.mkdir(parents=True)
    write(out/'census-frozen.json', dict(policy=POLICY, producers=producers, input_bindings=checked,
        all_twelve_original_selections_bound_before_any_count=True, native_run=str(directory)))
    freeze_hash = sha(out/'census-frozen.json')
    reports = {}
    for key, (meta, keys, packet, drawings) in sorted(cases.items()):
        facade = source_only(make_regression_case(**meta['fixture_kwargs']))
        arrays, summaries = census_case(facade, meta, keys, packet, drawings)
        target = out/key; target.mkdir()
        archive = target/'availability.npz'; np.savez_compressed(archive, **arrays)
        report = dict(status='complete', case=key, source_hashes=meta['source_hashes'],
            local_shape=meta['local_shape'], screen_shape=meta['screen_shape'], outside_known=meta['outside_known'],
            variable_keys=keys, drawing_ids=drawings, summaries=summaries,
            source_packet_identity_visibility_null_and_counts_replayed_exactly=True,
            center_state_codes={'0': 'different_art', '1': 'offscreen', '2': 'foreground_occluded', '3': 'visible'},
            donor_bit_order=POLICY['cardinal_order'], policy=POLICY,
            files={'availability.npz': sha(archive)})
        write(target/'report.json', report)
        reports[key] = dict(path=key+'/report.json', sha256=sha(target/'report.json'))
        print(key+': source-only donor census complete', flush=True)
    for path, digest in checked.items():
        if sha(path) != digest:
            raise ValueError('frozen original census input or producer changed')
    outputs = {}
    totals = {str(radius): dict(geometric_exterior_cardinal_histogram=[0]*5,
        visible_source_donor_count_histogram=[0]*5, unique_texel_max_donor_count_histogram=[0]*5,
        unique_texels_ever_with_any_donor=0, total_eligible_donor_source_occurrences=0) for radius in RADII}
    selected = occurrences = 0
    for key, item in reports.items():
        report_path = bind(outputs, inside(out, item['path']), item['sha256'])
        report = read(report_path)
        if report['case'] != key or report['status'] != 'complete' or set(report['files']) != {'availability.npz'}:
            raise ValueError('census case/output registry differs')
        bind(outputs, report_path.parent/'availability.npz', report['files']['availability.npz'])
        summary = report['summaries']['all']
        selected += summary['selected_texels']; occurrences += summary['visible_source_occurrences']
        for radius, values in totals.items():
            for field, old in values.items():
                value = summary['radii'][radius][field]
                values[field] = [a+b for a, b in zip(old, value)] if isinstance(old, list) else old+value
    if sha(out/'census-frozen.json') != freeze_hash:
        raise ValueError('prospective donor-count policy changed')
    write(out/'report.json', dict(status='complete', cases=reports, policy=POLICY, radii=totals,
        selected_texels=selected, visible_source_occurrences=occurrences,
        original_sources_replayed=49*len(reports), frozen_inputs_sha256=freeze_hash,
        inputs_and_producers_rechecked=True, output_bindings=outputs,
        estimator_or_native_output_modified=False, elapsed_seconds=time.monotonic()-start))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    run(parser.parse_args())
