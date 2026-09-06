"""Fresh source-only v14 null controls for an arbitrary supplied-context shot.

Policies and numerical kernels are imported unchanged. This module replaces
only the old experiment-directory plumbing; it never accepts target artwork.
"""
from collections import OrderedDict
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from cadence.null_domain_graph import fit_null_domain_graph
from cadence.null_profile_envelope import NullEnvelopeConfig, fit_null_envelopes
from cadence.occupancy_graph import OccupancyConfig
from probes.probe_hd_occupancy_graph import write_json
from probes.probe_v13_trajectory_classes import selected_samples, trajectory_key
from probes.probe_v12_native_null_transport import prepare_probe, SETTINGS as PATH_SETTINGS
from probes.probe_v13_selected_null_transport import extract_samples
from probes.probe_v13_null_profile import physical_profiles
from probes.probe_v8_full_input_covariance import _hash_file


FIELDS = ('premultiplied', 'alpha', 'supported', 'observation_count', 'information_ratio')
SETTINGS = dict(minimum_views=12, maximum_null_gain_over_energy=2.,
    paths=dict(PATH_SETTINGS), envelope=asdict(NullEnvelopeConfig()),
    group1_tunes_cap=False, candidate_selection='unchanged v13 source-only census',
    class_members_share_backgrounds=False, physical_optimizer='unchanged v14',
    graph_policy='unchanged v14 two-cut null-only emission')


def drawing_arrays(drawing):
    return {name: getattr(drawing, name) for name in FIELDS}


def class_members(rows, count, identity, patterns):
    """Group only complete source/donor/path identities, not nearby pixels."""
    grouped = OrderedDict()
    for index, entries in enumerate(rows):
        if len(entries) != int(count[index]):
            raise ValueError('original observed count differs from class source coverage')
        key = trajectory_key(identity, [r[0] for r in entries],
            np.asarray([r[3:5] for r in entries], dtype=np.int64),
            [patterns[r[1]] for r in entries], [r[2] for r in entries])
        grouped.setdefault(key, []).append(index)
    return grouped


def collect_classes(fit):
    """Archive covered equations separately from complete exterior-null paths."""
    case, temporal = fit.case, fit.temporal
    source_ids = list(temporal.report['source_ids'])
    if list(case.source_ids) != source_ids or len(source_ids) > 63:
        raise ValueError('complete chronological scene sources, at most 63, required')
    indices = {sid: i for i, sid in enumerate(source_ids)}
    patterns = {int(row['pattern_id']): tuple(row['known_source_ids'])
                for row in temporal.report['patterns']}
    lookup = np.zeros(max(patterns)+1, np.uint64)
    for pid, donors in patterns.items():
        lookup[pid] = sum(1 << indices[sid] for sid in donors)
    known_bits = np.zeros(case.screen_shape, np.uint64)
    samples, sources = {}, {}
    for identity in case.drawing_ids:
        drawing = fit.current_color[identity]
        sample = selected_samples(drawing_arrays(drawing), fit.diagnostics_complexity[identity])
        yy, xx = np.nonzero(sample['mask'])
        size = (len(xx), len(source_ids), 3)
        samples[identity] = dict(sample, x=xx, y=yy, rows=[[] for _ in xx],
            backgrounds=np.zeros(size), original=np.zeros(size), corrected=np.zeros(size))
    for obs in fit.original():
        matrix = obs.local_to_screen
        if (not np.array_equal(matrix[:2, :2], np.eye(2)) or
                not np.array_equal(matrix[:2, 2], np.rint(matrix[:2, 2]))):
            raise ValueError('exact integer translations required by fixed null policy')
        dx, dy = matrix[:2, 2].astype(int)
        height, width = obs.image.shape[:2]
        t = indices[obs.source_id]
        covered = np.zeros((height, width), bool)
        x0, x1 = max(0, dx), min(width, dx+case.local_shape[1])
        y0, y1 = max(0, dy), min(height, dy+case.local_shape[0])
        if x0 < x1 and y0 < y1:
            covered[y0:y1, x0:x1] = True
        known_bits[obs.unoccluded & ~covered] |= np.uint64(1 << t)
        sources[obs.source_id] = dict(identity=obs.drawing_id,
            translation=np.array([dx, dy]), visible=obs.unoccluded.copy(), probe_backgrounds={})
        sample = samples[obs.drawing_id]
        sx, sy = sample['x']+dx, sample['y']+dy
        at = np.flatnonzero((sx >= 0) & (sx < width) & (sy >= 0) & (sy < height))
        at = at[obs.unoccluded[sy[at], sx[at]]]
        pids = temporal.pattern_ids[sy[at], sx[at]]
        available = temporal.available_by_pattern[pids, t]
        for member, pid, applied in zip(at, pids, available, strict=True):
            sample['rows'][member].append((obs.source_id, int(pid), bool(applied), int(dx), int(dy)))
        sample['backgrounds'][at, t] = obs.background[sy[at], sx[at]]
        sample['original'][at, t] = obs.image[sy[at], sx[at]]
        sample['corrected'][at, t] = sample['original'][at, t]-temporal.predictions[t, sy[at], sx[at]].astype(float)
    classes = []
    for identity, sample in samples.items():
        for sid, source in sources.items():
            if source['identity'] != identity:
                continue
            dx, dy = source['translation']
            sx, sy = sample['x']+dx, sample['y']+dy
            height, width = source['visible'].shape
            at = np.flatnonzero((sx >= 0) & (sx < width) & (sy >= 0) & (sy < height))
            at = at[source['visible'][sy[at], sx[at]]]
            pids = temporal.pattern_ids[sy[at], sx[at]]
            if not np.array_equal(known_bits[sy[at], sx[at]], lookup[pids]):
                raise ValueError('conditioner donor patterns differ from source-only geometry')
        counts = fit.current_color[identity].observation_count[sample['y'], sample['x']]
        for key, members in class_members(sample['rows'], counts, identity, patterns).items():
            first = members[0]
            point = (int(sample['x'][first]), int(sample['y'][first]))
            ids = [r[0] for r in key[1]]
            columns = [indices[sid] for sid in ids]
            for sid, t in zip(ids, columns, strict=True):
                sources[sid]['probe_backgrounds'][point] = sample['backgrounds'][first, t]
            at = np.asarray(members)
            classes.append(dict(identity=identity, key=key, point=point, source_ids=ids,
                xy=np.stack((sample['x'][at], sample['y'][at]), -1),
                backgrounds=sample['backgrounds'][at][:, columns],
                original=sample['original'][at][:, columns],
                corrected=sample['corrected'][at][:, columns]))
    return samples, sources, classes


def replay_query_costs(images, backgrounds, precision, diagnostic, xy):
    maximum = 0.
    for image, background, (x, y) in zip(images, backgrounds, xy, strict=True):
        actual = physical_profiles(image[None], background, precision)
        expected = [diagnostic['endpoint_sse'][y, x, 0], diagnostic['continuous_sse'][y, x]]
        values = [actual['transparent_cost'][0], actual['continuous_cost'][0]]
        error = np.abs(np.asarray(values)-expected)
        if np.any(error > 1e-8*np.maximum(1, np.abs(expected))):
            raise ValueError('fresh member source equation does not reproduce original objective')
        maximum = max(maximum, float(error.max()))
    return maximum


def apply_null_stage(fit, out, *, progress=None):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    write_json(out/'design-frozen.json', dict(settings=SETTINGS,
        source_hashes=fit.source_hashes, target_artwork_access=False,
        current_drawings='fresh per-scene endpoint-preserving color stage'))
    if all(not np.any(result.stats['noise_energy_sum']) for result in fit.baseline_complexity.values()):
        report = dict(status='unchanged_zero_noise_bypass', changed_pixels=0, classes=0,
            source_hashes=fit.source_hashes, target_artwork_access=False)
        write_json(out/'report.json', report)
        return fit.current_color, fit.diagnostics_color, report
    samples, sources, classes = collect_classes(fit)
    temporal = SimpleNamespace(**{name: getattr(fit.temporal, name) for name in
        ('report', 'covariance', 'mean', 'pattern_ids', 'available_by_pattern',
         'energy_by_pattern', 'predictions')},
        sources={sid: (t, fit.source_hashes[sid]) for t, sid in enumerate(fit.temporal.report['source_ids'])})
    inputs = SimpleNamespace(case=fit.case, temporal=temporal,
        baseline={k: v.drawing for k, v in fit.baseline_complexity.items()}, original=fit.original)
    controls, records = {}, {}
    for cid, item in enumerate(classes):
        control, record = prepare_probe(item['identity'], item['point'], sources, inputs)
        if control is None or record['source_ids'] != item['source_ids']:
            raise ValueError('fresh class representative fails fixed null-control coverage')
        if not np.array_equal(control['backgrounds'], item['backgrounds'][0]):
            raise ValueError('representative and member background designs differ')
        controls[cid], records[cid] = control, record
    write_json(out/'classes-frozen.json', dict(records={str(i): dict(records[i],
        members=len(item['xy']), member_xy=item['xy'].tolist(), trajectory_key=item['key'])
        for i, item in enumerate(classes)}, source_only=True))
    extract_samples(inputs, sources, controls)
    maps = {identity: dict(caps=np.zeros(fit.case.local_shape), available=np.zeros(fit.case.local_shape, bool))
            for identity in fit.case.drawing_ids}
    profile_records, files = {}, {}
    for cid, item in enumerate(classes):
        control, identity = controls[cid], item['identity']
        precision = fit.baseline_complexity[identity].stats['precision']
        discrepancy = replay_query_costs(item['corrected'], item['backgrounds'], precision,
                                        fit.diagnostics_complexity[identity], item['xy'])
        member_caps, profile_parts = [], []
        limit = NullEnvelopeConfig().maximum_members
        for start in range(0, len(item['xy']), limit):
            if not len(control['group']):
                profile_parts.append(dict(status='insufficient_profile_control_groups', group_counts=[0, 0],
                    minimum_group_paths=NullEnvelopeConfig().minimum_group_paths, opacity_decision=None))
                continue
            envelope, record = fit_null_envelopes(item['backgrounds'][start:start+limit],
                control['corrected'], control['group'], precision)
            profile_parts.append(record)
            if envelope is not None:
                member_caps.append(envelope)
        payload = dict(member_canonical_xy=item['xy'], source_ids=np.asarray(item['source_ids']),
            member_backgrounds=item['backgrounds'], member_original_images=item['original'],
            member_corrected_images=item['corrected'], screen_paths_xy=control['paths'],
            groups=control['group'], raw=control['raw'], corrected=control['corrected'], precision=precision)
        if member_caps:
            for name in member_caps[0]:
                payload[name] = np.concatenate([part[name] for part in member_caps])
            x, y = item['xy'].T
            maps[identity]['caps'][y, x] = payload['caps']
            maps[identity]['available'][y, x] = True
        filename = out/('class-%04d.npz' % cid)
        np.savez_compressed(filename, **payload)
        files[filename.name] = _hash_file(filename)
        profile_records[str(cid)] = dict(identity=identity, members=len(item['xy']),
            source_ids=item['source_ids'], eligible=bool(member_caps), profiles=profile_parts,
            maximum_query_cost_discrepancy=discrepancy)
        if progress:
            progress(dict(stage='null_profiles', class_id=cid, classes=len(classes),
                members=len(item['xy']), eligible=bool(member_caps)))
    drawings, diagnostics, graph_reports = {}, {}, {}
    for identity in fit.case.drawing_ids:
        result = fit_null_domain_graph(fit.current_color[identity], fit.diagnostics_color[identity]['state'],
            fit.diagnostics_complexity[identity], maps[identity]['caps'], maps[identity]['available'],
            samples[identity]['mask'], config=OccupancyConfig())
        drawings[identity] = result.drawing
        diagnostics[identity] = dict(fit.diagnostics_color[identity],
            **{'null_domain_'+key: value for key, value in result.diagnostics.items()})
        diagnostics[identity]['state'] = result.state
        graph_reports[identity] = result.report
    report = dict(status='complete', classes=len(classes), profiles=profile_records, files=files,
        graph=graph_reports, changed_pixels=sum(row['changed_pixels'] for row in graph_reports.values()),
        source_hashes=fit.source_hashes, target_artwork_access=False, settings=SETTINGS)
    write_json(out/'report.json', report)
    return drawings, diagnostics, report
