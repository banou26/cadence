"""Observed translation cohorts from cached descriptor identities, not layers.

No semantic labels, images, oracle anchors, velocity priors or time-gap fills
enter this module. Stationary descriptor tracks can follow grain or artwork.
"""
from collections import defaultdict
from dataclasses import asdict, dataclass
from itertools import combinations

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import lsmr

from cadence.camera import _errors
from cadence.material_identity_graph import MaterialIdentityGraph, registration_digest
from cadence.proposal_pool_replay import canonical_digest


@dataclass(frozen=True)
class TranslationTrackConfig:
    minimum_shared_observations: int = 2
    minimum_track_observations: int = 3
    minimum_anchor_witnesses: int = 8
    minimum_occupied_cells: int = 2
    cell_size: float = 24.
    minimum_span: float = 8.
    relative_displacement_tolerance: float = 1.5
    fit_residual_tolerance: float = 1.5
    localization_scale: float = .5
    maximum_evaluations: int = 100

    def __post_init__(self):
        for name in ('minimum_shared_observations', 'minimum_track_observations', 'minimum_anchor_witnesses',
                     'minimum_occupied_cells', 'maximum_evaluations'):
            value = getattr(self, name)
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 2:
                raise ValueError('integer evidence counts at least two required')
            object.__setattr__(self, name, int(value))
        for name in ('cell_size', 'minimum_span', 'relative_displacement_tolerance',
                     'fit_residual_tolerance', 'localization_scale'):
            value = getattr(self, name)
            if isinstance(value, (bool, np.bool_)) or not np.isscalar(value) or not np.isfinite(value) or value <= 0:
                raise ValueError('positive finite geometric scales required')
            object.__setattr__(self, name, float(value))


def _coverage(points, config):
    points = np.asarray(points, float).reshape(-1, 2)
    cells = len(set(map(tuple, np.floor(points / config.cell_size).astype(int))))
    span = np.ptp(points, axis=0) if len(points) else np.zeros(2)
    return dict(witnesses=len(points), occupied_cells=cells, span_xy=span.tolist(),
        supported=bool(len(points) >= config.minimum_anchor_witnesses
                       and cells >= config.minimum_occupied_cells and min(span) >= config.minimum_span))


def compare_tracklets(first, second, *, config=None):
    """Relative offsets must be compatible at every shared observed time."""
    config = TranslationTrackConfig() if config is None else config
    a = {row['observation']: np.asarray(row['xy'], float) for row in first['observations']}
    b = {row['observation']: np.asarray(row['xy'], float) for row in second['observations']}
    common = sorted(a.keys() & b.keys())
    if len(common) < config.minimum_shared_observations:
        return dict(status='insufficient_shared_observations', shared_observations=common,
                    maximum_relative_displacement_change=None, compatible=False)
    offsets = np.asarray([a[t] - b[t] for t in common])
    # All-pairs diameter, not a median that could hide one incompatible turn.
    difference = np.linalg.norm(offsets[:, None, :] - offsets[None, :, :], axis=2)
    maximum = float(difference.max())
    compatible = maximum <= config.relative_displacement_tolerance
    return dict(status='compatible_observed_translation' if compatible else 'incompatible_relative_displacements',
        shared_observations=common, maximum_relative_displacement_change=maximum,
        compatible=compatible, unshared_intervals_validated=False)


def fit_translation_cohort(tracklets, frame_indices, *, config=None):
    """Joint x[k,t]=canonical[k]+translation[t], one explicit observed gauge.

Each cached feature observation enters once, irrespective of how many baseline
links repeat it. The fixed robust-loss scale is not calibrated measurement noise.
"""
    config = TranslationTrackConfig() if config is None else config
    if (not frame_indices or any(isinstance(i, bool) or not isinstance(i, (int, np.integer)) for i in frame_indices)
            or any(b <= a for a, b in zip(frame_indices, frame_indices[1:]))):
        raise ValueError('strictly increasing source frame indices required')
    frame_indices = [int(i) for i in frame_indices]
    if len({t['tracklet_id'] for t in tracklets}) != len(tracklets):
        raise ValueError('distinct feature tracklets required')
    supports = []
    for track in tracklets:
        observations = track['observations']
        support = {r['observation'] for r in observations}
        if (not observations or len(support) != len(observations)
                or any(isinstance(i, bool) or not isinstance(i, (int, np.integer)) or not 0 <= i < len(frame_indices) for i in support)
                or any(np.asarray(r['xy']).shape != (2,) or not np.isfinite(r['xy']).all() for r in observations)):
            raise ValueError('each tracklet requires unique finite observed positions inside the frame range')
        supports.append(support)
    if supports:
        connected = set(supports[0])
        while True:
            extended = connected | set().union(*(s for s in supports if s & connected))
            if extended == connected:
                break
            connected = extended
        if connected != set().union(*supports):
            raise ValueError('disconnected observation components require separate coordinate gauges')
    frames = sorted({r['observation'] for track in tracklets for r in track['observations']})
    if not tracklets or not frames:
        raise ValueError('at least one nonempty tracklet required')
    gauge = frames[0]
    frame_columns = {t: len(tracklets) + i for i, t in enumerate(frames[1:])}
    values, row_indices, columns, coefficients, metadata = [], [], [], [], []
    for k, track in enumerate(tracklets):
        for row in track['observations']:
            index = len(values)
            values.append(row['xy'])
            metadata.append((k, row['observation']))
            row_indices.append(index)
            columns.append(k)
            coefficients.append(1.)
            if row['observation'] != gauge:
                row_indices.append(index)
                columns.append(frame_columns[row['observation']])
                coefficients.append(1.)
    y = np.asarray(values, float)
    design = coo_matrix((coefficients, (row_indices, columns)),
                       shape=(len(y), len(tracklets) + len(frames) - 1)).tocsr()
    solutions, diagnostics = [], []
    for axis in range(2):
        initial = lsmr(design, y[:, axis], atol=1e-12, btol=1e-12)[0]
        fit = least_squares(lambda x: design @ x - y[:, axis], initial,
            jac=lambda x: design.copy(), loss='soft_l1', f_scale=config.localization_scale,
            gtol=1e-8, ftol=None, xtol=None, max_nfev=config.maximum_evaluations,
            tr_options={'atol': 1e-13, 'btol': 1e-13, 'maxiter': 5000})
        solutions.append(fit.x)
        diagnostics.append(dict(status=int(fit.status), evaluations=int(fit.nfev), cost=float(fit.cost),
            optimality=float(fit.optimality), solver_success=bool(fit.success)))
    parameters = np.column_stack(solutions)
    residual = design @ parameters - y
    frame_records = []
    by_frame = defaultdict(list)
    for index, (_, frame) in enumerate(metadata):
        by_frame[frame].append(index)
    for observation, source_frame in enumerate(frame_indices):
        rows = by_frame.get(observation, [])
        if not rows:
            frame_records.append(dict(observation=observation, source_frame_index=source_frame,
                status='unobserved_no_interpolation', translation=None, witnesses=0))
            continue
        coverage = _coverage(y[rows], config)
        errors = np.linalg.norm(residual[rows], axis=1)
        maximum = float(errors.max())
        stationary = all(d['optimality'] <= 1e-6 for d in diagnostics)
        supported = coverage['supported'] and maximum <= config.fit_residual_tolerance and stationary
        position = np.zeros(2) if observation == gauge else parameters[frame_columns[observation]]
        frame_records.append(dict(observation=observation, source_frame_index=source_frame,
            status='observed_translation_anchor' if supported else 'unsupported_observed_fit',
            translation=position.tolist() if supported else None,
            audit_fit_translation=position.tolist(), **{k: v for k, v in coverage.items() if k != 'supported'},
            maximum_position_residual=maximum, median_position_residual=float(np.median(errors)),
            residual_mad_xy=(1.4826 * np.median(np.abs(residual[rows] - np.median(residual[rows], axis=0)), axis=0)).tolist(),
            uncertainty_scope='empirical repeated-material fit scatter; not an independent calibrated confidence interval'))
    translations = [r['translation'] for r in frame_records if r['translation'] is not None]
    span = np.ptp(np.asarray(translations), axis=0).tolist() if translations else [0., 0.]
    return dict(gauge_observation=gauge, gauge_source_frame_index=frame_indices[gauge],
        gauge_translation=[0., 0.], gauge_is_measured_stationarity=False, frame_anchors=frame_records,
        canonical_offsets=parameters[:len(tracklets)].tolist(), tracklet_ids=[t['tracklet_id'] for t in tracklets],
        solver=diagnostics, unique_cached_observations=len(y), supported_translation_span_xy=span,
        observations_weighted_once=True, velocity_regularization=False, missing_frames_filled=False,
        authored_material_status='unknown', stationary_grain_rejected=False,
        source_position_model='observed feature_xy = canonical_feature_xy + translation_at_observation')


def build_translation_tracks(registration, identity_graph, replay_pairs, *, config=None):
    """Use unchanged supported alias representatives and exact cached identities."""
    config = TranslationTrackConfig() if config is None else config
    if not isinstance(identity_graph, MaterialIdentityGraph):
        raise ValueError('an audited MaterialIdentityGraph object is required')
    identity = identity_graph.to_dict()
    if registration_digest(registration) != identity['provenance']['registration_canonical_sha256']:
        raise ValueError('identity graph does not bind this exact registration')
    frames = registration['frame_indices']
    coordinates = [np.asarray(p).reshape(-1, 2) for p in identity['endpoint_feature_coordinates']]
    pairs = registration['pairs']
    if len(replay_pairs) != len(pairs) or sorted(r['pair_index'] for r in replay_pairs) != list(range(len(pairs))):
        raise ValueError('every original pair, including failed replay, must be represented exactly once')
    parent, links, candidate_records = {}, [], []

    def find(key):
        if key not in parent:
            parent[key] = key
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    for record in sorted(replay_pairs, key=lambda r: r['pair_index']):
        pair_index = record['pair_index']
        pair = pairs[pair_index]
        if record['status'] != 'exact_original_reproduction':
            candidate_records.append(dict(pair_index=pair_index, status='unavailable_exact_pool_replay'))
            continue
        replay, overlay = record['replay'], record['overlay']
        if (not replay['original_discovery_exact']
                or replay['original_discovery_sha256'] != canonical_digest(pair['discovery'])):
            raise ValueError('replay does not reproduce the original discovery')
        expanded = replay['expanded_discovery']
        original = pair['discovery']
        for name in ('source_points', 'target_points', 'match_distances'):
            if canonical_digest(expanded[name]) != canonical_digest(original[name]):
                raise ValueError('expanded replay correspondence rows differ from the cached original identities')
        original_count = len(original['hypotheses'])
        if expanded['hypotheses'][:original_count] != original['hypotheses']:
            raise ValueError('expanded replay changed an original retained hypothesis')
        if overlay['original_matrices'] != [h['matrix'] for h in expanded['hypotheses']]:
            raise ValueError('alias overlay matrices are not the frozen replay candidates')
        p = np.asarray(expanded['source_points']).reshape(-1, 2)
        q = np.asarray(expanded['target_points']).reshape(-1, 2)
        source, target = pair['source'], pair['target']
        ids = identity['pairs'][pair_index]
        for family in overlay['families']:
            index = family['representative']
            hypothesis = expanded['hypotheses'][index]
            matrix = np.asarray(hypothesis['matrix'])
            if matrix.shape != (3, 3) or not np.isfinite(matrix).all() or not np.array_equal(matrix[2], [0., 0., 1.]):
                raise ValueError('finite affine homogeneous hypothesis required')
            pure = hypothesis['model'] in ('identity', 'translation') and np.array_equal(matrix[:2, :2], np.eye(2))
            supported = family['representative_geometry_supported']
            candidate = dict(pair_index=pair_index, hypothesis=index, family_members=family['members'],
                original_validated=hypothesis['validated'], alias_status=family['status'],
                matrix=matrix.tolist(), source=source, target=target,
                status='eligible_pure_translation' if supported and pure else
                       'unsupported_alias_representative' if not supported else 'nontranslation_not_approximated',
                link_indices=[])
            candidate_id = len(candidate_records)
            if pure and supported:
                rows = np.flatnonzero(_errors(p, q, matrix) <= expanded['diagnostics']['ransac_threshold'])
                for row in rows:
                    a, b = (source, ids['source_feature_ids'][row]), (target, ids['target_feature_ids'][row])
                    aa, bb = find(a), find(b)
                    if aa != bb:
                        parent[max(aa, bb)] = min(aa, bb)
                    link_id = len(links)
                    links.append(dict(link_id=link_id, candidate_id=candidate_id, pair_index=pair_index,
                        correspondence_row=int(row), source_feature=list(a), target_feature=list(b)))
                    candidate['link_indices'].append(link_id)
            candidate_records.append(candidate)
    components = defaultdict(set)
    for key in parent:
        components[find(key)].add(key)
    component_links = defaultdict(list)
    for link in links:
        component_links[find(tuple(link['source_feature']))].append(link['link_id'])
    tracklets, endpoint_tracklet = [], {}
    for root, members in sorted(components.items()):
        by_frame = defaultdict(list)
        for frame, feature in sorted(members):
            by_frame[frame].append(feature)
        conflicts = {str(frame): features for frame, features in by_frame.items() if len(features) != 1}
        tid = len(tracklets)
        observations = [dict(observation=frame, source_frame_index=frames[frame], feature_id=feature,
                             xy=coordinates[frame][feature].tolist()) for frame, feature in sorted(members)]
        tracklets.append(dict(tracklet_id=tid, observations=observations, link_indices=component_links[root],
            status='conflicting_cached_identities' if conflicts else
                   'insufficient_temporal_observations' if len(by_frame) < config.minimum_track_observations else 'eligible',
            conflicting_observations=conflicts, authored_material_status='unknown'))
        for endpoint in members:
            endpoint_tracklet[endpoint] = tid
    seed_sets = []
    for candidate in candidate_records:
        ids = {endpoint_tracklet[tuple(links[i]['source_feature'])] for i in candidate.get('link_indices', [])}
        candidate['tracklet_ids'] = sorted(ids)
        eligible = {i for i in ids if tracklets[i]['status'] == 'eligible'}
        if eligible:
            seed_sets.append(eligible)
    candidate_relations = set()
    for seed in seed_sets:
        candidate_relations.update(combinations(sorted(seed), 2))
    relations, relation_lookup = [], {}
    for a, b in sorted(candidate_relations):
        relation = dict(first_tracklet=a, second_tracklet=b, **compare_tracklets(tracklets[a], tracklets[b], config=config))
        relations.append(relation)
        relation_lookup[a, b] = relation['compatible']
    eligible = [t['tracklet_id'] for t in tracklets if t['status'] == 'eligible']
    ordered = sorted(eligible, key=lambda i: (-len(tracklets[i]['observations']), i))
    groups = []
    for tid in ordered:
        for group in groups:
            if all(relation_lookup.get(tuple(sorted((tid, other))), False) for other in group):
                group.append(tid)
                break
        else:
            groups.append([tid])
    cohorts = []
    for group in groups:
        selected = [tracklets[i] for i in group]
        record = dict(cohort_id=len(cohorts), tracklet_ids=group, complete_link=True,
            status='insufficient_witness_cohort', authored_material_status='unknown')
        if len(group) >= config.minimum_anchor_witnesses:
            fit = fit_translation_cohort(selected, frames, config=config)
            record.update(status='observed_translation_fit', fit=fit)
        cohorts.append(record)
    return dict(frame_indices=frames, config=asdict(config), candidates=candidate_records, links=links,
        tracklets=tracklets, relations=relations, cohorts=cohorts,
        registration_sha256=registration_digest(registration), identity_provenance=identity['provenance'],
        summary=dict(observations=len(frames), original_pairs=len(pairs), feature_tracklets=len(tracklets),
            conflicted_tracklets=sum(t['status'] == 'conflicting_cached_identities' for t in tracklets),
            eligible_tracklets=len(eligible), examined_comotion_relations=len(relations),
            cohorts=len(cohorts), fitted_cohorts=sum('fit' in c for c in cohorts),
            supported_anchor_count=sum(sum(a['status'] == 'observed_translation_anchor' for a in c['fit']['frame_anchors'])
                                       for c in cohorts if 'fit' in c)),
        limitations=['Translation only: similarity representatives remain recorded and are not approximated.',
            'Whole connected descriptor components with contradictory cached identities are excluded conservatively.',
            'Co-motion cohorts are geometric hypotheses, not semantic masks or proof of shared material.',
            'Complete-link relations require at least two actual shared observations; no transitive bridge-only join.',
            'Unshared times are not an independent pairwise co-motion test; joint-fit residuals are reported.',
            'Gray artwork, correlated grain and repeated patterns can all generate stationary descriptor tracks.',
            'No appearance classifier is applied: authored_material_status always remains unknown.',
            'Disconnected/redrawn/occluded evidence stays incomplete; there is no velocity prior or gap interpolation.'])
