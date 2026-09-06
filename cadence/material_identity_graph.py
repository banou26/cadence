"""Sparse material-identity evidence between retained registration hypotheses.

Equal coordinates are identities only under an explicit, hash-bound cached
feature contract. Hypothesis overlap is not segmentation, and graph connected
components are deliberately not exposed as composited layers or trajectories.
"""
from copy import deepcopy
from collections import Counter
from dataclasses import asdict, dataclass
from itertools import combinations
import hashlib
import json

import numpy as np


IDENTITY_CONTRACT = 'unique feature coordinates cached once per observation; exact serialized equality'


def registration_digest(registration):
    """Bind the complete supplied evidence independently of JSON whitespace."""
    return hashlib.sha256(json.dumps(registration, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode('ascii')).hexdigest()


@dataclass(frozen=True)
class MaterialIdentityConfig:
    minimum_shared_features: int = 8
    minimum_occupied_cells: int = 2
    cell_size: float = 24.
    minimum_span: float = 8.
    minimum_overlap_smaller: float = .25
    alias_overlap_smaller: float = .8
    alias_prediction_tolerance: float = .75

    def __post_init__(self):
        for name in ('minimum_shared_features', 'minimum_occupied_cells'):
            value = getattr(self, name)
            if not isinstance(value, (int, np.integer)) or isinstance(value, (bool, np.bool_)) or value < 1:
                raise ValueError('positive integer witness limits required')
            object.__setattr__(self, name, int(value))
        for name in ('cell_size', 'minimum_span', 'minimum_overlap_smaller',
                     'alias_overlap_smaller', 'alias_prediction_tolerance'):
            value = getattr(self, name)
            if (not isinstance(value, (int, float, np.integer, np.floating))
                    or isinstance(value, (bool, np.bool_)) or not np.isfinite(value) or value <= 0
                    or ('overlap' in name and value > 1)):
                raise ValueError('positive finite spatial limits and overlap fractions in (0,1] required')
            object.__setattr__(self, name, float(value))


def _index(value, limit, name):
    if not isinstance(value, (int, np.integer)) or isinstance(value, (bool, np.bool_)) or not 0 <= value < limit:
        raise ValueError(f'{name} must be an in-range integer')
    return int(value)


def _coordinates(value):
    result = np.asarray(value, np.float64)
    if result.size == 0:
        result = np.empty((0, 2), np.float64)
    if result.ndim != 2 or result.shape[1:] != (2,) or not np.isfinite(result).all():
        raise ValueError('finite matched feature coordinates required')
    return result


def _rows(value, size):
    result = np.asarray(value)
    if result.size == 0:
        return []
    if (result.ndim != 1 or not np.issubdtype(result.dtype, np.integer)
            or (result < 0).any() or (result >= size).any() or len(set(result.tolist())) != len(result)):
        raise ValueError('distinct in-range correspondence row indices required')
    return result.astype(int).tolist()


def _provenance(registration, provenance):
    if not isinstance(provenance, dict) or provenance.get('identity_contract') != IDENTITY_CONTRACT:
        raise ValueError('exact coordinate identity requires an explicit audited cached-feature contract')
    if provenance.get('registration_canonical_sha256') != registration_digest(registration):
        raise ValueError('registration evidence differs from its audited fingerprint')
    for key in ('extractor_sha256', 'source_manifest_sha256', 'registration_file_sha256'):
        value = provenance.get(key, '')
        if not isinstance(value, str) or len(value) != 64 or any(c not in '0123456789abcdef' for c in value):
            raise ValueError('audited extractor, source manifest and input file fingerprints required')
    if not isinstance(provenance.get('audit_note'), str) or not provenance['audit_note'].strip():
        raise ValueError('caller must explain how the cached feature contract was audited')
    return deepcopy(provenance)


class MaterialIdentityGraph:
    """Owned evidence records; serializing never returns mutable internal state."""

    def __init__(self, *, registration, provenance, config, coordinates, pair_records,
                 nodes, joins, aliases, conflicts):
        self._registration = registration
        self.provenance = provenance
        self.config = config
        self.frame_indices = tuple(registration['frame_indices'])
        self._coordinates = coordinates
        self._pairs = pair_records
        self._nodes = nodes
        self._joins = joins
        self._aliases = aliases
        self._conflicts = conflicts
        self._lookup = {(n['pair_index'], n['hypothesis_index']): n for n in nodes}

    def summary(self):
        statuses = {}
        for join in self._joins:
            statuses[join['status']] = statuses.get(join['status'], 0) + 1
        return dict(scope='retained hypothesis identity evidence, not masks, instances, layers or trajectories',
            observations=len(self.frame_indices), pairs=len(self._pairs), hypothesis_nodes=len(self._nodes),
            validated_hypothesis_nodes=sum(n['validated'] for n in self._nodes),
            matched_endpoint_features=sum(len(p) for p in self._coordinates),
            attempted_joins=len(self._joins), join_statuses=statuses,
            alias_relations=len(self._aliases), identity_conflicts=len(self._conflicts),
            observations_without_hypothesis_support=[i for i in range(len(self.frame_indices))
                if not any(i in (n['source'], n['target']) and n['support_rows'] for n in self._nodes)],
            observations_without_matched_features=[i for i, points in enumerate(self._coordinates) if not len(points)],
            connected_components_are_layers=False, transforms_refitted=False, trajectories_produced=False,
            exact_coordinate_identity_only=True, config=asdict(self.config))

    def to_dict(self):
        result = self.summary()
        result.update(provenance=self.provenance, frame_indices=list(self.frame_indices),
            original_feature_counts=deepcopy(self._registration.get('feature_counts')),
            endpoint_feature_coordinates=[p.tolist() for p in self._coordinates],
            feature_id_scope='integer index within one observation; exact coordinate-derived cache witness, not cross-frame identity',
            pairs=self._pairs, nodes=self._nodes, joins=self._joins, aliases=self._aliases,
            conflicts=self._conflicts,
            limitations=[
                'The caller attests audited feature caching; hashes bind that attestation, not semantic truth.',
                'Identical motion can combine unrelated materials in one hypothesis; joins do not merge ownership.',
                'Descriptor matches can be wrong, including cycle-consistent repeated-texture aliases.',
                'Feature identity and geometric validation do not certify unchanged intervening artwork.',
                'Lost witnesses are not replenished; redraw and occlusion can fragment correct material evidence.',
                'Weak aliases retain their original rejection and validation records; none are promoted.'])
        return deepcopy(result)


def _endpoint(node, observation):
    if observation == node['source']:
        return node['source_feature_ids']
    if observation == node['target']:
        return node['target_feature_ids']
    raise ValueError('observation is not a hypothesis endpoint')


def _join(first, second, observation, coordinates, config):
    a, b = set(_endpoint(first, observation)), set(_endpoint(second, observation))
    shared = sorted(a & b)
    points = coordinates[observation][shared]
    occupied = len(set(map(tuple, np.floor(points / config.cell_size).astype(int))))
    spans = np.ptp(points, axis=0) if len(points) else np.zeros(2)
    ratio = len(shared) / max(1, min(len(a), len(b)))
    status = ('no_shared_identity' if not shared else
              'insufficient_identity_support' if (len(shared) < config.minimum_shared_features
                or occupied < config.minimum_occupied_cells or min(spans) < config.minimum_span
                or ratio < config.minimum_overlap_smaller) else
              'supported_identity_join' if first['validated'] and second['validated'] else
              'identity_join_with_unvalidated_candidate')
    return dict(nodes=[first['node_id'], second['node_id']], observation_index=observation,
        shared_feature_ids=shared, shared_features=len(shared), first_features=len(a), second_features=len(b),
        overlap_smaller=ratio, jaccard=len(shared) / max(1, len(a | b)),
        occupied_cells=occupied, span_xy=spans.tolist(), status=status,
        both_candidates_validated=bool(first['validated'] and second['validated']),
        transform_similarity_used_for_identity=False)


def _tracklet_conflicts(nodes, coordinates):
    """Union is used only to expose contradictory associations, never as layers."""
    offsets = np.r_[0, np.cumsum([len(p) for p in coordinates])]
    parent = list(range(int(offsets[-1])))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for node in nodes:
        for a, b in zip(node['source_feature_ids'], node['target_feature_ids']):
            aa, bb = find(int(offsets[node['source']] + a)), find(int(offsets[node['target']] + b))
            if aa != bb:
                parent[max(aa, bb)] = min(aa, bb)
    groups = {}
    for observation, points in enumerate(coordinates):
        for feature in range(len(points)):
            root = find(int(offsets[observation] + feature))
            groups.setdefault(root, {}).setdefault(observation, []).append(feature)
    return [dict(type='contradictory_descriptor_tracklet', component_anchor=root,
                 repeated_observations={str(obs): ids for obs, ids in values.items() if len(ids) > 1},
                 endpoint_members=[dict(observation_index=obs, feature_ids=ids) for obs, ids in values.items()],
                 scope='potential conflict across retained alternatives; no association chosen or removed')
            for root, values in sorted(groups.items()) if any(len(ids) > 1 for ids in values.values())]


def build_material_identity_graph(registration, *, provenance, config=None):
    """Build all endpoint-identity joins without changing the supplied graph.

    ``provenance`` must attest IDENTITY_CONTRACT and bind canonical evidence,
    original JSON bytes, extractor bytes and source manifest with SHA256 values.
    A loader must verify those artifacts; arbitrary coordinate equality is not
    an implicit substitute for cached feature identity.
    """
    settings = MaterialIdentityConfig() if config is None else config
    if not isinstance(registration, dict) or not isinstance(settings, MaterialIdentityConfig):
        raise ValueError('serialized registration evidence and valid identity configuration required')
    evidence = deepcopy(registration)
    bound_provenance = _provenance(evidence, provenance)
    frames = evidence.get('frame_indices', [])
    if (not isinstance(frames, list) or not frames
            or any(not isinstance(v, int) or isinstance(v, bool) or v < 0 for v in frames)
            or any(b <= a for a, b in zip(frames, frames[1:]))):
        raise ValueError('strictly increasing source frame indices required')
    pairs = evidence.get('pairs')
    if not isinstance(pairs, list):
        raise ValueError('complete pair evidence required')
    point_sets, prepared = [set() for _ in frames], []
    for pair in pairs:
        source = _index(pair['source'], len(frames), 'source observation')
        target = _index(pair['target'], len(frames), 'target observation')
        if source == target:
            raise ValueError('a registration pair must connect distinct observations')
        discovery = pair['discovery']
        p, q = _coordinates(discovery['source_points']), _coordinates(discovery['target_points'])
        if p.shape != q.shape:
            raise ValueError('paired correspondence arrays must match')
        point_sets[source].update(map(tuple, p))
        point_sets[target].update(map(tuple, q))
        prepared.append((source, target, p, q))
    coordinates = [np.asarray(sorted(points), np.float64).reshape(-1, 2) for points in point_sets]
    identifiers = [{tuple(point): i for i, point in enumerate(points)} for points in coordinates]
    records, nodes, conflicts = [], [], []
    for pair_index, (pair, (source, target, p, q)) in enumerate(zip(pairs, prepared)):
        ids = ([identifiers[source][tuple(point)] for point in p],
               [identifiers[target][tuple(point)] for point in q])
        discovery = pair['discovery']
        metadata = deepcopy(pair)
        metadata.pop('discovery')
        records.append(dict(pair_index=pair_index, original_selection=metadata,
            source_feature_ids=ids[0], target_feature_ids=ids[1],
            match_distances=deepcopy(discovery.get('match_distances', [])),
            discovery_status=discovery.get('status'), discovery_diagnostics=deepcopy(discovery.get('diagnostics', {})),
            unassigned_rows=_rows(discovery.get('unassigned_indices', []), len(p))))
        for hypothesis_index, hypothesis in enumerate(discovery['hypotheses']):
            support = _rows(hypothesis['support_indices'], len(p))
            training = _rows(hypothesis['training_indices'], len(p))
            validation = _rows(hypothesis['validation_indices'], len(p))
            matrix = np.asarray(hypothesis['matrix'], np.float64)
            if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
                raise ValueError('finite retained hypothesis matrices required')
            if not isinstance(hypothesis['validated'], bool):
                raise ValueError('explicit original hypothesis validation required')
            node = dict(node_id=len(nodes), pair_index=pair_index, hypothesis_index=hypothesis_index,
                source=source, target=target, source_frame_index=frames[source], target_frame_index=frames[target],
                matrix_direction='source observation -> target observation',
                validated=hypothesis['validated'], original_pair_status=pair.get('status'),
                originally_selected=pair.get('selected', -1) == hypothesis_index,
                support_rows=support, training_rows=training, validation_rows=validation,
                source_feature_ids=[ids[0][row] for row in support],
                target_feature_ids=[ids[1][row] for row in support],
                original_hypothesis=deepcopy(hypothesis), native_artwork_fidelity='not assessed by this graph')
            for observation in (source, target):
                endpoint = _endpoint(node, observation)
                repeated = sorted(i for i, count in Counter(endpoint).items() if count > 1)
                if repeated:
                    conflicts.append(dict(type='non_bijective_hypothesis_correspondences', node_id=node['node_id'],
                        observation_index=observation, repeated_feature_ids=repeated))
            nodes.append(node)
    joins, aliases = [], []
    for observation in range(len(frames)):
        incident = [node for node in nodes if observation in (node['source'], node['target'])]
        for first, second in combinations(incident, 2):
            if first['pair_index'] != second['pair_index']:
                join = _join(first, second, observation, coordinates, settings)
                join['source_frame_index'] = frames[observation]
                joins.append(join)
    for pair_index in range(len(pairs)):
        for first, second in combinations([n for n in nodes if n['pair_index'] == pair_index], 2):
            common = sorted(set(first['support_rows']) & set(second['support_rows']))
            ratio = len(common) / max(1, min(len(first['support_rows']), len(second['support_rows'])))
            if len(common) < settings.minimum_shared_features or ratio < settings.alias_overlap_smaller:
                continue
            points = prepared[pair_index][2][common]
            a = np.asarray(first['original_hypothesis']['matrix'])
            b = np.asarray(second['original_hypothesis']['matrix'])
            residual = np.linalg.norm(points @ (a[:2, :2] - b[:2, :2]).T + a[:2, 2] - b[:2, 2], axis=1)
            if np.percentile(residual, 90) <= settings.alias_prediction_tolerance:
                aliases.append(dict(nodes=[first['node_id'], second['node_id']], shared_correspondence_rows=common,
                    overlap_smaller=ratio, prediction_p90=float(np.percentile(residual, 90)),
                    validated_flags=[first['validated'], second['validated']],
                    status='overlapping geometric aliases; original validation unchanged', merged=False))
    conflicts.extend(_tracklet_conflicts(nodes, coordinates))
    return MaterialIdentityGraph(registration=evidence, provenance=bound_provenance, config=settings,
        coordinates=coordinates, pair_records=records, nodes=nodes, joins=joins, aliases=aliases, conflicts=conflicts)


def trace_witnesses(graph, oriented_hypothesis_path, *, starting_feature_ids=None):
    """Carry actual feature matches, never replace missing witnesses at a join.

    Each step is ``(pair_index, hypothesis_index, from_observation_index)``.
    Revisiting an observation with another feature identity is a conflict.
    Non-bijective mappings are recorded and refused, not resolved by row order.
    This is an evidence trace through caller-chosen alternatives, not selection.
    """
    path = list(oriented_hypothesis_path)
    if not isinstance(graph, MaterialIdentityGraph) or not path:
        raise ValueError('identity graph and a nonempty oriented hypothesis path required')
    resolved, previous = [], None
    for pair, hypothesis, source in path:
        pair = _index(pair, len(graph._pairs), 'path pair')
        hypothesis = _index(hypothesis, len(graph._registration['pairs'][pair]['discovery']['hypotheses']), 'path hypothesis')
        if (pair, hypothesis) not in graph._lookup:
            raise ValueError('path references an unavailable retained hypothesis')
        node = graph._lookup[pair, hypothesis]
        source = _index(source, len(graph.frame_indices), 'path source observation')
        if source not in (node['source'], node['target']) or (previous is not None and previous != source):
            raise ValueError('oriented path is not endpoint-contiguous')
        target = node['target'] if source == node['source'] else node['source']
        resolved.append((node, source, target))
        previous = target
    first_node, initial_observation, _ = resolved[0]
    available = set(_endpoint(first_node, initial_observation))
    selected = sorted(available) if starting_feature_ids is None else list(starting_feature_ids)
    selected = [_index(feature, len(graph._coordinates[initial_observation]), 'starting feature')
                for feature in selected]
    if len(set(selected)) != len(selected) or any(i not in available for i in selected):
        raise ValueError('starting witnesses must be distinct identities in the first hypothesis endpoint')
    active = {i: dict(current=i, visited={initial_observation: i}, history=[[initial_observation, i]]) for i in selected}
    steps, lost, conflicts = [], [], []
    for node, source, target in resolved:
        forward, reverse = {}, {}
        for a, b in zip(_endpoint(node, source), _endpoint(node, target)):
            forward.setdefault(a, set()).add(b)
            reverse.setdefault(b, set()).add(a)
        next_active = {}
        for origin, witness in sorted(active.items()):
            feature = witness['current']
            options = forward.get(feature, set())
            reason = None
            if not options:
                reason = 'witness_absent_at_join'
            elif len(options) != 1 or len(reverse[next(iter(options))]) != 1:
                reason = 'non_bijective_correspondence'
            else:
                destination = next(iter(options))
                if target in witness['visited'] and witness['visited'][target] != destination:
                    reason = 'contradictory_identity_on_observation_revisit'
            if reason:
                record = dict(origin_feature_id=origin, node_id=node['node_id'], source_observation=source,
                              source_feature_id=feature, target_observation=target, reason=reason,
                              candidate_target_feature_ids=sorted(options))
                lost.append(record)
                if reason != 'witness_absent_at_join':
                    conflicts.append(record)
                continue
            next_active[origin] = dict(current=destination, visited=dict(witness['visited']),
                                      history=witness['history'] + [[target, destination]])
            next_active[origin]['visited'][target] = destination
        active = next_active
        steps.append(dict(node_id=node['node_id'], pair_index=node['pair_index'], hypothesis_index=node['hypothesis_index'],
            source_observation=source, target_observation=target, validated=node['validated'],
            surviving_witnesses=len(active), carried_feature_ids=sorted(w['current'] for w in active.values())))
    return dict(initial_observation=initial_observation, initial_witnesses=len(selected),
        surviving_witnesses=len(active), steps=steps, lost_witnesses=lost, conflicts=conflicts,
        witnesses=[dict(origin_feature_id=origin, history=witness['history']) for origin, witness in sorted(active.items())],
        all_candidates_validated=all(node['validated'] for node, _, _ in resolved),
        status=('identity_conflict' if conflicts else 'no_carried_identity' if not active else 'carried_feature_evidence'),
        witnesses_replenished=False, establishes_layer_identity=False)


def audit_identity_cycles(graph, *, selections_by_edge=None, cycle_edge_indices=None):
    """Audit original geometric cycles; closure never selects identity evidence."""
    selections = {} if selections_by_edge is None else selections_by_edge
    selected_cycles = None if cycle_edge_indices is None else set(cycle_edge_indices)
    results = []
    for cycle in graph._registration.get('cycles', []):
        edge = cycle['edge_index']
        if selected_cycles is not None and edge not in selected_cycles:
            continue
        direct = graph._registration['pairs'][edge]
        direct_h = selections.get(edge, direct['selected'])
        path = [(edge, direct_h, direct['target'])]
        observation = direct['source']
        for index in cycle['path_edge_indices']:
            pair = graph._registration['pairs'][index]
            path.append((index, selections.get(index, pair['selected']), observation))
            if observation not in (pair['source'], pair['target']):
                raise ValueError('original cycle path is not contiguous')
            observation = pair['target'] if pair['source'] == observation else pair['source']
        if observation != direct['target']:
            raise ValueError('original cycle path does not close')
        joins = []
        for incoming, outgoing in zip(path, path[1:] + path[:1]):
            first, second = graph._lookup[incoming[:2]], graph._lookup[outgoing[:2]]
            joins.append(_join(first, second, outgoing[2], graph._coordinates, graph.config))
        trace = trace_witnesses(graph, path)
        results.append(dict(edge_index=edge, original_geometry_status=cycle['status'],
            original_geometry_p90=cycle.get('p90_error'), joins=joins,
            zero_identity_joins=sum(join['shared_features'] == 0 for join in joins),
            minimum_shared_features=min(join['shared_features'] for join in joins),
            carried_cycle_witnesses=trace['surviving_witnesses'],
            witness_trace_status=trace['status'], witness_conflicts=trace['conflicts'],
            geometric_cycle_used_for_identity_selection=False))
    return results
