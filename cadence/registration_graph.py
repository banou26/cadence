"""Multiframe registration of a coherent candidate, not layer identification.

Every edge maps source image coordinates to target image coordinates. Connected
observations can be expressed in a common reference gauge without inventing
motion at unsupported frames. A spatially dominant candidate need not be the
background, and a successful cycle does not certify drawing or layer identity.
"""
from dataclasses import asdict, dataclass, field
import math

import cv2
import numpy as np

from cadence.motion_discovery import MotionDiscovery, discover_correspondence_motions


@dataclass(frozen=True)
class RegistrationConfig:
    """Pixel-domain evidence limits for the supplied analysis resolution.

    These are fixed geometric tests, not calibrated probabilities. Images are
    never resized here; scale thresholds when supplying reduced analysis views.
    """

    max_features: int = 4000
    descriptor_ratio: float = .75
    ransac_threshold: float = 1.5
    min_inliers: int = 16
    max_motions: int = 4
    validation_block_size: int = 24
    minimum_occupied_cells: int = 4
    minimum_span: float = 12.
    ambiguity_ratio: float = .85
    cycle_tolerance: float = 3.
    analysis_sigma: float = .8
    seed: int = 73

    def __post_init__(self):
        integers = ((self.max_features, 48), (self.min_inliers, 8),
                    (self.max_motions, 1), (self.validation_block_size, 4),
                    (self.minimum_occupied_cells, 2))
        if any(not isinstance(value, (int, np.integer)) or value < lower
               for value, lower in integers):
            raise ValueError('invalid registration feature or spatial limits')
        for value in (self.ransac_threshold, self.minimum_span, self.cycle_tolerance):
            if not np.isfinite(value) or value <= 0:
                raise ValueError('registration geometry limits must be positive and finite')
        if (not 0 < self.descriptor_ratio < 1 or not 0 < self.ambiguity_ratio <= 1
                or not np.isfinite(self.analysis_sigma) or self.analysis_sigma < 0
                or not isinstance(self.seed, (int, np.integer)) or not 0 <= self.seed < 2**31):
            raise ValueError('invalid registration descriptor, smoothing, or seed setting')


@dataclass
class PairRegistration:
    """A measured source-to-target proposal, including unsuccessful attempts.

    ``matrix`` is the selected proposal even if rejected as ambiguous. Only
    ``accepted`` edges enter reference integration. Discovery retains every
    matched coordinate, candidate, training fold, and held-out residual.
    """

    source: int
    target: int
    discovery: MotionDiscovery
    selected: int = -1
    status: str = 'unsupported'
    score: float = 0.
    candidate_scores: list = field(default_factory=list)

    @property
    def accepted(self):
        return self.status == 'selected_coherent_candidate'

    @property
    def matrix(self):
        return self.discovery.hypotheses[self.selected].matrix if self.selected >= 0 else None

    @property
    def source_inliers(self):
        if self.selected < 0:
            return np.empty((0, 2), np.float64)
        hypothesis = self.discovery.hypotheses[self.selected]
        return self.discovery.source_points[hypothesis.support_indices]

    def to_dict(self, *, include_correspondences=False):
        """Return a JSON-safe record; optionally include complete feature evidence."""
        result = dict(source=self.source, target=self.target,
                      source_observation_index=self.source, target_observation_index=self.target,
                      accepted=self.accepted,
                      selected=self.selected, status=self.status, score=self.score,
                      matrix=None if self.matrix is None else self.matrix.tolist(),
                      candidate_scores=self.candidate_scores)
        evidence = self.discovery.to_dict()
        if not include_correspondences:
            for name in ('source_points', 'target_points', 'match_distances'):
                evidence.pop(name)
        result['discovery'] = evidence
        return result


@dataclass
class RegistrationGraph:
    """A source-only graph and its explicitly qualified reference integration.

    ``source_to_reference[n]`` maps observation n into ``reference_index``.
    Disconnected entries are NaN. ``source_to_component_reference`` uses the
    lowest observation index in each component. An isolated node's identity is
    only a coordinate gauge, not measured stationary motion.

    Integration is a maximum-evidence spanning forest, not a smoothed or fitted
    camera path. ``reference_consistent`` is false when its tree path participates
    in any failed independent cycle. ``reference_cycle_checked`` requires every
    edge of that path to participate in a passing cycle. Cycles share feature
    evidence and are not independent statistical confidence estimates.
    """

    frame_indices: np.ndarray
    reference_index: int
    pairs: list[PairRegistration]
    feature_counts: np.ndarray
    source_to_reference: np.ndarray
    source_to_component_reference: np.ndarray
    component_ids: np.ndarray
    component_references: np.ndarray
    observed: np.ndarray
    reference_connected: np.ndarray
    reference_consistent: np.ndarray
    reference_cycle_checked: np.ndarray
    tree_edge_indices: np.ndarray
    cycles: list
    diagnostics: dict

    def summary(self):
        """Return bounded JSON-safe coverage counts without dropping failed links."""
        statuses = {}
        for pair in self.pairs:
            statuses[pair.status] = statuses.get(pair.status, 0) + 1
        return dict(scope='coherent geometric candidate, not recovered background or layer',
                    observations=len(self.frame_indices), attempted_links=len(self.pairs),
                    accepted_links=sum(pair.accepted for pair in self.pairs),
                    link_statuses=statuses, components=len(self.component_references),
                    unsupported_observations=np.flatnonzero(~self.observed).tolist(),
                    unsupported_source_frame_indices=self.frame_indices[~self.observed].tolist(),
                    reference_index=self.reference_index,
                    reference_source_frame_index=int(self.frame_indices[self.reference_index]),
                    reference_connected=int(self.reference_connected.sum()),
                    reference_consistent=int(self.reference_consistent.sum()),
                    reference_cycle_checked=int(self.reference_cycle_checked.sum()),
                    cycles=len(self.cycles),
                    cycle_conflicts=sum(cycle['status'] == 'inconsistent_cycle' for cycle in self.cycles),
                    diagnostics=self.diagnostics)

    def to_dict(self, *, include_correspondences=False):
        """Return the complete graph report; unavailable matrices serialize as null."""
        result = self.summary()
        result.update(frame_indices=self.frame_indices.tolist(),
                      feature_counts=self.feature_counts.tolist(),
                      component_ids=self.component_ids.tolist(),
                      component_references=self.component_references.tolist(),
                      component_reference_source_frame_indices=self.frame_indices[self.component_references].tolist(),
                      observed=self.observed.tolist(),
                      reference_connected_flags=self.reference_connected.tolist(),
                      reference_consistent_flags=self.reference_consistent.tolist(),
                      reference_cycle_checked_flags=self.reference_cycle_checked.tolist(),
                      source_to_reference=[matrix.tolist() if connected else None
                          for matrix, connected in zip(self.source_to_reference, self.reference_connected)],
                      source_to_component_reference=self.source_to_component_reference.tolist(),
                      tree_edge_indices=self.tree_edge_indices.tolist(), cycles=self.cycles,
                      pairs=[dict(pair.to_dict(include_correspondences=include_correspondences),
                                  source_frame_index=int(self.frame_indices[pair.source]),
                                  target_frame_index=int(self.frame_indices[pair.target]))
                             for pair in self.pairs])
        return result


def _analysis_gray(image, sigma):
    image = np.asarray(image)
    if (image.ndim not in (2, 3) or (image.ndim == 3 and image.shape[2] != 3)
            or min(image.shape[:2]) < 32):
        raise ValueError('analysis images must be luma or BGR, at least 32 by 32')
    if not np.isfinite(image).all() or image.min() < 0 or image.max() > 255:
        raise ValueError('finite analysis values on the 0..255 scale are required')
    gray = image.astype(np.float32)
    if image.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    if sigma:
        gray = cv2.GaussianBlur(gray, (0, 0), sigma)
    return np.clip(gray, 0, 255).astype(np.uint8)


def _features(gray, support, max_features):
    # The discovery helper's grid budget is retained, with complete descriptor
    # footprint gating added before the quota so mask edges do not consume it.
    detector = cv2.SIFT_create(nfeatures=max_features * 2, contrastThreshold=.01, edgeThreshold=15)
    keypoints, descriptors = detector.detectAndCompute(gray, support.astype(np.uint8) * 255)
    if descriptors is None:
        return np.empty((0, 2), np.float64), np.empty((0, 128), np.float32)
    padded = np.pad(support.astype(np.uint8), 1)
    distance = cv2.distanceTransform(padded, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[1:-1, 1:-1]
    height, width = gray.shape
    quota, cells, selected, seen = max(1, math.ceil(max_features / 48)), {}, [], set()
    for index in sorted(range(len(keypoints)), key=lambda i: (-keypoints[i].response, i)):
        keypoint = keypoints[index]
        x, y = keypoint.pt
        location = (int(round(x)), int(round(y)))
        radius = math.ceil(5.5 * keypoint.size) + 2
        if (location in seen or not 0 <= location[0] < width or not 0 <= location[1] < height
                or distance[location[1], location[0]] <= radius):
            continue
        cell = (min(7, int(x * 8 / width)), min(5, int(y * 6 / height)))
        if cells.get(cell, 0) >= quota:
            continue
        cells[cell] = cells.get(cell, 0) + 1
        seen.add(location)
        selected.append(index)
        if len(selected) == max_features:
            break
    return (np.asarray([keypoints[index].pt for index in selected], np.float64).reshape(-1, 2),
            descriptors[selected])


def _matches(first, second, ratio):
    p, a = first
    q, b = second
    if min(len(p), len(q)) < 2:
        return np.empty((0, 2)), np.empty((0, 2)), np.empty(0)
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    forward, backward = matcher.knnMatch(a, b, k=2), matcher.knnMatch(b, a, k=2)
    reverse = {(pair[0].trainIdx, pair[0].queryIdx) for pair in backward
               if len(pair) == 2 and pair[0].distance < ratio * pair[1].distance}
    found = [pair[0] for pair in forward if len(pair) == 2
             and pair[0].distance < ratio * pair[1].distance
             and (pair[0].queryIdx, pair[0].trainIdx) in reverse]
    found.sort(key=lambda match: (match.distance, match.queryIdx, match.trainIdx))
    return (np.asarray([p[match.queryIdx] for match in found]).reshape(-1, 2),
            np.asarray([q[match.trainIdx] for match in found]).reshape(-1, 2),
            np.asarray([match.distance for match in found]))


def _select_pair(source, target, discovery, config):
    pair = PairRegistration(source, target, discovery)
    candidates = []
    for index, hypothesis in enumerate(discovery.hypotheses):
        coverage = (hypothesis.source_coverage, hypothesis.target_coverage)
        distributed = all(item['occupied_cells'] >= config.minimum_occupied_cells
                          and min(item['span_xy']) >= config.minimum_span for item in coverage)
        if not hypothesis.validated or not distributed:
            continue
        area = min(item['hull_fraction'] for item in coverage)
        cells = min(item['occupied_cells'] for item in coverage)
        score = (area * math.sqrt(cells) * math.log1p(len(hypothesis.training_indices))
                 / (1 + hypothesis.median_residual))
        candidates.append((score, index))
    candidates.sort(key=lambda item: (-item[0], item[1]))
    pair.candidate_scores = [dict(hypothesis=index, score=score) for score, index in candidates]
    if not candidates:
        pair.status = ('insufficient_correspondences' if discovery.status == 'insufficient_correspondences'
                       else 'no_spatially_supported_candidate')
        return pair
    pair.score, pair.selected = candidates[0]
    pair.status = 'selected_coherent_candidate'
    if len(candidates) > 1 and candidates[1][0] >= config.ambiguity_ratio * pair.score:
        other = discovery.hypotheses[candidates[1][1]].matrix
        p = pair.source_inliers
        disagreement = np.linalg.norm(p @ (pair.matrix[:2, :2] - other[:2, :2]).T
                                      + pair.matrix[:2, 2] - other[:2, 2], axis=1)
        if np.percentile(disagreement, 90) > config.ransac_threshold:
            pair.status = 'ambiguous_dominant_motion'
    return pair


def _tree_path(adjacency, source, target):
    pending = [(source, ())]
    visited = {source}
    for node, path in pending:
        if node == target:
            return path
        for neighbor, edge, _ in adjacency[node]:
            if neighbor not in visited:
                visited.add(neighbor)
                pending.append((neighbor, path + (edge,)))
    return ()


def integrate_registration_graph(frame_indices, pairs, *, reference_index=0,
                                 cycle_tolerance=3., feature_counts=None, diagnostics=None):
    """Compose measured edges and audit every independent non-tree cycle.

    This also permits deterministic testing of externally measured pair evidence.
    Accepted matrices must be invertible similarities. No rejected observation is
    replaced by identity, interpolation, constant velocity, or a camera prior.
    The forest is a declared evidence-ranking choice; conflicting cycles mark all
    potentially implicated tree edges, rather than claiming to know the bad one.
    """
    frames = np.asarray(frame_indices)
    if (frames.ndim != 1 or not len(frames) or not np.issubdtype(frames.dtype, np.integer)
            or (np.diff(frames) <= 0).any() or frames.min() < 0):
        raise ValueError('frame indices must be a nonempty strictly increasing integer sequence')
    count = len(frames)
    if (not isinstance(reference_index, (int, np.integer)) or not 0 <= reference_index < count
            or not np.isfinite(cycle_tolerance) or cycle_tolerance <= 0):
        raise ValueError('invalid registration reference or cycle tolerance')
    feature_counts = np.zeros(count, np.int64) if feature_counts is None else np.asarray(feature_counts)
    if (feature_counts.shape != (count,) or not np.issubdtype(feature_counts.dtype, np.integer)
            or (feature_counts < 0).any()):
        raise ValueError('feature counts must be one nonnegative value per observation')
    pairs = list(pairs)
    accepted, seen = [], set()
    for index, pair in enumerate(pairs):
        if (not isinstance(pair.source, (int, np.integer)) or not isinstance(pair.target, (int, np.integer))
                or not 0 <= pair.source < pair.target < count or (pair.source, pair.target) in seen):
            raise ValueError('pair endpoints must be unique forward observation indices')
        seen.add((pair.source, pair.target))
        if pair.accepted:
            if not isinstance(pair.selected, (int, np.integer)) or not 0 <= pair.selected < len(pair.discovery.hypotheses):
                raise ValueError('accepted links must select an existing hypothesis')
            matrix = pair.matrix
            if (matrix is None or np.shape(matrix) != (3, 3) or not np.isfinite(matrix).all()
                    or not np.allclose(matrix[2], [0, 0, 1], atol=1e-9, rtol=0)
                    or not np.allclose(matrix[0, 0], matrix[1, 1], atol=1e-9, rtol=1e-7)
                    or not np.allclose(matrix[0, 1], -matrix[1, 0], atol=1e-9, rtol=1e-7)
                    or np.hypot(matrix[0, 0], matrix[1, 0]) <= 1e-12
                    or not np.isfinite(pair.score) or pair.score <= 0 or len(pair.source_inliers) < 3
                    or not np.isfinite(pair.source_inliers).all()):
                raise ValueError('accepted links need finite similarity and observed support')
            accepted.append(index)
    parents = np.arange(count)

    def find(node):
        while node != parents[node]:
            parents[node] = parents[parents[node]]
            node = parents[node]
        return int(node)

    adjacency, tree, observed = [[] for _ in range(count)], [], np.zeros(count, bool)
    for index in sorted(accepted, key=lambda i: (-pairs[i].score, pairs[i].target - pairs[i].source, i)):
        pair = pairs[index]
        observed[[pair.source, pair.target]] = True
        first, second = find(pair.source), find(pair.target)
        if first == second:
            continue
        parents[second] = first
        tree.append(index)
        adjacency[pair.source].append((pair.target, index, pair.matrix))
        adjacency[pair.target].append((pair.source, index, np.linalg.inv(pair.matrix)))
    labels, references = np.full(count, -1, np.int64), []
    to_component = np.repeat(np.eye(3)[None], count, axis=0)
    for anchor in range(count):
        if labels[anchor] >= 0:
            continue
        component = len(references)
        references.append(anchor)
        labels[anchor] = component
        pending = [anchor]
        for node in pending:
            for neighbor, _, node_to_neighbor in adjacency[node]:
                if labels[neighbor] < 0:
                    labels[neighbor] = component
                    to_component[neighbor] = to_component[node] @ np.linalg.inv(node_to_neighbor)
                    pending.append(neighbor)
    cycles, conflicting, checked = [], set(), set()
    tree_set = set(tree)
    for index in accepted:
        if index in tree_set:
            continue
        pair = pairs[index]
        path = _tree_path(adjacency, pair.source, pair.target)
        alternate = np.linalg.inv(to_component[pair.target]) @ to_component[pair.source]
        p = pair.source_inliers
        errors = np.linalg.norm(p @ (pair.matrix[:2, :2] - alternate[:2, :2]).T
                                + pair.matrix[:2, 2] - alternate[:2, 2], axis=1)
        p90 = float(np.percentile(errors, 90))
        passes = p90 <= cycle_tolerance
        (checked if passes else conflicting).update(path)
        cycles.append(dict(edge_index=index, path_edge_indices=list(path),
                           status='consistent_cycle' if passes else 'inconsistent_cycle',
                           points=len(p), median_error=float(np.median(errors)), p90_error=p90,
                           max_error=float(errors.max()), tolerance=cycle_tolerance,
                           scope='direct-edge observed source inliers, not full-frame corners'))
    connected = labels == labels[reference_index]
    to_reference = np.full((count, 3, 3), np.nan)
    to_reference[connected] = np.linalg.inv(to_component[reference_index]) @ to_component[connected]
    consistent, cycle_checked = np.zeros(count, bool), np.zeros(count, bool)
    for node in np.flatnonzero(connected & observed):
        path = set(_tree_path(adjacency, int(node), reference_index))
        consistent[node] = not bool(path & conflicting)
        cycle_checked[node] = bool(path) and path.issubset(checked) and consistent[node]
    # The anchor has no registration path; do not report a vacuous cycle pass.
    result = RegistrationGraph(frames.copy(), int(reference_index), pairs, feature_counts.copy(),
        to_reference, to_component, labels, np.asarray(references, np.int64), observed, connected,
        consistent, cycle_checked, np.asarray(tree, np.int64), cycles, dict(diagnostics or {}))
    result.diagnostics.update(matrix_direction='source observation -> target observation',
        index_units='source/target/reference/component indices are positions in frame_indices',
        reference_direction='source observation -> requested reference observation',
        component_direction='source observation -> lowest-index observation in its component',
        integration='maximum-support spanning forest; raw edge estimates unchanged',
        cycle_policy='flag every tree edge implicated by a failing fundamental cycle',
        identity_for_unsupported_motion=False, motion_retimed=False, layers_identified=False)
    return result


def register_sequence(images, *, support_masks=None, frame_indices=None,
                      baselines=(1, 2, 4, 8), reference_index=0, config=None):
    """Measure adjacent and longer-baseline coherent motion over an entire shot.

    ``images`` is a nonempty sequence of same-size BGR or luma analysis images,
    finite on the 0..255 scale. Optional boolean support masks restrict complete
    SIFT descriptor footprints in each observation. They are candidate supports,
    not declarations of recovered layer ownership. Input arrays remain untouched.

    ``baselines`` are positive offsets in the supplied observation list, not frame
    timestamps. Optional strictly increasing ``frame_indices`` retain original
    source labels. Frame features are extracted once and reused by all links.
    OpenCV thread limits remain under the caller's control. No source rendering,
    temporal interpolation, drawing clocks, semantic labels, or priors occur here.
    """
    config = RegistrationConfig() if config is None else config
    if not isinstance(config, RegistrationConfig):
        raise ValueError('config must be RegistrationConfig')
    if not len(images):
        raise ValueError('at least one analysis image is required')
    count = len(images)
    offsets = tuple(baselines)
    if (not offsets or any(not isinstance(value, (int, np.integer)) or value < 1 for value in offsets)
            or len(set(offsets)) != len(offsets)):
        raise ValueError('baselines must be unique positive observation offsets')
    if support_masks is not None and len(support_masks) != count:
        raise ValueError('one support mask per observation is required')
    frames = np.arange(count) if frame_indices is None else np.asarray(frame_indices)
    if (frames.shape != (count,) or not np.issubdtype(frames.dtype, np.integer)
            or frames.min() < 0 or (np.diff(frames) <= 0).any()):
        raise ValueError('one strictly increasing nonnegative source frame index per observation is required')
    features, support_counts, shape = [], [], None
    for index, image in enumerate(images):
        gray = _analysis_gray(image, config.analysis_sigma)
        if shape is not None and gray.shape != shape:
            raise ValueError('all analysis images must share geometry')
        shape = gray.shape
        support = (np.ones(shape, bool) if support_masks is None else np.asarray(support_masks[index]))
        if support.shape != shape or support.dtype != np.bool_:
            raise ValueError('support masks must be boolean and match image geometry')
        support_counts.append(int(support.sum()))
        features.append(_features(gray, support, config.max_features))
    pairs = []
    for source in range(count):
        for offset in sorted(offsets):
            target = source + offset
            if target >= count:
                continue
            p, q, distances = _matches(features[source], features[target], config.descriptor_ratio)
            evidence = discover_correspondence_motions(p, q, shape, match_distances=distances,
                ransac_threshold=config.ransac_threshold, min_inliers=config.min_inliers,
                max_motions=config.max_motions, validation_block_size=config.validation_block_size,
                seed=int((config.seed + source * 1009 + target * 9176) % (2**31 - 1)))
            evidence.diagnostics.update(source_features=len(features[source][0]),
                target_features=len(features[target][0]), matched_features=len(p),
                supplied_masks=support_masks is not None,
                feature_method='grid-budgeted mutual SIFT with full support footprint gate',
                analysis_shape=list(shape), source_frame_index=int(frames[source]),
                target_frame_index=int(frames[target]))
            pairs.append(_select_pair(source, target, evidence, config))
    return integrate_registration_graph(frames, pairs, reference_index=reference_index,
        cycle_tolerance=config.cycle_tolerance, feature_counts=[len(points) for points, _ in features],
        diagnostics=dict(config=asdict(config), baselines=list(sorted(offsets)),
                         baseline_units='offsets in supplied observations', analysis_shape=list(shape),
                         supplied_masks=support_masks is not None, support_pixels=support_counts,
                         seed_policy='fixed deterministic seed per observation pair',
                         hypothesis_selection='training geometry area, occupied cells, count, and residual',
                         selection_score_is_probability=False, source_pixels_modified=False))
