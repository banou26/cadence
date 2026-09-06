"""Separate screen-held drawing support from camera-carried image content.

This is motion evidence, not semantic character detection. It compares multiple
observed neighbors in screen and camera coordinates, suppresses differences at
the measured noise floor, and regularizes the resulting labels along image edges.
A drawing that appears in only one input may have no identifiable hold space;
the diagnostics expose such unsupported regions. Masks are coarse support for
subsequent matting, not compositing alpha and not background-removal masks.
"""
import cv2
import numpy as np
from scipy.ndimage import binary_fill_holes, binary_propagation
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import breadth_first_order, maximum_flow

try:
    import maxflow as _maxflow
except ImportError:
    _maxflow = None


def _cut(image, score, smoothness, backend='auto'):
    height, width = score.shape
    count = height * width
    ids = np.arange(count, dtype=np.int32).reshape(height, width)
    first = np.concatenate((ids[:, :-1].ravel(), ids[:-1].ravel()))
    second = np.concatenate((ids[:, 1:].ravel(), ids[1:].ravel()))
    color_difference = image.reshape(-1, 3)[first] - image.reshape(-1, 3)[second]
    edge = np.sum(color_difference ** 2, axis=1)
    pair_cost = smoothness * np.exp(-edge / (2 * 12 ** 2)) + 0.02
    if backend == 'pymaxflow' or (backend == 'auto' and _maxflow is not None):
        if _maxflow is None:
            raise ImportError('PyMaxflow is unavailable; use the scipy backend')
        graph = _maxflow.Graph[int](count, len(first))
        nodeids = graph.add_grid_nodes((height, width))
        capacity = np.round(pair_cost * 100).astype(np.int64)
        graph.add_edges(first, second, capacity, capacity)
        graph.add_grid_tedges(nodeids, np.round(np.maximum(score, 0) * 100).astype(np.int64),
                              np.round(np.maximum(-score, 0) * 100).astype(np.int64))
        graph.maxflow()
        return ~graph.get_grid_segments(nodeids)
    if backend not in ('auto', 'scipy'):
        raise ValueError('graph backend must be auto, scipy, or pymaxflow')
    nodes = ids.ravel()
    source, sink = count, count + 1
    rows = np.concatenate((first, second, np.full(count, source), nodes))
    cols = np.concatenate((second, first, nodes, np.full(count, sink)))
    costs = np.concatenate((pair_cost, pair_cost, np.maximum(score.ravel(), 0),
                            np.maximum(-score.ravel(), 0)))
    graph = coo_matrix((np.round(costs * 100).astype(np.int32), (rows, cols)),
                       shape=(count + 2, count + 2)).tocsr()
    flow = maximum_flow(graph, source, sink)
    residual = graph - flow.flow
    residual.data = np.maximum(residual.data, 0)
    residual.eliminate_zeros()
    reached = breadth_first_order(residual, source, directed=True, return_predecessors=False)
    result = np.zeros(count + 2, bool)
    result[reached] = True
    return result[:count].reshape(height, width)


def _evidence(images, matrices, frame, radius):
    height, width = images.shape[1:3]
    current = images[frame]
    screen = np.full((height, width), np.inf, np.float32)
    world = screen.copy()
    adjacent_screen, adjacent_world = screen.copy(), screen.copy()
    adjacent_missing = np.zeros((height, width), bool)
    neighbors = []
    corners = np.array([[0, 0, 1], [width - 1, 0, 1],
                        [0, height - 1, 1], [width - 1, height - 1, 1]], np.float64)
    for other in range(max(0, frame - radius), min(len(images), frame + radius + 1)):
        if other == frame:
            continue
        transform = matrices[frame] @ np.linalg.inv(matrices[other])
        moved_corners = corners @ transform.T
        if np.max(np.linalg.norm(moved_corners[:, :2] - corners[:, :2], axis=1)) < 0.35:
            continue
        aligned = cv2.warpAffine(images[other], transform[:2].astype(np.float32),
                                 (width, height), flags=cv2.INTER_CUBIC,
                                 borderMode=cv2.BORDER_REPLICATE)
        valid = cv2.warpAffine(np.ones((height, width), np.uint8), transform[:2],
                               (width, height), flags=cv2.INTER_NEAREST,
                               borderMode=cv2.BORDER_CONSTANT).astype(bool)
        valid = cv2.erode(valid.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        error_screen = cv2.GaussianBlur(np.abs(current - images[other]).max(axis=2),
                                        (0, 0), 0.7)
        error_world = cv2.GaussianBlur(np.abs(current - aligned).max(axis=2), (0, 0), 0.7)
        if abs(other - frame) == 1:
            adjacent_screen = np.minimum(adjacent_screen, error_screen)
            adjacent_world = np.minimum(adjacent_world, np.where(valid, error_world, np.inf))
            adjacent_missing |= ~valid
        screen = np.minimum(screen, np.where(valid, error_screen, np.inf))
        world = np.minimum(world, np.where(valid, error_world, np.inf))
        neighbors.append(other)
    valid = np.isfinite(screen) & np.isfinite(world)
    if not valid.any():
        return np.zeros((height, width), np.float32), dict(
            neighbors=neighbors, noise_floor=0.0, unsupported_fraction=1.0,
            strong_screen_fraction=0.0, strong_world_fraction=0.0), world

    best = np.minimum(screen, world)
    lowpass = cv2.GaussianBlur(current, (0, 0), 1.0)
    gray = cv2.cvtColor(lowpass, cv2.COLOR_BGR2GRAY)
    gradient = np.hypot(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3),
                         cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    flat = gradient <= np.percentile(gradient, 40)
    noise_kernel = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)
    noise_response = cv2.filter2D(current, cv2.CV_32F, noise_kernel)
    spatial_noise = float(np.median(np.abs(noise_response)[flat])) / (0.67449 * 6.0)
    # A temporal difference can cancel screen-correlated grain completely.
    # Its own spatial variance still supplies a noise floor in that case.
    floor = max(1.0, float(np.percentile(best[valid], 30)) * 1.5, 2.3 * spatial_noise)
    score = np.zeros((height, width), np.float32)
    s, w = screen[valid], world[valid]
    # Correlated grain can agree better on screen even across an actual camera
    # pan. Evidence below this floor cannot establish a separate motion layer.
    score[valid] = np.clip((np.maximum(w - floor, 0) - np.maximum(s - floor, 0))
                           / (2 + np.minimum(w, s)), -6, 6)
    score[valid] *= np.exp(-np.minimum(w, s) / max(8.0, 3 * floor))
    score = np.sign(score) * np.maximum(np.abs(score) - 0.25, 0)
    adjacent_observed = np.isfinite(adjacent_world) & np.isfinite(adjacent_screen)
    prefer_world = (adjacent_observed & (adjacent_world <= 4 * floor)
                    & (adjacent_screen > 3 * adjacent_world)
                    & (adjacent_screen > adjacent_world + 3 * floor))
    score[prefer_world] = np.minimum(score[prefer_world], -1.0)
    # A newly exposed strip has no previous world observation. A matching color
    # from a later drawing cannot establish screen hold there; an adjacent
    # observed screen match or a tracked component must supply that evidence.
    boundary_unresolved = adjacent_missing & (adjacent_screen > 3 * floor)
    score[boundary_unresolved] = np.minimum(score[boundary_unresolved], 0)
    return score, dict(neighbors=neighbors, noise_floor=floor, spatial_noise=spatial_noise,
                       adjacent_world_preferred_fraction=float(prefer_world.mean()),
                       boundary_unresolved_fraction=float(boundary_unresolved.mean()),
                       unsupported_fraction=float((~valid | (best > 3 * floor)).mean()),
                       strong_screen_fraction=float((score > 1).mean()),
                       strong_world_fraction=float((score < -1).mean())), world


def _supported_cut(image, score, smoothness, backend):
    support = _cut(image, score, smoothness, backend)
    components, labels, areas, _ = cv2.connectedComponentsWithStats(support.astype(np.uint8), 8)
    supported = np.zeros(components, bool)
    for component in range(1, components):
        region = labels == component
        strong = np.count_nonzero(region & (score > 0.5))
        supported[component] = (strong >= 0.01 * areas[component, cv2.CC_STAT_AREA]
                                 and np.max(score[region]) >= 1.0)
    return supported[labels]


def _complete_support(support, score, world_error, noise_floor):
    unexplained = np.isfinite(world_error) & (world_error > 4 * noise_floor)
    connected = cv2.morphologyEx(unexplained.astype(np.uint8), cv2.MORPH_CLOSE,
                                 np.ones((3, 3), np.uint8)).astype(bool)
    connected &= score >= -0.25
    connected &= np.isfinite(world_error)
    seeds = support & (score > 1) & connected
    # A new bow, strand, or limb may exist in only this source drawing. Its
    # attachment to an established screen layer can identify its hold space
    # even when no temporal neighbor contains that particular stroke.
    extension = binary_propagation(seeds, structure=np.ones((3, 3), bool), mask=connected)
    result = support | extension
    enclosed = binary_fill_holes(result) & ~result
    closed = cv2.morphologyEx(result.astype(np.uint8), cv2.MORPH_CLOSE,
                              np.ones((5, 5), np.uint8)).astype(bool)
    count, labels = cv2.connectedComponents(enclosed.astype(np.uint8), 8)
    fill = np.zeros(count, bool)
    for label in range(1, count):
        region = labels == label
        fill[label] = np.all(closed[region]) and not np.any(score[region] < -0.5)
    result |= fill[labels]
    return result, int(np.count_nonzero(extension & ~support)), int(fill[labels].sum())


def segment_screen(frames, camera, max_width=720, radius=3, smoothness=4.0,
                   temporal_weight=0.35, progress=None, graph_backend='auto',
                   complete_redraw_support=False):
    """Return `(masks, diagnostics)` from BGR float frames on the 0..255 scale.

    `masks` is boolean with shape (N,H,W), true for screen-held support. Camera
    matrices map reference coordinates to each source frame. Analysis is bounded
    by `max_width`; no learned models, prior masks, or plate estimate are used.
    World-held drawings deliberately remain outside this segmentation because
    warping the current source already preserves their exact drawing identity.
    Low evidence does not prove world motion; callers should inspect diagnostics
    before trusting isolated redraws or shots with other independent transforms.
    `progress(step, total)` reports evidence, initial cuts, and final refinement.
    `graph_backend` selects auto, scipy, or pymaxflow. Auto prefers the optional
    native PyMaxflow implementation; both minimize the same integer capacities.
    `complete_redraw_support` enables experimental attachment of unmatched new
    strokes to screen layers. It defaults off because touching world-held
    artwork can otherwise be assigned the wrong motion. Neutral enclosed holes
    are filled independently of that experimental attachment.
    """
    frames = np.asarray(frames)
    if frames.ndim != 4 or frames.shape[-1] != 3 or len(frames) == 0:
        raise ValueError('frames must have nonempty shape (N,H,W,3)')
    if not np.isfinite(frames).all() or frames.min() < 0 or frames.max() > 255:
        raise ValueError('frames must contain finite BGR values on the 0..255 scale')
    if len(camera.matrices) != len(frames):
        raise ValueError('camera and frame counts must agree')
    if max_width < 16 or radius < 1 or smoothness < 0 or temporal_weight < 0:
        raise ValueError('invalid segmentation configuration')
    if graph_backend not in ('auto', 'scipy', 'pymaxflow'):
        raise ValueError('graph backend must be auto, scipy, or pymaxflow')
    count, height, width = frames.shape[:3]
    scale = min(1.0, max_width / width)
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    images = np.stack([cv2.resize(frame.astype(np.float32), size, interpolation=cv2.INTER_AREA)
                       for frame in frames])
    scaling = np.diag([size[0] / width, size[1] / height, 1.0])
    matrices = scaling @ np.asarray(camera.matrices) @ np.linalg.inv(scaling)
    scores, world_errors = [], []
    diagnostics = []
    for frame in range(count):
        score, diagnostic, world_error = _evidence(images, matrices, frame, radius)
        scores.append(score)
        world_errors.append(world_error)
        diagnostics.append(diagnostic)
        if progress is not None:
            progress(frame, 3 * count)
    supports = []
    for frame in range(count):
        score = scores[frame].copy()
        if temporal_weight:
            # Carry positive evidence only through observed, same-screen color
            # agreement. This bridges weak cel interiors without moving labels
            # onto a newly revealed background after a pose change.
            for other in (frame - 1, frame + 1):
                if 0 <= other < count:
                    difference = np.abs(images[frame] - images[other]).max(axis=2)
                    compatible = np.exp(-difference / max(3.0, 2 * diagnostics[frame]['noise_floor']))
                    score += temporal_weight * np.maximum(scores[other] - 0.5, 0) * compatible
        score -= 0.01
        support = _supported_cut(images[frame], score, smoothness, graph_backend)
        supports.append(support)
        if progress is not None:
            progress(count + frame, 3 * count)

    masks = np.zeros((count, height, width), bool)
    for frame in range(count):
        support = supports[frame]
        prior = np.zeros_like(scores[frame])
        neighbor_area = 0
        for other in (frame - 2, frame - 1, frame + 1, frame + 2):
            if 0 <= other < count:
                neighbor_area = max(neighbor_area, int(supports[other].sum()))
                difference = np.abs(images[frame] - images[other]).max(axis=2)
                compatible = np.exp(-difference / 16.0)
                prior = np.maximum(prior, supports[other] * compatible)
        isolated = (diagnostics[frame]['unsupported_fraction'] > 0.10
                    and support.sum() < 0.7 * neighbor_area)
        if isolated:
            gray = cv2.cvtColor(images[frame].astype(np.uint8), cv2.COLOR_BGR2GRAY)
            yy, xx = np.mgrid[:size[1], :size[0]].astype(np.float32)
            for other in (frame - 1, frame + 1):
                if not 0 <= other < count or supports[other].sum() < 1.4 * support.sum():
                    continue
                other_gray = cv2.cvtColor(images[other].astype(np.uint8), cv2.COLOR_BGR2GRAY)
                flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM).calc(
                    gray, other_gray, None)
                map_x, map_y = xx + flow[:, :, 0], yy + flow[:, :, 1]
                tracked = cv2.remap(supports[other].astype(np.float32), map_x, map_y,
                                    cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
                matched = cv2.remap(images[other], map_x, map_y, cv2.INTER_LINEAR,
                                    borderMode=cv2.BORDER_REPLICATE)
                compatible = np.exp(-np.abs(images[frame] - matched).max(axis=2) / 16.0)
                prior = np.maximum(prior, tracked * compatible)
        floor = diagnostics[frame]['noise_floor']
        unexplained = np.clip((world_errors[frame] - 2 * floor) / max(2 * floor, 1), 0, 1)
        # A flat cel interior fits both transforms. It has no positive camera
        # evidence, so a compatible neighboring drawing can establish its label.
        unexplained = np.maximum(unexplained, (np.abs(scores[frame]) < 0.05).astype(np.float32))
        addition = 2.0 * prior * unexplained
        candidates = (addition > 0.5) & ~support
        if isolated and candidates.sum() >= 24:
            # An isolated redraw cannot match any neighbor. Its track can still
            # establish screen hold where the present pixel resembles that
            # track's observed colors and no camera-warped source explains it.
            refined = _supported_cut(images[frame], scores[frame] - 0.01 + addition,
                                     smoothness, graph_backend)
            support = support | refined
        completion_error = (world_errors[frame] if complete_redraw_support
                            else np.zeros_like(world_errors[frame]))
        support, attached, enclosed = _complete_support(
            support, scores[frame], completion_error, floor)
        diagnostics[frame].update(frame=frame, screen_fraction=float(support.mean()),
                                  propagated_pixels=int(np.count_nonzero(support & ~supports[frame])),
                                  attached_redraw_pixels=attached, filled_neutral_pixels=enclosed,
                                  experimental_redraw_completion=bool(complete_redraw_support),
                                  analysis_width=size[0], analysis_height=size[1])
        masks[frame] = cv2.resize(support.astype(np.uint8), (width, height),
                                  interpolation=cv2.INTER_NEAREST).astype(bool)
        if progress is not None:
            progress(2 * count + frame, 3 * count)
    return masks, diagnostics
