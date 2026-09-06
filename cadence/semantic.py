"""Experimental motion-classified SAM 2 proposals, not semantic RGB generation.

SAM supplies source-image object contours only. Screen/world hold space still
comes from observed source-frame motion; world-held characters must remain world.
All thresholds are heuristic experiment settings, not calibrated certificates.
Torch and SAM 2 are imported only when a prompted inference is actually needed.
"""
from contextlib import nullcontext
from pathlib import Path
import sys
import time

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt

from cadence.segmentation import _evidence


def filter_world_components(mask, score):
    """Remove disconnected native components dominated by observed world motion.

    `score` is finite signed screen/world evidence, optionally at a smaller
    analysis resolution. Pixel-center nearest sampling preserves native islands
    that could disappear if the mask itself were decimated. Eight-connected
    components are removed only when strong-world count exceeds strong-screen
    count and negative evidence mass exceeds twice positive mass. There is no
    minimum area: tiny positive and wholly unresolved components are retained.

    Return a new boolean mask and JSON-compatible removal diagnostics. Retained
    neutral components are explicitly unresolved, not certified screen content.
    """
    mask, score = np.asarray(mask, bool), np.asarray(score, np.float32)
    if (mask.ndim != 2 or score.ndim != 2 or not mask.size or not score.size
            or not np.isfinite(score).all()):
        raise ValueError('mask and finite evidence must be nonempty 2D arrays')
    if score.shape != mask.shape:
        score = cv2.resize(score, mask.shape[::-1], interpolation=cv2.INTER_NEAREST_EXACT)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    ids = labels.ravel()
    positive = np.bincount(ids, weights=(score >= 1).ravel(), minlength=count)
    negative = np.bincount(ids, weights=(score <= -1).ravel(), minlength=count)
    positive_mass = np.bincount(ids, weights=np.maximum(score - .25, 0).ravel(), minlength=count)
    negative_mass = np.bincount(ids, weights=np.maximum(-score - .25, 0).ravel(), minlength=count)
    reject = (negative > positive) & (negative_mass > 2 * positive_mass)
    reject[0] = False
    removed = []
    for component in np.flatnonzero(reject):
        x, y, width, height, area = stats[component].tolist()
        removed.append(dict(component=int(component), bounds=[x, y, width, height], pixels=area,
                            strong_screen_pixels=int(positive[component]),
                            strong_world_pixels=int(negative[component]),
                            positive_mass=float(positive_mass[component]),
                            negative_mass=float(negative_mass[component])))
    kept = ~reject
    kept[0] = False
    diagnostics = dict(component_count=count - 1, removed_components=len(removed),
                       removed_pixels=sum(row['pixels'] for row in removed),
                       kept_screen_components=int((kept & (positive > 0)).sum()),
                       kept_unresolved_components=int((kept & (positive == 0)).sum()),
                       removed=removed)
    return mask & ~reject[labels], diagnostics


def _spatial_support(mask, score):
    yy, xx = np.where(mask > 0)
    if not len(xx):
        return 0.0
    xs = np.unique(np.linspace(xx.min(), xx.max() + 1, 5, dtype=int))
    ys = np.unique(np.linspace(yy.min(), yy.max() + 1, 5, dtype=int))
    supported = 0.0
    for y0, y1 in zip(ys[:-1], ys[1:]):
        for x0, x1 in zip(xs[:-1], xs[1:]):
            coverage = mask[y0:y1, x0:x1]
            area = float(coverage.sum())
            positive = float(coverage[score[y0:y1, x0:x1] >= 1].sum())
            if positive >= min(area, max(3, .01 * area)):
                supported += area
    return supported / max(float(mask.sum()), 1)


def classify_proposal(mask, score, predicted_quality=0.0):
    """Classify an entire proposal using signed screen/world motion evidence.

    Both arrays must share the bounded analysis geometry. Masks may be binary or
    fractional area coverage, so thin native structures retain conflict evidence.
    Positive scores favor
    screen hold. Neutral interiors may be filled, but significant observed world
    support rejects the whole object. SAM quality is recorded, never substituted
    for motion evidence. Returned diagnostics are JSON-compatible.
    """
    mask, score = np.asarray(mask, np.float32), np.asarray(score, np.float32)
    if (mask.ndim != 2 or mask.shape != score.shape or not np.isfinite(score).all()
            or not np.isfinite(mask).all() or mask.min() < 0 or mask.max() > 1):
        raise ValueError('proposal and finite evidence must have matching 2D shapes')
    area = float(mask.sum())
    positive = float(mask[score >= 1].sum())
    negative = float(mask[score <= -1].sum())
    positive_mass = float((np.maximum(score - .25, 0) * mask).sum())
    negative_mass = float((np.maximum(-score - .25, 0) * mask).sum())
    positive_fraction = positive / max(area, 1)
    negative_fraction = negative / max(area, 1)
    agreement = positive_mass / max(positive_mass + negative_mass, 1e-8)
    spatial_support = _spatial_support(mask, score)
    if positive < max(6, .015 * area):
        reason = 'insufficient_screen_evidence'
    elif negative_fraction > .03 or negative > .15 * positive or agreement < .90:
        reason = 'conflicting_world_evidence'
    elif spatial_support < .5:
        reason = 'localized_screen_evidence'
    else:
        reason = 'screen_motion_consistent'
    return dict(accepted=reason == 'screen_motion_consistent', reason=reason,
                analysis_pixels=area, strong_screen_pixels=positive, strong_world_pixels=negative,
                strong_screen_fraction=positive_fraction, strong_world_fraction=negative_fraction,
                positive_mass=positive_mass, negative_mass=negative_mass,
                motion_agreement=agreement, spatial_support=spatial_support,
                predicted_quality=float(predicted_quality))


def select_proposals(proposals, score, min_stability=.80):
    """Select motion-consistent object proposals, favoring support over SAM IoU.

    Each proposal is `(native_mask, predicted_quality, metadata)`. Return its
    original index and per-proposal decisions. Larger masks win when they cover
    additional confirmed screen evidence, allowing a whole object to beat a
    high-quality part. Logit stability removes unstable contours first, but does
    not establish hold space. Predicted SAM quality does not veto a stable whole
    object because it can score anime parts above complete bodies. Contained or substantially
    redundant masks are not unioned.
    """
    diagnostics, analysis = [], []
    height, width = score.shape
    for mask, quality, metadata in proposals:
        small = cv2.resize(np.asarray(mask, np.float32), (width, height), interpolation=cv2.INTER_AREA)
        row = classify_proposal(small, score, quality)
        row.update(metadata)
        if metadata.get('stability', 1.0) < min_stability:
            row.update(accepted=False, reason='unstable_model_contour')
        elif not metadata.get('prompt_inside', True):
            row.update(accepted=False, reason='positive_prompt_excluded')
        row['selected'] = False
        analysis.append(small > .5)
        diagnostics.append(row)
    ranking = sorted((i for i, row in enumerate(diagnostics) if row['accepted']),
                     key=lambda i: (diagnostics[i]['strong_screen_pixels'],
                                    diagnostics[i]['positive_mass'], diagnostics[i]['analysis_pixels'],
                                    diagnostics[i]['predicted_quality']), reverse=True)
    chosen = []
    covered = np.zeros(score.shape, bool)
    for index in ranking:
        mask, row = analysis[index], diagnostics[index]
        redundant = False
        for other in chosen:
            overlap = int((mask & analysis[other]).sum())
            if (overlap >= .90 * int(mask.sum())
                    or overlap >= .80 * int((mask | analysis[other]).sum())):
                redundant = True
                break
        new_support = int((mask & ~covered & (score >= 1)).sum())
        if redundant or new_support < max(6, .10 * row['strong_screen_pixels']):
            row['selection_reason'] = 'redundant_object_or_part'
            continue
        row['selected'] = True
        row['selection_reason'] = 'additional_screen_object_support'
        chosen.append(index)
        covered |= mask
    return chosen, diagnostics


def _positive_points(score, maximum):
    strong = score >= 1
    count, labels, stats, _ = cv2.connectedComponentsWithStats(strong.astype(np.uint8), 8)
    valid = np.zeros(count, bool)
    valid[1:] = stats[1:, cv2.CC_STAT_AREA] >= 3
    strong &= valid[labels]
    distance = distance_transform_edt(np.pad(strong, 1))[1:-1, 1:-1]
    weight = np.maximum(score, 0) * (1 + np.minimum(distance, 4)) * strong
    yy, xx = np.indices(score.shape)
    points = []
    # One seed per substantial component first, then spread remaining seeds
    # across broad connected objects. Tiny isolated evidence cannot consume slots.
    components = sorted(np.flatnonzero(valid), key=lambda i: float(weight[labels == i].sum()), reverse=True)
    spacing = max(8, score.shape[1] / 32)
    for component in components:
        available = np.where(labels == component, weight, 0)
        y, x = np.unravel_index(np.argmax(available), available.shape)
        if available[y, x] <= 0:
            continue
        points.append((x, y))
        weight[(xx - x) ** 2 + (yy - y) ** 2 < spacing ** 2] = 0
        if len(points) == maximum:
            break
    while len(points) < maximum and weight.max() > 0:
        y, x = np.unravel_index(np.argmax(weight), weight.shape)
        points.append((x, y))
        weight[(xx - x) ** 2 + (yy - y) ** 2 < spacing ** 2] = 0
    return np.asarray(points, np.float32).reshape(-1, 2)


def _native_points(points, analysis_shape, native_shape):
    scale = np.array([native_shape[1] / analysis_shape[1], native_shape[0] / analysis_shape[0]])
    return ((points + .5) * scale - .5).astype(np.float32)


def _load_predictor(checkpoint, config, repo):
    path = Path(checkpoint)
    if not path.is_file():
        raise ValueError('SAM 2 checkpoint must be an existing local file')
    if repo is not None:
        repo = Path(repo).resolve()
        if not (repo / 'sam2' / 'build_sam.py').is_file():
            raise ValueError('SAM 2 repo must contain sam2/build_sam.py')
        sys.path.insert(0, str(repo))
    import torch
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    model = build_sam2(config, str(path.resolve()), device='cpu', mode='eval').float().eval()
    return SAM2ImagePredictor(model, max_hole_area=0, max_sprinkle_area=0), torch.inference_mode


def _fallback_components(base, semantic, score):
    coverage = cv2.resize(base.astype(np.float32), score.shape[::-1], interpolation=cv2.INTER_AREA)
    accepted = cv2.resize(semantic.astype(np.float32), score.shape[::-1], interpolation=cv2.INTER_AREA) > 0
    # Exclude a local contour band, not the entire bridged base component: two
    # touching objects can share a coarse component while only one has a proposal.
    contour_band = cv2.dilate(accepted.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    unmatched = (coverage > 0) & ~contour_band
    count, labels = cv2.connectedComponents(unmatched.astype(np.uint8), 8)
    keep = np.zeros(count, bool)
    for component in range(1, count):
        region = labels == component
        if classify_proposal(region * coverage, score)['accepted']:
            keep[component] = True
    return base & (cv2.resize(keep[labels].astype(np.uint8), base.shape[::-1],
                              interpolation=cv2.INTER_NEAREST) > 0)


def infer_screen_masks(frames, camera, checkpoint, config='configs/sam2.1/sam2.1_hiera_t.yaml',
                       base_masks=None, max_prompts=24, progress=None, *, repo=None,
                       max_width=640, radius=3, fallback='none', predictor=None, frame_indices=None,
                       object_callback=None, evidence_callback=None, proposal_callback=None):
    """Return `(masks, diagnostics)` for source-only motion-seeded SAM proposals.

    Inputs are BGR float frames on 0..255 and a CameraPath in the same geometry.
    Motion evidence is computed at no more than `max_width` pixels; SAM sees each
    native source image once and reuses its embedding for all point prompts.
    Output masks retain native geometry. Optional `frame_indices` returns only
    those frames, in that order, while all supplied frames remain source evidence.

    `fallback='none'` returns only accepted semantic objects. Explicit 'motion'
    may retain independently supported remainders from `base_masks` outside a
    two-analysis-pixel exclusion band around semantic contours. Diagnostics
    name every fallback and rejected proposal. No positive evidence means zero
    screen mask and no neural inference, not an assertion of known world identity.

    `predictor` is an optional SAM-compatible injected predictor for tests. Without
    it, a local checkpoint and installed official SAM 2 are required only when
    prompts exist. No downloads or RGB prediction occur. `progress(step,total)`
    is called after each selected frame. This optional experiment is not a default
    renderer and does not certify semantic or temporal correctness.
    `object_callback(frame, proposal_index, native_mask, decision)` may inspect or
    persist each selected object separately; it must not mutate the supplied mask.
    `evidence_callback(frame, score)` receives a read-only signed source-evidence
    array at bounded analysis resolution for every requested frame, including
    those without accepted objects or prompts. It never receives hidden truth.
    `proposal_callback(frame, index, logits, metadata)` receives every raw native
    proposal before filtering, as read-only logits. It is a diagnostic hook, not
    a mechanism for modifying accepted masks or their motion classification.
    """
    frames = np.asarray(frames)
    if frames.ndim != 4 or frames.shape[-1] != 3 or not len(frames) or min(frames.shape[1:3]) < 2:
        raise ValueError('frames must have nonempty shape (N,H,W,3)')
    if not np.isfinite(frames).all() or frames.min() < 0 or frames.max() > 255:
        raise ValueError('frames must contain finite BGR values on 0..255')
    if len(camera.matrices) != len(frames):
        raise ValueError('camera and frame counts must agree')
    if max_width < 16 or radius < 1 or max_prompts < 1:
        raise ValueError('invalid semantic inference configuration')
    if fallback not in ('none', 'motion'):
        raise ValueError('fallback must be none or motion')
    if base_masks is not None:
        base_masks = np.asarray(base_masks, bool)
        if base_masks.shape != frames.shape[:3]:
            raise ValueError('base masks must match frame geometry and count')
    if fallback == 'motion' and base_masks is None:
        raise ValueError('motion fallback requires explicit base_masks')
    indices = list(range(len(frames))) if frame_indices is None else list(frame_indices)
    if not indices or any(not isinstance(i, (int, np.integer)) or not 0 <= i < len(frames) for i in indices):
        raise ValueError('frame_indices must contain valid source indices')
    count, height, width = frames.shape[:3]
    scale = min(1, max_width / width)
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    images = np.stack([cv2.resize(frame.astype(np.float32), size, interpolation=cv2.INTER_AREA)
                       for frame in frames])
    scaling = np.diag([size[0] / width, size[1] / height, 1.0])
    matrices = scaling @ np.asarray(camera.matrices) @ np.linalg.inv(scaling)
    masks = np.zeros((len(indices), height, width), bool)
    diagnostics = []
    context = nullcontext
    for output_index, frame in enumerate(indices):
        started = time.perf_counter()
        score, evidence, _ = _evidence(images, matrices, frame, radius)
        if evidence_callback is not None:
            readonly_score = score.view()
            readonly_score.setflags(write=False)
            evidence_callback(frame, readonly_score)
        points = _positive_points(score, max_prompts)
        proposals, proposal_diagnostics, selected = [], [], []
        encode_seconds = decode_seconds = 0.0
        if len(points):
            if predictor is None:
                predictor, context = _load_predictor(checkpoint, config, repo)
            rgb = cv2.cvtColor(np.clip(np.rint(frames[frame]), 0, 255).astype(np.uint8), cv2.COLOR_BGR2RGB)
            native_score = cv2.resize(score, (width, height), interpolation=cv2.INTER_NEAREST_EXACT)
            with context():
                before = time.perf_counter()
                predictor.set_image(rgb)
                encode_seconds = time.perf_counter() - before
                before = time.perf_counter()
                for prompt_index, point in enumerate(points):
                    # Nearby negative prompts can force partial-object contours.
                    # Whole-mask world evidence supplies the rejection instead.
                    coords = _native_points(point[None], score.shape, (height, width))
                    labels = np.ones(1, np.int32)
                    predicted, qualities, _ = predictor.predict(point_coords=coords, point_labels=labels,
                                                                normalize_coords=True, multimask_output=True,
                                                                return_logits=True)
                    if (np.asarray(predicted).ndim != 3 or predicted.shape[1:] != (height, width)
                            or len(predicted) != len(qualities)
                            or not np.isfinite(predicted).all() or not np.isfinite(qualities).all()):
                        raise RuntimeError('SAM 2 returned malformed or non-finite native mask proposals')
                    for variant, (mask, quality) in enumerate(zip(predicted, qualities)):
                        threshold = getattr(predictor, 'mask_threshold', 0)
                        stability = int((mask > threshold + 1).sum()) / max(int((mask > threshold - 1).sum()), 1)
                        filtered, component_info = filter_world_components(mask > threshold, native_score)
                        px, py = np.rint(coords[0]).astype(int)
                        metadata = dict(prompt=prompt_index, variant=variant,
                                        points_xy=coords.tolist(), point_labels=labels.tolist(), stability=stability,
                                        prompt_inside=bool(filtered[py, px]), component_filter=component_info)
                        if proposal_callback is not None:
                            readonly_logits = mask.view()
                            readonly_logits.setflags(write=False)
                            proposal_callback(frame, len(proposals), readonly_logits,
                                              dict(metadata, mask_threshold=float(threshold)))
                        proposals.append((filtered, quality, metadata))
                decode_seconds = time.perf_counter() - before
            selected, proposal_diagnostics = select_proposals(proposals, score)
            for index in selected:
                masks[output_index] |= proposals[index][0]
                if object_callback is not None:
                    object_callback(frame, index, proposals[index][0], proposal_diagnostics[index])
        inferred_fallback = np.zeros((height, width), bool)
        if fallback == 'motion':
            inferred_fallback = _fallback_components(base_masks[frame], masks[output_index], score)
            masks[output_index] |= inferred_fallback
        status = ('no_screen_evidence' if not len(points) else
                  'accepted_objects' if selected else 'no_accepted_proposals')
        diagnostics.append(dict(frame=int(frame), status=status, evidence=evidence,
                                analysis_width=size[0], analysis_height=size[1],
                                prompt_count=len(points), proposal_count=len(proposals),
                                selected_proposals=selected, proposals=proposal_diagnostics,
                                fallback=fallback, fallback_pixels=int(inferred_fallback.sum()),
                                screen_fraction=float(masks[output_index].mean()),
                                base_pixels=int(base_masks[frame].sum()) if base_masks is not None else None,
                                image_encode_seconds=encode_seconds, mask_decode_seconds=decode_seconds,
                                total_seconds=time.perf_counter() - started))
        if progress is not None:
            progress(output_index + 1, len(indices))
    return masks, diagnostics
