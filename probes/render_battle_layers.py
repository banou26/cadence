#!/usr/bin/env python3
"""Assumption-enabled native layer-placement diagnostic, not accepted recovery.

Placement, instance grouping, depth and fallback mask extent are explicit inputs.
Missing background remains unknown. No inpainting or source-timestamp bypass.
"""
import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cadence.cels import TransformTrack
from cadence.camera import CameraPath
from cadence.io import load16
from cadence.transfer_cels import TransferDrawing, TransferLayer, TransferSceneRenderer, extract_transfer
from probes.render_exposure_control import start_encoder, verify_video
from tools.layered import finish_encoders


def translation(position):
    matrix = np.eye(3)
    matrix[:2, 2] = position
    return matrix


def sample_times(first, last, source_fps, output_fps, *, global_clock=False):
    """Sample only supported placement times, optionally on the full-shot clock."""
    first, last = Fraction(first), Fraction(last)
    source_fps, output_fps = Fraction(source_fps), Fraction(output_fps)
    if first < 0 or last < first or min(source_fps, output_fps) <= 0:
        raise ValueError('ordered nonnegative bounds and positive rates required')
    step = source_fps / output_fps
    origin = Fraction(0) if global_clock else first
    start = (first - origin) / step
    index = -(-start.numerator // start.denominator)
    times = []
    while origin + index * step <= last:
        times.append(origin + index * step)
        index += 1
    if not times:
        raise ValueError('placement interval contains no output sample')
    return times


def grouped_masks(masks, object_ids, groups):
    lookup = {int(value): slot for slot, value in enumerate(object_ids)}
    return np.stack([masks[[lookup[item] for item in group['member_track_ids']]].any(axis=0)
                     for group in groups])


def assign_coverage(masks, alpha, order):
    """Declared depth resolves overlaps; closest proposal owns tested extensions.

    This is an ownership prior, not recovered instance identity or hidden art.
    All foreground coverage goes to one group, never several doubled layers.
    """
    masks, alpha = np.asarray(masks), np.asarray(alpha)
    if (masks.ndim != 3 or masks.dtype != bool or alpha.shape != masks.shape[1:]
            or sorted(order) != list(range(len(masks))) or not np.isfinite(alpha).all()
            or np.any(alpha < 0) or np.any(alpha > 1)):
        raise ValueError('matching masks, bounded coverage and complete layer order required')
    distances = np.stack([cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 5)
                          for mask in masks])
    owner = np.argmin(distances, axis=0)
    for slot in order:
        owner[masks[slot]] = slot
    return np.stack([np.where(owner == slot, alpha, 0) for slot in range(len(masks))])


def background_drawing(image, background, background_known, alpha, camera):
    footprint = alpha > 0
    pixels = image.copy()
    pixels[footprint] = background[footprint]
    known = ~footprint | background_known
    return TransferDrawing(pixels, np.zeros(alpha.shape), known=known,
                           to_local=np.linalg.inv(camera))


def foreground_drawing(image, background, background_known, alpha, registration):
    q = 1 - alpha
    drawing, report = extract_transfer(image, q, background, background_known,
                                       np.ones(alpha.shape, bool), to_local=registration)
    # Extent is an explicit prototype assumption. Q=1 alone is not evidence of
    # transparency; here alpha=0 is a supplied extent declaration, not a fit.
    offset = drawing.offset.copy()
    known = drawing.known.copy()
    outside = alpha == 0
    offset[outside] = 0
    known[outside] = True
    report['declared_transparent_pixels'] = int(outside.sum())
    report['known_pixels_after_extent_declaration'] = int(known.sum())
    return TransferDrawing(offset, q, known=known, to_local=registration), report


def inferred_foreground_drawing(drawing, alpha, offset, support, failed):
    """Replace only invalid soft-edge placeholders, without promoting evidence."""
    alpha, offset, support, failed = map(np.asarray, (alpha, offset, support, failed))
    if (alpha.shape != drawing.known.shape or offset.shape != drawing.offset.shape
            or support.shape != alpha.shape or failed.shape != alpha.shape
            or support.dtype != bool or failed.dtype != bool
            or not np.isfinite(offset).all() or offset.min() < 0 or offset.max() > 255
            or not np.isfinite(alpha).all() or alpha.min() < 0 or alpha.max() > 1):
        raise ValueError('matching bounded inferred colors and explicit boolean support required')
    take = ~drawing.known & (alpha > 0) & (alpha < 1) & support & ~failed
    colors = drawing.offset.copy()
    colors[take] = offset[take]
    return TransferDrawing(colors, drawing.attenuation, known=drawing.known,
                           to_local=drawing.to_local, outside_known=drawing.outside_known), dict(
        inferred_offset_pixels=int(take.sum()), inferred_pixels_promoted_known=0,
        candidate_is_source_exact=False, inference_is_observed_background=False)


def declared_layer_order(placement):
    names = [group['name'] for group in placement['groups']]
    order = placement.get('depth_order', ['left_main', 'right', 'lower', 'left_edge', 'archer', 'central'])
    if len(set(names)) != len(names) or len(order) != len(names) or set(order) != set(names):
        raise ValueError('explicit depth order must contain every distinct group exactly once')
    return [names.index(name) for name in order]


def motion_fallbacks(placement, *, allow_static=False):
    """A failed placement estimate must not silently become a frozen character."""
    frozen = [group['name'] for group in placement['groups']
              if 'assumed_screen_reference' in group.get('interval_provenance', [])]
    if frozen and not allow_static:
        raise ValueError('unrecovered character placement for %s; diagnostic replay requires '
                         '--allow-static-motion-fallback' % ', '.join(frozen))
    return frozen


def load_inferred_colors(path, method, matte_path, manifest):
    report = json.loads(path.with_name('report.json').read_text())
    with path.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    if report.get('status') != 'complete' or report.get('artifact_sha256', {}).get(path.name) != digest:
        raise ValueError('inferred-color artifact requires a matching completed report')
    if matte_path is None:
        raise ValueError('inferred colors require their exact supplied matte')
    with matte_path.open('rb') as stream:
        matte_digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    with np.load(path, allow_pickle=False) as data:
        indices = data['source_indices']
        if (indices.shape != (1,) or indices.dtype.kind not in 'iu'
                or not 0 <= indices[0] < len(manifest)):
            raise ValueError('inferred-color archive must identify one native source')
        source = int(indices[0])
        item = manifest[source]
        if (str(data['matte_sha256'].item()) != matte_digest
                or str(data['source_pixel_sha256'].item()) != item['pixel_sha256']):
            raise ValueError('inferred colors differ from supplied source or matte')
        key = {'ml': 'offset_ml', 'alpha-source': 'offset_alpha_source'}[method]
        result = {name: data[name].copy() for name in ('alpha', 'inferred_support', 'failed_support')}
        result['offset'] = data[key].copy()
    if (result['offset'].shape != tuple(item['shape'])
            or result['alpha'].shape != tuple(item['shape'][:2])):
        raise ValueError('inferred-color geometry differs from native source')
    return {source: result}


def load_backgrounds(directory):
    result = {}
    for path in sorted(directory.glob('cohort-*.npz')):
        with np.load(path) as data:
            for slot, index in enumerate(data['source_indices']):
                result[int(index)] = (data['backgrounds'][slot].copy(), data['known'][slot].copy(),
                                      data['donor'][slot].copy())
    return result


def load_reference_atlas(path, camera_report, camera_report_sha256):
    """Read a completed source-bound atlas without changing candidate thresholds."""
    report_path = path.with_name('report.json')
    report = json.loads(report_path.read_text())
    with path.open('rb') as stream:
        artifact_hash = hashlib.file_digest(stream, 'sha256').hexdigest()
    matrices = np.asarray(camera_report['camera']['matrices'], np.float64)
    if (report.get('status') != 'complete'
            or report.get('source_manifest') != camera_report['source_manifest']
            or report.get('camera_report_sha256') != camera_report_sha256
            or report.get('camera_matrices_sha256') != hashlib.sha256(matrices.tobytes()).hexdigest()
            or report.get('artifact_sha256', {}).get(path.name) != artifact_hash):
        raise ValueError('reference atlas source/camera/artifact provenance differs')
    with np.load(path, allow_pickle=False) as data:
        required = {'reference', 'camera', 'donor', 'candidate_support', 'source_indices'}
        if not required.issubset(data.files):
            raise ValueError('reference atlas lacks per-donor candidate support')
        reference, camera = data['reference'], data['camera']
        donors, candidates, indices = data['donor'], data['candidate_support'], data['source_indices']
    minimum_support = report.get('parameters', {}).get('minimum_support')
    if (reference.shape != (3, 3) or not np.array_equal(camera, matrices)
            or donors.ndim != 2 or min(donors.shape) < 1 or donors.dtype.kind not in 'iu'
            or indices.ndim != 1 or indices.dtype.kind not in 'iu' or not len(indices)
            or np.any(np.diff(indices.astype(np.int64)) <= 0) or indices.min() < 0 or indices.max() >= len(matrices)
            or candidates.shape != (len(indices), *donors.shape) or candidates.dtype.kind not in 'iu'
            or not isinstance(minimum_support, int) or minimum_support < 2
            or np.any((candidates > 0) & (candidates < minimum_support))
            or not np.isin(donors, np.r_[-1, indices]).all()):
        raise ValueError('malformed reference atlas geometry, source indices or support counts')
    CameraPath.from_matrices(reference[None])
    for slot, donor in enumerate(indices):
        if np.any((donors == donor) & (candidates[slot] == 0)):
            raise ValueError('reference winner lacks its corresponding candidate support')
    return dict(reference=reference, donor=donors, source_indices=indices,
                candidate_known=candidates > 0, archive_sha256=artifact_hash,
                minimum_support=minimum_support,
                report_sha256=hashlib.sha256(report_path.read_bytes()).hexdigest())


def direct_background(images, matrices, target_camera, source, alpha, plate_known, donor_map, donor_known,
                      *, reference_atlas=None):
    """Sample selected original backgrounds once, without a prewarped RGB plate.

    Complete transported candidate AND native donor footprints are required.
    An optional original reference atlas retains alternatives across winner-map
    boundaries. Preferred winners are tried first, then ordered whole donors;
    different donors are never averaged. Extent remains a declared assumption.
    """
    shape = alpha.shape
    options = dict(dsize=shape[::-1], flags=cv2.INTER_LINEAR,
                   borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    matrix = target_camera @ np.linalg.inv(matrices[source])
    pixels = cv2.warpAffine(images[source], matrix[:2], **options)
    ones = np.ones(shape, np.float32)
    known = cv2.warpAffine(ones, matrix[:2], **options) == 1
    active = cv2.warpAffine(alpha, matrix[:2], **options) > 0
    pixels[active] = 0
    known[active] = False
    if reference_atlas is None:
        preferred = None
        available = [(int(donor), plate_known & (donor_map == donor))
                     for donor in np.unique(donor_map[plate_known])]
        selection_transform = matrix
    else:
        selection_transform = target_camera @ np.linalg.inv(reference_atlas['reference'])
        preferred = cv2.warpAffine(reference_atlas['donor'].astype(np.float64), selection_transform[:2], shape[::-1],
                                   flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=-1)
        available = list(zip(map(int, reference_atlas['source_indices']), reference_atlas['candidate_known']))
    selected_donor = np.full(shape, -1, np.int32)
    complete_cache, placements = {}, {}
    for fallback in range(2 if preferred is not None else 1):
        for donor, candidate_known in available:
            pending = active & ~known
            if preferred is not None and not fallback:
                pending &= preferred == donor
            if not pending.any():
                continue
            if donor not in complete_cache:
                if donor < 0 or donor not in images or donor not in donor_known:
                    raise ValueError('observed atlas references an unavailable original donor or native support')
                native_support = np.asarray(donor_known[donor])
                if native_support.shape != shape or native_support.dtype != bool:
                    raise ValueError('direct donors require matching native-coordinate support')
                supported = cv2.warpAffine(candidate_known.astype(np.float32), selection_transform[:2], **options) == 1
                placement = target_camera @ np.linalg.inv(matrices[donor])
                supported &= cv2.warpAffine(native_support.astype(np.float32), placement[:2], **options) == 1
                complete_cache[donor], placements[donor] = supported, placement
            take = pending & complete_cache[donor]
            selected_donor[take], known[take] = donor, True
    # Resolve all donor preferences before touching RGB; each selected original
    # raster is then sampled once and writes a disjoint set of output pixels.
    counts = {}
    for donor in np.unique(selected_donor[selected_donor >= 0]):
        take = selected_donor == donor
        sampled = cv2.warpAffine(images[int(donor)], placements[int(donor)][:2], **options)
        pixels[take] = sampled[take]
        counts[int(donor)] = int(take.sum())
    pixels[~known] = 0
    return pixels, known, counts


def supplied_alpha(matte, source, coarse):
    """Prefer supplied complete candidate; otherwise show the coarse hypothesis."""
    if matte is None:
        return coarse.astype(np.float32), dict(mode='coarse_union_extent_assumption')
    with np.load(matte) as data:
        if source not in data['source_indices']:
            return coarse.astype(np.float32), dict(mode='coarse_union_extent_assumption')
        alpha = data['alpha'].copy()
        if alpha.ndim != 2 or alpha.shape != coarse.shape:
            raise ValueError('shared matte must match native source geometry')
        known = np.isfinite(alpha)
        result = np.where(known, alpha, coarse).astype(np.float32)
        return result, dict(mode='supplied_alpha_with_explicit_coarse_unknown_fallback',
                            supplied_pixels=int(known.sum()), assumed_pixels=int((~known).sum()))


def panel(source, candidate, output, *, inferred_colors=False):
    images = [cv2.resize(item, (960, 540), interpolation=cv2.INTER_AREA)
              for item in (source, candidate)]
    header = np.zeros((56, 1920, 3), np.uint8)
    label = ('Registered placement | inferred edge colors, NOT recovered' if inferred_colors else
             'Registered placement | experimental contours / depth')
    for x, label in [(12, 'Source exposures'), (972, label)]:
        cv2.putText(header, label, (x, 23), cv2.FONT_HERSHEY_SIMPLEX, .55,
                    (235, 235, 235), 1, cv2.LINE_AA)
    cv2.putText(header, 'Output %d | unknown background is not inpainted | NOT quality accepted' % output,
                (12, 47), cv2.FONT_HERSHEY_SIMPLEX, .45, (200, 200, 200), 1, cv2.LINE_AA)
    return np.vstack([header, np.hstack(images)])


def produce(args):
    if args.out.exists():
        raise ValueError('choose a new output directory')
    placement = json.loads(args.placement.read_text())
    frozen_groups = motion_fallbacks(placement, allow_static=getattr(args, 'allow_static_motion_fallback', False))
    atlas_path = getattr(args, 'reference_atlas', None)
    if atlas_path is not None and (not args.direct_background or atlas_path.resolve().parent != args.backgrounds.resolve()):
        raise ValueError('a reference atlas requires direct sampling from its own background directory')
    input_paths = [args.placement, args.camera, args.masks, *sorted(args.backgrounds.glob('cohort-*.npz'))]
    color_path = getattr(args, 'inferred_colors', None)
    color_method = getattr(args, 'inferred_color_method', 'ml')
    if color_path is not None:
        input_paths.extend([color_path, color_path.with_name('report.json')])
    if args.matte is not None:
        input_paths.append(args.matte)
    if args.direct_background:
        if args.donor_support is None:
            raise ValueError('direct sampling requires --donor-support with native observation support')
        input_paths.extend([args.donor_support, args.donor_support.with_name('report.json')])
    if atlas_path is not None:
        input_paths.extend([atlas_path, atlas_path.with_name('report.json')])
    input_hashes = {}
    for path in input_paths:
        with path.open('rb') as stream:
            input_hashes[str(path.resolve())] = hashlib.file_digest(stream, 'sha256').hexdigest()
    first, last = placement['valid_interval_source_units']
    groups = placement['groups']
    names = [group['name'] for group in groups]
    order = declared_layer_order(placement)
    camera_report = json.loads(args.camera.read_text())
    if camera_report.get('status') != 'complete':
        raise ValueError('a completed source-bound camera control is required')
    matrices = np.asarray(camera_report['camera']['matrices'])
    inferred_colors = (load_inferred_colors(color_path, color_method, args.matte, camera_report['source_manifest'])
                       if color_path is not None else {})
    donor_known, reference_atlas = {}, None
    if args.direct_background:
        support_report = json.loads(args.donor_support.with_name('report.json').read_text())
        if (support_report.get('status') != 'complete'
                or support_report['source_manifest'] != camera_report['source_manifest']
                or support_report['archive_sha256'] != input_hashes[str(args.donor_support.resolve())]):
            raise ValueError('native donor support source/artifact binding differs')
        with np.load(args.donor_support) as data:
            if not np.array_equal(data['full_camera'], matrices):
                raise ValueError('native donor support camera differs')
            support, indices = data['native_known'], data['source_indices']
            shape = tuple(camera_report['source_manifest'][0]['shape'][:2])
            if (indices.ndim != 1 or indices.dtype.kind not in 'iu' or not len(indices)
                    or len(np.unique(indices)) != len(indices) or indices.min() < 0 or indices.max() >= len(matrices)
                    or support.shape != (len(indices), *shape) or support.dtype != bool):
                raise ValueError('malformed native donor support geometry or index set')
            donor_known = {int(index): mask for index, mask in zip(indices, support)}
        if atlas_path is not None:
            reference_atlas = load_reference_atlas(atlas_path, camera_report, input_hashes[str(args.camera.resolve())])
            if any(int(index) not in donor_known for index in reference_atlas['source_indices']):
                raise ValueError('reference atlas candidates lack corresponding native donor support')
            atlas_report = json.loads(atlas_path.with_name('report.json').read_text())
            for path in args.backgrounds.glob('cohort-*.npz'):
                if atlas_report['artifact_sha256'].get(path.name) != input_hashes[str(path.resolve())]:
                    raise ValueError('background cohort differs from its reference atlas producer')
    source = Path(camera_report['source'])
    with np.load(args.masks) as data:
        all_masks = data['object_masks']
        ids, indices = data['object_ids'], data['source_indices'].tolist()
    background = load_backgrounds(args.backgrounds)
    images, alphas, per_group, coverage_report = {}, {}, {}, {}
    for index in range(first, last + 1):
        raw = load16(str(source / f'f{index:05d}.png'))
        manifest = camera_report['source_manifest'][index]
        if hashlib.sha256(raw.tobytes()).hexdigest() != manifest['pixel_sha256']:
            raise ValueError('source changed since camera control')
        images[index] = raw.astype(np.float32) / 257
        masks = grouped_masks(all_masks[indices.index(index)], ids, groups)
        alphas[index], coverage_report[index] = supplied_alpha(args.matte, index, masks.any(axis=0))
        if index in inferred_colors and not np.array_equal(inferred_colors[index]['alpha'], alphas[index]):
            raise ValueError('inferred colors were fitted with different coverage')
        per_group[index] = assign_coverage(masks, alphas[index], order)
    del all_masks
    shape = images[first].shape[:2]
    camera = TransformTrack(np.arange(first, last + 1), matrices[first:last + 1])
    stationary = TransformTrack([first, last], [np.eye(3), np.eye(3)])
    if args.direct_background:
        donor_ids = set()
        for index in range(first, last + 1):
            _, known, donors = background[index]
            donor_ids.update(int(value) for value in np.unique(donors[known]))
        if reference_atlas is not None:
            donor_ids.update(map(int, reference_atlas['source_indices']))
        for index in sorted(donor_ids - images.keys()):
            raw = load16(str(source / camera_report['source_manifest'][index]['name']))
            if hashlib.sha256(raw.tobytes()).hexdigest() != camera_report['source_manifest'][index]['pixel_sha256']:
                raise ValueError('original background donor changed since camera control')
            images[index] = raw.astype(np.float32) / 257
    drawings = [background_drawing(images[index], *background[index][:2], alphas[index], matrices[index])
                for index in range(first, last + 1)]
    layers = [TransferLayer('background', drawings, np.arange(first, last + 1),
                            np.arange(len(drawings)), stationary, space='world')]
    extraction = {}
    for slot in order:
        group = groups[slot]
        motion = TransformTrack(group['motion_times'], [translation(p) for p in group['positions_xy']])
        drawings, reports = [], []
        for index in group['exposure_times']:
            index = int(index)
            registration = np.linalg.inv(motion.at(index))
            drawing, report = foreground_drawing(images[index], *background[index][:2],
                per_group[index][slot], registration)
            if index in inferred_colors:
                candidate = inferred_colors[index]
                drawing, inference = inferred_foreground_drawing(drawing, per_group[index][slot],
                    candidate['offset'], candidate['inferred_support'], candidate['failed_support'])
                report.update(inference)
            drawings.append(drawing)
            reports.append(dict(source=index, **report))
        layers.append(TransferLayer(group['name'], drawings, group['exposure_times'],
                                    np.arange(len(drawings)), motion))
        extraction[group['name']] = reports
    renderer = TransferSceneRenderer(shape, camera, layers[1:] if args.direct_background else layers)
    global_clock = getattr(args, 'global_output_clock', False)
    times = sample_times(first, last, args.source_fps, args.fps, global_clock=global_clock)
    args.out.mkdir(parents=True)
    producer_names = ['probes/render_battle_layers.py', 'cadence/transfer_cels.py',
                      'cadence/cels.py', 'cadence/camera.py', 'probes/render_exposure_control.py']
    hashes = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in producer_names}
    for name in producer_names:
        destination = args.out / 'producer' / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes((ROOT / name).read_bytes())
    report = dict(status='running', quality_accepted=False, artifact_free_target_met=False,
        scope='Assumption-enabled full-frame native placement and contour diagnostic',
        input_placement=str(args.placement.resolve()), placement_sha256=hashlib.sha256(args.placement.read_bytes()).hexdigest(),
        placement_assumptions=placement, depth_order=[layer.name for layer in layers],
        unrecovered_static_motion_groups=frozen_groups,
        static_motion_fallback_explicitly_allowed=bool(frozen_groups),
        frame_layer_names=[layer.name for layer in renderer.layers],
        external_background_canvas=bool(args.direct_background),
        native_donor_support=str(args.donor_support.resolve()) if args.direct_background else None,
        reference_atlas=str(atlas_path.resolve()) if atlas_path is not None else None,
        reference_atlas_selection=('transported preferred winner, then earliest fully supported candidate; no RGB blend'
                                   if reference_atlas is not None else None),
        ownership='supplied depth for overlap; closest coarse proposal for exterior coverage',
        inferred_colors=str(color_path.resolve()) if color_path is not None else None,
        inferred_color_method=color_method if color_path is not None else None,
        inferred_color_policy='unknown soft-edge offset placeholders only; no known support promotion',
        source=str(source), source_manifest=camera_report['source_manifest'],
        source_fps=str(args.source_fps), output_fps=str(args.fps), start_source_time=str(times[0]),
        global_output_clock=global_clock, valid_interval_source_units=[first, last],
        camera=camera_report['camera'], contour_coverage=coverage_report,
        extraction=extraction, code_sha256=hashes, frame_ledger=[], exports={},
        input_sha256=input_hashes,
        background=str(args.backgrounds.resolve()), missing_background='unknown, black diagnostic placeholder',
        background_sampling=('one direct original-donor warp into output; complete reference candidate and native donor footprints'
            if reference_atlas is not None else 'one direct original-donor warp into output; complete cohort selection and native donor footprints'
            if args.direct_background else
            'Observed plate is prewarped to source coordinates, then warped to output; not a single raw-donor sample'),
        background_complement_is_world='explicit prototype assumption, not measured',
        opaque_source_rgb_preserved=True, original_rgb_denoised=False,
        source_timestamp_bypass=False, drawing_crossfade=False, geometry_model='translation only per supplied group')
    report_path = args.out / 'report.json'
    processes, commands, digests = [], {}, {}
    outputs = [('candidate-rgb8.mp4', shape[::-1], True),
               ('candidate-preview.mp4', shape[::-1], False), ('comparison.mp4', (1920, 596), False)]
    try:
        for name, size, rgb in outputs:
            process, commands[name] = start_encoder(args.out / name, size, args.fps, rgb=rgb)
            processes.append(process)
            digests[name] = hashlib.sha256()
        for output, time in enumerate(times):
            donor = time.numerator // time.denominator
            options, background_counts = {}, {}
            if args.direct_background:
                canvas, canvas_known, background_counts = direct_background(images, matrices,
                    camera.at(float(time)), donor, alphas[donor], *background[donor][1:], donor_known,
                    reference_atlas=reference_atlas)
                options.update(canvas=canvas, canvas_known=canvas_known)
            result = renderer.render(float(time), require_complete=False, **options)
            pixels = np.rint(result.image).astype(np.uint8)
            original = np.rint(images[donor]).astype(np.uint8)
            comparison = panel(original, pixels, output, inferred_colors=color_path is not None)
            for process, (name, _, _), array in zip(processes, outputs, (pixels, pixels, comparison)):
                process.stdin.write(array.tobytes())
                digests[name].update(array.tobytes())
            report['frame_ledger'].append(dict(output=output, source_time=str(time), donor=donor,
                drawing_indices=list(result.drawing_indices), transforms=[m.tolist() for m in result.transforms],
                direct_background_donor_counts=background_counts,
                unknown_pixels=int((~result.known).sum()), clipped_pixels=int(result.clipped.sum())))
            if output in (0, 3, 6, 12, len(times) - 1):
                cv2.imwrite(str(args.out / f'review-{output:03d}.png'), comparison)
                cv2.imwrite(str(args.out / f'unknown-{output:03d}.png'), (~result.known).astype(np.uint8) * 255)
            print('rendered %d/%d; unknown %d' % (output + 1, len(times), (~result.known).sum()), flush=True)
        finish_encoders(processes)
        processes.clear()
        for name, _, rgb in outputs:
            report['exports'][name] = verify_video(args.out / name, args.fps, len(times),
                                                   digests[name].hexdigest() if rgb else None)
        if any(hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != value for name, value in hashes.items()):
            raise ValueError('producer changed during rendering')
        for path, expected in input_hashes.items():
            with Path(path).open('rb') as stream:
                if hashlib.file_digest(stream, 'sha256').hexdigest() != expected:
                    raise ValueError('input changed during rendering: ' + path)
        report.update(status='complete', encoder_commands=commands, output_frames=len(times))
    except BaseException as error:
        report.update(status='failed', error=str(error))
        raise
    finally:
        if processes:
            finish_encoders(processes)
        report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--placement', type=Path, default=Path('work/placement/battle-reference-v1/report.json'))
    parser.add_argument('--allow-static-motion-fallback', action='store_true',
                        help='explicitly replay unresolved frozen characters in a rejected diagnostic')
    parser.add_argument('--camera', type=Path, default=Path('work/video-review/exposure-control-v1/street-busy/report.json'))
    parser.add_argument('--masks', type=Path, default=Path('work/shot-masks/street0-11-joint-expanded-v3/object-tracks.npz'))
    parser.add_argument('--backgrounds', type=Path, required=True)
    parser.add_argument('--matte', type=Path)
    parser.add_argument('--inferred-colors', type=Path,
                        help='optional source-bound soft-edge color control; remains inferred, not known')
    parser.add_argument('--inferred-color-method', choices=['ml', 'alpha-source'], default='ml')
    parser.add_argument('--direct-background', action='store_true')
    parser.add_argument('--donor-support', type=Path)
    parser.add_argument('--reference-atlas', type=Path,
                        help='optional reference-support.npz from the background directory; retain supported alternate donors')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--source-fps', type=Fraction, default=Fraction(24000, 1001))
    parser.add_argument('--fps', type=Fraction, default=Fraction(60))
    parser.add_argument('--global-output-clock', action='store_true',
                        help='align supported samples to the full-shot 60 fps grid instead of the interval start')
    args = parser.parse_args()
    if min(args.source_fps, args.fps) <= 0:
        parser.error('positive frame rates required')
    cv2.setNumThreads(4)
    produce(args)


if __name__ == '__main__':
    main()
