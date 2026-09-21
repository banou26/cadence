"""Evaluation-only, hand-reviewed source witnesses. Never import this into inference.

These sparse positives and negatives are not whole-clip ground truth. Region IDs
are meaningful only for the pinned originals and flat-region producer below.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

import reconstruct
from compare_layers import digest, picture, require, review_outputs, verify
from layer_files import state_paths
from result_paths import validate_result_directory


ROOT = Path(__file__).resolve().parents[1]
LAYERS = ROOT/'test/out/layers-market-pan'
SOURCE_SHA256 = {
    53: 'c5c0bddc51d321def943233d8afb49917b2bf80c1e9fa19975a4645489f91a39',
    56: '9d9ef4eb1684c7d59b0d2864d5a4b6ce85597bfb2c7e1d3c1607121878a9e943',
    63: '9a5382cfb939fa8500dc787761612a31c467df66f620ccfb0a74a25643f90a0e',
}
FLAT_REGIONS_SHA256 = 'bc01ae7ede0ca193e67d8186340deb5686119e03ec69753b232c10124874596c'
FROZEN_RECEIPT_SHA256 = 'c0b7fba7dbf9b2001ea6a2a0d39d14a2f20df9f7c348569782dfbd4b8f4d513a'
REGRESSION_RECEIPT_SHA256 = '81b7e5f1e2980e1d629370a211a4b3360d464ab4d0738441be9dca182eb47044'
REGRESSION_SOURCE_SHA256 = {
    99: '4921309ad5b2e6b2c45245515b8871dd2bd63dcee053519877015c03b0dc84e2',
}
CONTROLS = (
    dict(name='sleeve-f63', frame=63, layer=3, state=10, expected='foreground',
         region=6005, region_pixels=418, population='whole_region', point=[1725, 600]),
    dict(name='connecting-ink-f63', frame=63, layer=3, state=10, expected='foreground',
         population='point', point=[1724, 587]),
    dict(name='sleeve-f56', frame=56, layer=3, state=8, expected='foreground',
         region=5745, region_pixels=428, population='whole_region'),
    dict(name='collar-f56', frame=56, layer=3, state=8, expected='foreground',
         region=5114, region_pixels=62, population='whole_region'),
    dict(name='negative-space-f56', frame=56, layer=3, state=8, expected='background',
         region=2402, region_pixels=15988, population='guarded_source_box',
         evaluated_pixels=3508, point=[1864, 572]),
    dict(name='clipped-background-f53', frame=53, layer=3, state=5, expected='background',
         region=6861, region_pixels=112, population='guarded_source_box', evaluated_pixels=112,
         review_note='User-identified bottom-right background patch; later originals reveal exterior background context.'),
)
REGRESSION_CONTROLS = (
    dict(name='gray-object-boundary-f99', frame=99, layer=1, state=43, expected='foreground',
         population='point', point=[275, 874], reviewed_ownership='foreground_edge',
         review_note='Visible boundary of the carried gray object, not snow.'),
    dict(name='snow-beside-coat-f99', frame=99, layer=1, state=43, expected='background',
         population='point', point=[561, 876],
         review_note='Snow beside the coat; correct removal exposes stale foreground in the plate.'),
    dict(name='awning-behind-head-f99', frame=99, layer=1, state=43, expected='background',
         population='point', point=[297, 683],
         review_note='Awning behind the character; correct removal exposes stale foreground in the plate.'),
)


def population_of(regions, control, source_box):
    """Resolve a fixed witness, never infer a population from candidate output."""
    if control['population'] == 'point':
        result = np.zeros(regions.shape, bool)
        x, y = control['point']
        require(0 <= x < regions.shape[1] and 0 <= y < regions.shape[0], 'witness point outside source')
        result[y, x] = True
        return result
    result = regions == control['region']
    require(int(result.sum()) == control['region_pixels'], 'reviewed flat region changed')
    if 'point' in control:
        x, y = control['point']
        require(bool(result[y, x]), 'reviewed point no longer belongs to its region')
    if control['population'] == 'guarded_source_box':
        x, y, width, height = source_box
        inside = np.zeros(regions.shape, bool)
        inside[y:y+height, x:x+width] = True
        result &= inside
    else:
        require(control['population'] == 'whole_region', 'unknown evaluation population')
    if 'evaluated_pixels' in control:
        require(int(result.sum()) == control['evaluated_pixels'], 'reviewed clipped population changed')
    return result


def score_population(alpha, population, expected):
    require(alpha.dtype == np.uint16 and alpha.shape == population.shape and population.dtype == bool,
            'matching uint16 alpha and bool evaluation population required')
    require(expected in ('foreground', 'background'), 'expected ownership must be foreground or background')
    count = int(population.sum())
    present, opaque = int((alpha[population] > 0).sum()), int((alpha[population] == 65535).sum())
    return dict(pixels=count, present_pixels=present, opaque_pixels=opaque,
        foreground_seen=present if expected == 'foreground' else None,
        foreground_missing=count-present if expected == 'foreground' else None,
        background_wrong=present if expected == 'background' else None)


def place_alpha(destination, alpha, x, y):
    require(destination.dtype == alpha.dtype == np.uint16 and destination.ndim == alpha.ndim == 2,
            'uint16 alpha planes required')
    height, width = destination.shape
    h, w = alpha.shape
    left, top, right, bottom = max(0, x), max(0, y), min(width, x+w), min(height, y+h)
    if right > left and bottom > top:
        target = destination[top:bottom, left:right]
        np.maximum(target, alpha[top-y:bottom-y, left-x:right-x], out=target)


def manifest_alpha(manifest_path, frame, layer_id, shape):
    manifest_path = Path(manifest_path).resolve()
    scene = json.loads(manifest_path.read_bytes())
    require(scene['size'] == [shape[1], shape[0]] and 0 <= frame < scene['frames'],
            'candidate frame geometry differs from source witnesses')
    layers = [layer for layer in scene['layers'] if layer['layer'] == layer_id]
    require(len(layers) == 1, 'reviewed layer identity must be unique and present')
    layer = layers[0]
    places = [place for place in layer['placements'] if place['frame'] == frame]
    require(len(places) <= 1, 'duplicate layer placement in source frame')
    alpha = np.zeros(shape, np.uint16)
    bindings = {str(manifest_path): digest(manifest_path)}
    if places:
        place = places[0]
        paths = state_paths(manifest_path.parent, layer)
        state_path = paths[place['state']]
        state = picture(state_path, 4)
        bindings[str(state_path)] = digest(state_path)
        place_alpha(alpha, state[..., 3], place['x'], place['y'])
    return alpha, bindings


def frozen_witnesses(receipt_path):
    """Recover definitions, not old alpha, from the authenticated completed judge."""
    receipt_path = Path(receipt_path).resolve()
    require(digest(receipt_path) == FROZEN_RECEIPT_SHA256, 'frozen witness receipt changed')
    receipt = json.loads(receipt_path.read_bytes())
    require(receipt['status'] == 'complete_sparse_source_ownership_evaluation',
            'completed witness receipt required')
    require({int(k): v for k, v in receipt['source_sha256'].items()} == SOURCE_SHA256,
            'frozen witness source hashes changed')
    require(receipt['flat_region_producer_sha256'] == FLAT_REGIONS_SHA256,
            'frozen flat-region producer changed')
    rows = []
    for control in CONTROLS:
        found = [row for row in receipt['evaluations'] if row['name'] == control['name']]
        require(len(found) == 1 and all(found[0].get(key) == value for key, value in control.items()),
                'frozen witness definition changed')
        box = found[0]['guarded_source_box']
        require(len(box) == 4 and all(type(v) is int for v in box)
                and box[0] >= 0 and box[1] >= 0 and box[2] > 0 and box[3] > 0,
                'invalid frozen witness source box')
        rows.append(dict(control, frozen_source_box=list(box), review_cohort='original-six'))
    return rows, receipt


def regression_witnesses(receipt_path):
    """The three later point labels are evaluation-only, never inferred from masks."""
    receipt_path = Path(receipt_path).resolve()
    require(digest(receipt_path) == REGRESSION_RECEIPT_SHA256, 'reviewed regression receipt changed')
    receipt = json.loads(receipt_path.read_bytes())
    require(receipt['status'] == 'complete_frame99_regression_diagnostic' and receipt['frame'] == 99,
            'reviewed frame99 receipt required')
    rows = []
    for control in REGRESSION_CONTROLS:
        found = [row for row in receipt['regions'] if row['source_xy'] == control['point']]
        require(len(found) == 1 and found[0]['expected_witness_ownership']
                == control.get('reviewed_ownership', control['expected']),
                'reviewed point ownership changed')
        rows.append(dict(control, frozen_source_box=None, review_cohort='frame99-three-points'))
    return rows


def run_current(shot, root=LAYERS, *, manifests=(), output=None, include_regression=True):
    """Score current alpha using retained witnesses; deleted guarded files are unnecessary."""
    shot, root = Path(shot).resolve(), Path(root).resolve()
    output = validate_result_directory(root/'diagnostics' if output is None else output)
    require(output.is_dir(), 'reuse the existing diagnostics directory')
    witness_path = root/'diagnostics/source-ownership-controls.json'
    controls, historical = frozen_witnesses(witness_path)
    bindings = {str(witness_path): FROZEN_RECEIPT_SHA256}
    hashes = dict(SOURCE_SHA256)
    regression_path = None
    if include_regression:
        regression_path = root/'diagnostics/source-composite-regression.json'
        controls.extend(regression_witnesses(regression_path))
        hashes.update(REGRESSION_SOURCE_SHA256)
        bindings[str(regression_path)] = REGRESSION_RECEIPT_SHA256
    producer = Path(reconstruct.__file__).resolve()
    require(digest(producer) == FLAT_REGIONS_SHA256, 'flat-region producer differs from reviewed controls')
    for name in ('source_ownership_controls.py', 'test_source_ownership_controls.py', 'reconstruct.py',
                 'compare_layers.py', 'layer_files.py', 'support_diagnostic.py', 'result_paths.py'):
        path = Path(__file__).with_name(name).resolve()
        bindings[str(path)] = digest(path)
    candidates, labels = [], set()
    for path in manifests or (root/'aligned/layers.json',):
        path = Path(path).resolve()
        require(path.stem not in labels, 'candidate manifest labels must be unique')
        scene = json.loads(path.read_bytes())
        require(scene['shot'] == shot.name and type(scene['frames']) is int
                and scene['frames'] > max(hashes), 'candidate shot or frame roster differs')
        candidates.append((path.stem, path))
        labels.add(path.stem)
        bindings[str(path)] = digest(path)
    evaluations, summaries = [], {}
    for frame, checksum in hashes.items():
        path = shot/f'f{frame:05d}.png'
        require(digest(path) == checksum, 'source original differs from reviewed witnesses')
        bindings[str(path)] = checksum
        original = picture(path, 3)
        require(original.dtype == np.uint16, 'reviewed source16 original required')
        previous_threads = cv2.getNumThreads()
        try:
            cv2.setNumThreads(1)
            _, regions, _ = reconstruct.flat_regions(original)
        finally:
            cv2.setNumThreads(previous_threads)
        frame_controls = [row for row in controls if row['frame'] == frame]
        maps = {}
        for label, manifest in candidates:
            for lid in {row['layer'] for row in frame_controls}:
                alpha, bound = manifest_alpha(manifest, frame, lid, original.shape[:2])
                maps[label, lid] = alpha
                bindings.update(bound)
        for control in frame_controls:
            box = control['frozen_source_box'] or [0, 0, original.shape[1], original.shape[0]]
            require(box[0] + box[2] <= original.shape[1] and box[1] + box[3] <= original.shape[0],
                    'frozen witness box lies outside its source')
            population = population_of(regions, control, box)
            scores = {label: score_population(maps[label, control['layer']], population, control['expected'])
                      for label, _ in candidates}
            evaluations.append(dict(control, scores=scores))
            for label, score in scores.items():
                key = control['review_cohort']
                total = summaries.setdefault(label, {}).setdefault(key,
                    dict(foreground_pixels=0, foreground_present=0, foreground_missing=0,
                         background_pixels=0, background_wrong=0))
                if control['expected'] == 'foreground':
                    total['foreground_pixels'] += score['pixels']
                    total['foreground_present'] += score['foreground_seen']
                    total['foreground_missing'] += score['foreground_missing']
                else:
                    total['background_pixels'] += score['pixels']
                    total['background_wrong'] += score['background_wrong']
    verify(bindings)
    name = 'current-source-ownership-controls.json'
    destination = review_outputs(output, (name,), bindings)[name]
    missing = sorted(path for path in historical.get('input_bindings', {}) if not Path(path).exists())
    report = dict(status='complete_current_sparse_source_ownership_evaluation',
        evaluations=evaluations, summaries=summaries, source_sha256=hashes,
        flat_region_producer_sha256=FLAT_REGIONS_SHA256, input_bindings=bindings,
        provenance=dict(frozen_witness_receipt=str(witness_path),
            frozen_witness_receipt_sha256=FROZEN_RECEIPT_SHA256,
            regression_review_receipt=None if regression_path is None else str(regression_path),
            population_definitions='Original six definitions and exact source boxes authenticated from the retained completed evaluator receipt. Later point labels authenticated from the reviewed frame99 diagnostic.',
            historical_masks_reconstructed=False, historical_scores_copied=False,
            historical_ancestry_reverified=False, missing_historical_inputs=missing,
            limitation='Owner deleted root-level guarded ancestry. The retained witness bytes, source originals, flat-region producer, and current candidate alpha are verified; deleted historical masks and their inference run cannot be independently reverified here.'),
        scope=dict(evaluation_only=True, hand_reviewed_witnesses=True, used_as_inference_seeds=False,
            whole_clip_ground_truth=False, plate_used=False, inference_executed=False,
            original_populations_unchanged=True, quality_claim=False))
    destination.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    return report


def run(shot, guarded_root=LAYERS, *, manifests=(), output=None, anchored_diagnostics=True):
    shot, guarded_root = Path(shot).resolve(), Path(guarded_root).resolve()
    output = validate_result_directory(guarded_root/'diagnostics' if output is None else output)
    require(output.is_dir(), 'reuse the existing diagnostics directory; no new result folders')
    producer = Path(reconstruct.__file__).resolve()
    require(digest(producer) == FLAT_REGIONS_SHA256, 'flat-region producer differs from reviewed controls')
    bindings = {str(producer): FLAT_REGIONS_SHA256}
    receipt_path, guarded_manifest = guarded_root/'guarded-report.json', guarded_root/'guarded-layers.json'
    receipt, scene = [json.loads(path.read_bytes()) for path in (receipt_path, guarded_manifest)]
    require(scene['shot'] == shot.name == 'market-pan', 'reviewed shot differs')
    require(receipt['output_bindings'].get(str(guarded_manifest)) == digest(guarded_manifest),
            'guarded reference differs from its source receipt')
    for path in (receipt_path, guarded_manifest, *[Path(__file__).with_name(name).resolve() for name in (
            'source_ownership_controls.py', 'test_source_ownership_controls.py',
            'compare_layers.py', 'plate_alpha.py', 'layer_files.py', 'support_diagnostic.py', 'result_paths.py')]):
        bindings[str(path)] = digest(path)
    candidates = [('guarded', guarded_manifest)]
    for path in manifests:
        path = Path(path).resolve()
        require(path != guarded_manifest, 'guarded baseline already included')
        require(path.stem not in {name for name, _ in candidates} | {'source-anchored'},
                'candidate manifest names must be unique and not use reserved diagnostic labels')
        candidate_scene = json.loads(path.read_bytes())
        require(candidate_scene['shot'] == scene['shot'] and candidate_scene['frames'] == scene['frames']
                and candidate_scene['size'] == scene['size'], 'candidate source fields differ from reviewed shot')
        candidates.append((path.stem, path))
    source_data, populations, boxes = {}, {}, {}
    for frame in SOURCE_SHA256:
        source = shot/f'f{frame:05d}.png'
        require(digest(source) == SOURCE_SHA256[frame], 'source original differs from reviewed controls')
        bindings[str(source)] = SOURCE_SHA256[frame]
        original = picture(source, 3)
        previous_threads = cv2.getNumThreads()
        try:
            cv2.setNumThreads(1)
            _, regions, _ = reconstruct.flat_regions(original)
        finally:
            cv2.setNumThreads(previous_threads)
        source_data[frame] = (original, regions)
    for control in CONTROLS:
        layer = next(layer for layer in scene['layers'] if layer['layer'] == control['layer'])
        diagnostic = next(layer for layer in receipt['layers'] if layer['layer'] == control['layer'])['geometry']['runs'][control['state']]
        require(diagnostic['home'] == control['frame'], 'reviewed source-state association changed')
        path = state_paths(guarded_root, layer)[control['state']]
        require(receipt['output_bindings'].get(str(path)) == digest(path), 'reviewed guarded drawing changed')
        bindings[str(path)] = digest(path)
        state = picture(path, 4)
        box = [*diagnostic['source_origin'], state.shape[1], state.shape[0]]
        boxes[control['frame']] = box
        populations[control['name']] = population_of(source_data[control['frame']][1], control, box)
    alpha_maps, evaluations = {}, []
    for label, manifest in candidates:
        for frame, (original, _) in source_data.items():
            alpha, bound = manifest_alpha(manifest, frame, 3, original.shape[:2])
            bindings.update(bound)
            alpha_maps[label, frame] = alpha
    anchored_rows = []
    if anchored_diagnostics:
        from source_silhouette import refine
        helper = Path(__file__).with_name('source_silhouette.py').resolve()
        bindings[str(helper)] = digest(helper)
        # Independent inference receives only source RGB and its existing state,
        # never the evaluation region IDs, points or expected labels above.
        for frame, (original, _) in source_data.items():
            x, y, w, h = boxes[frame]
            prior = alpha_maps['guarded', frame][y:y+h, x:x+w] > 0
            result = refine(original, prior, (x, y), source_anchors=True)
            alpha = np.zeros(original.shape[:2], np.uint16)
            place_alpha(alpha, result.refined.astype(np.uint16)*65535, *result.origin)
            alpha_maps['source-anchored', frame] = alpha
            anchored_rows.append(dict(frame=frame, **result.report))
    labels = list(dict.fromkeys(label for label, _ in alpha_maps))
    for control in CONTROLS:
        population = populations[control['name']]
        scores = {label: score_population(alpha_maps[label, control['frame']], population, control['expected'])
                  for label in labels}
        evaluations.append(dict(**control, guarded_source_box=boxes[control['frame']], scores=scores))
    verify(bindings)
    path = review_outputs(output, ('source-ownership-controls.json',), bindings)['source-ownership-controls.json']
    report = dict(status='complete_sparse_source_ownership_evaluation', evaluations=evaluations,
        anchored_diagnostics=anchored_rows, source_sha256=SOURCE_SHA256,
        flat_region_producer_sha256=FLAT_REGIONS_SHA256, input_bindings=bindings,
        scope=dict(evaluation_only=True, hand_reviewed_witnesses=True, whole_clip_ground_truth=False,
            used_as_inference_seeds=False, plate_used=False, quality_claim=False,
            foreground_population='Entire reviewed flat region, or the explicit connecting-ink point.',
            background_population='Reviewed background region clipped only to the frozen guarded source-state box.',
            masks='Per-layer alpha projected by each manifest at the original source frame; nonzero is present,65535 is opaque.',
            inference_separation='Optional anchored control receives original RGB and existing guarded alpha only. Witness labels and coordinates never select its result.'))
    path.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--shot', type=Path, default=ROOT/'work/shots/market-pan')
    parser.add_argument('--guarded-root', type=Path, default=LAYERS)
    parser.add_argument('--manifest', type=Path, action='append', default=[])
    parser.add_argument('--out', type=Path)
    parser.add_argument('--no-anchored-diagnostics', action='store_true')
    parser.add_argument('--current', action='store_true',
                        help='Evaluate retained frozen witnesses without deleted guarded ancestry.')
    args = parser.parse_args()
    if args.current:
        run_current(args.shot, args.guarded_root, manifests=args.manifest, output=args.out)
    else:
        run(args.shot, args.guarded_root, manifests=args.manifest, output=args.out,
            anchored_diagnostics=not args.no_anchored_diagnostics)
