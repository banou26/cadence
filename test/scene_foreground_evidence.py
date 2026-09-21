"""Scene-wide automatic foreground veto evidence; no background inference or artwork output."""
import argparse
import json
from pathlib import Path
import time

import cv2
import numpy as np
import torch

import reconstruct
import semantic_background_guard as guard
from probes.probe_anime_matte import MODEL_SHA256, digest, load_official_model

REUSE_RULE = ('Automatic largest2 contested-component crops,25%context per side; '
    'foreground>=.5 is filled inside enclosed holes then dilated3px as veto. '
    'Failed or unprocessed components refuse all new recovery. Existing coherent motion votes only shrink.')
RULE = dict(components=2, context_per_side=.25, network_size=1024, threshold=.5,
            fill_enclosed_holes=True, veto_margin=3, failed_components='refuse')


def validate_reuse(report, expected, baseline):
    if report.get('status') != 'private_semantic_veto_background_candidate' \
            or report.get('rule') != REUSE_RULE or report.get('checkpoint_sha256') != MODEL_SHA256:
        raise ValueError('cached semantic checkpoint or guard rules differ')
    if report.get('baseline_bindings') != baseline or any(
            report.get('input_bindings', {}).get(path) != checksum for path, checksum in expected.items()):
        raise ValueError('cached baseline, originals, or semantic producer differ')
    targets = report.get('targets', [])
    if len(targets) != len(set(targets)) or any(type(index) is not int or index < 0 for index in targets):
        raise ValueError('distinct nonnegative cached original IDs required')


def infer_frame(bgr, here, predict):
    height, width = here.shape
    count, regions, stats, _ = cv2.connectedComponentsWithStats(here.astype(np.uint8), connectivity=8)
    parts = sorted(range(1, count), key=lambda part: stats[part, cv2.CC_STAT_AREA], reverse=True)[:2]
    probability = np.full(here.shape, np.nan, np.float32)
    successful, veto = np.zeros_like(here), np.zeros_like(here)
    rows = []
    for part in parts:
        x, y, w, h, area = [int(value) for value in stats[part]]
        dx, dy = int(np.ceil(w*.25)), int(np.ceil(h*.25))
        x0, y0, x1, y1 = max(0, x-dx), max(0, y-dy), min(width, x+w+dx), min(height, y+h+dy)
        started = time.perf_counter()
        predicted = predict(bgr[y0:y1, x0:x1])
        if predicted.shape != (y1-y0, x1-x0) or not np.isfinite(predicted).all() \
                or predicted.min() < 0 or predicted.max() > 1:
            raise ValueError('invalid native-sized foreground probability')
        success, crop_veto = guard.component_guard(predicted, regions[y0:y1, x0:x1] == part)
        probability[y0:y1, x0:x1] = np.fmax(probability[y0:y1, x0:x1], predicted)
        veto[y0:y1, x0:x1] |= crop_veto
        if success:
            successful |= regions == part
        rows.append(dict(component=part, component_pixels=area, source_xyxy=[x0, y0, x1, y1],
            max_probability=float(predicted.max()), successful=success,
            confident_inside_component=int(((predicted >= .5) & (regions[y0:y1, x0:x1] == part)).sum()),
            veto_pixels=int(crop_veto.sum()), inference_seconds=time.perf_counter()-started))
    return dict(probability=probability, source_veto=veto, successful_source_components=successful), rows, count-1-len(parts)


def world_evidence(veto, successful, spot, shape):
    mx, my = reconstruct.sample_map(spot, 0, shape[1], 0, shape[0])
    def sample(mask):
        return cv2.remap(mask.astype(np.float32), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    return dict(world_semantic_veto=sample(veto) > 0.,
        successful_world_components=sample(successful) > .999,
        whole_source_support=sample(np.ones(veto.shape, bool)) > .999,
        semantic_clear=sample(successful & ~veto) > .999)


def run(shot, layers, cached, output):
    shot, layers, cached, output = map(lambda path: Path(path).resolve(), (shot, layers, cached, output))
    if output.exists() or any(output.is_relative_to(path) for path in (shot, layers, cached)):
        raise ValueError('fresh output outside all inputs required')
    manifest, geometry = layers/'layers.json', layers/'plate-evidence.npz'
    scene = json.loads(manifest.read_bytes())
    targets = list(range(scene['frames']))
    paths = [shot/f'f{index:05d}.png' for index in targets]
    if shot.name != scene['shot'] or sorted(shot.glob('f*.png')) != paths:
        raise ValueError('complete matching original frame roster required')
    with np.load(geometry, allow_pickle=False) as evidence:
        spots, contested = evidence['spots'], evidence['contested']
    if spots.shape != (len(targets), 2) or not np.isfinite(spots).all():
        raise ValueError('exact finite camera poses required')
    plate = layers/scene['plate']['file']
    baseline = {str(path.relative_to(layers)): digest(path) for path in sorted(layers.rglob('*')) if path.is_file()}
    repo, checkpoint = guard.ROOT/'work/models/anime-segmentation', guard.ROOT/'work/models/anime-isnetis.ckpt'
    if digest(checkpoint) != MODEL_SHA256:
        raise ValueError('checkpoint differs from pinned official model')
    prior_path = cached/'report.json'
    prior = json.loads(prior_path.read_bytes())
    producers = [Path(guard.__file__), Path(reconstruct.__file__), guard.ROOT/'probes/probe_anime_matte.py',
                 repo/'model/isnet.py', repo/'inference.py']
    common = [manifest, geometry, plate, checkpoint, *producers]
    expected = {str(path): digest(path) for path in [*common, *[paths[index] for index in prior['targets']]]}
    validate_reuse(prior, expected, baseline)
    reused = {}
    for index in prior['targets']:
        path = cached/'frames'/f'frame-{index:03d}.npz'
        if digest(path) != prior['output_bindings'][str(path.relative_to(cached))]:
            raise ValueError('cached semantic frame evidence changed')
        reused[index] = path
    bindings = {str(path): digest(path) for path in [*paths, *common, Path(__file__), prior_path, *reused.values()]}
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    model, get_mask, model_info = load_official_model(repo, checkpoint)
    def predict(crop):
        with torch.inference_mode():
            return get_mask(model, cv2.cvtColor(crop, cv2.COLOR_BGR2RGB), use_amp=False, s=1024)[..., 0]
    output.mkdir(parents=True)
    (output/'frames').mkdir()
    (output/'inputs.json').write_text(json.dumps(dict(input_bindings=bindings, rule=RULE), indent=2)+'\n')
    frame_rows = []
    for index, path in enumerate(paths):
        frame = cv2.imread(str(path), -1)
        if frame is None or frame.dtype != np.uint16 or frame.shape != (scene['size'][1], scene['size'][0], 3):
            raise ValueError('matching 16-bit original required')
        bgr = np.clip(np.rint(frame.astype(np.float32)/257.), 0, 255).astype(np.uint8)
        if index in reused:
            with np.load(reused[index], allow_pickle=False) as evidence:
                fields = {key: evidence[key] for key in ('probability', 'source_veto', 'successful_source_components')}
                world = world_evidence(fields['source_veto'], fields['successful_source_components'], spots[index], contested.shape)
                if any(not np.array_equal(value, evidence[key]) for key, value in world.items()):
                    raise ValueError('cached semantic projection differs')
            original_row = next(row for row in prior['frames'] if row['frame'] == index)
            rows, unprocessed = original_row['crops'], original_row['unprocessed_components']
        else:
            here = reconstruct.view_of(contested.astype(np.float32)*255., *spots[index], *frame.shape[:2]) > 127
            fields, rows, unprocessed = infer_frame(bgr, here, predict)
            world = world_evidence(fields['source_veto'], fields['successful_source_components'], spots[index], contested.shape)
        fields.update(world)
        stem = output/'frames'/f'frame-{index:03d}'
        np.savez_compressed(str(stem)+'.npz', **fields)
        overlay, veto = bgr.copy(), fields['source_veto']
        overlay[veto] = np.rint(.7*overlay[veto]+.3*np.array([30, 230, 230])).astype(np.uint8)
        if not cv2.imwrite(str(stem)+'-overlay.png', overlay):
            raise ValueError('could not save semantic overlay')
        row = dict(frame=index, reused=index in reused, crops=rows, unprocessed_components=unprocessed)
        frame_rows.append(row)
        print(json.dumps(row), flush=True)
    if any(digest(path) != checksum for path, checksum in bindings.items()) \
            or any(digest(layers/name) != checksum for name, checksum in baseline.items()):
        raise ValueError('source, model, producer, reused evidence, or baseline changed during inference')
    report = dict(status='complete_scene_foreground_veto_evidence', source=str(shot), baseline=str(layers),
        targets=targets, frames=frame_rows, rule=RULE, checkpoint_sha256=MODEL_SHA256, model_info=model_info,
        reused_originals=len(reused), inferred_originals=len(targets)-len(reused), reuse_source=str(cached),
        physical_alpha=False, generated_rgb=False, semantic_absence_is_background=False,
        independent_of_motion_evidence=True, device='cpu', threads=1, quality_claim=False,
        reuse_note='Authenticated source-space masks only; old motion votes are neither read nor copied.',
        input_bindings=bindings, baseline_bindings=baseline,
        output_bindings={str(path.relative_to(output)): digest(path) for path in sorted(output.rglob('*')) if path.is_file()})
    (output/'report.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(json.dumps(dict(status=report['status'], reused=len(reused), inferred=report['inferred_originals'])), flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('shot', 'layers', 'cached', 'out'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    run(args.shot, args.layers, args.cached, args.out)
