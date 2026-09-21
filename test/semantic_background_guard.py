"""Private source recovery trial: automatic anime foreground predictions are vetoes only."""
import argparse
import json
from pathlib import Path
import shutil
import sys
import time

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from probes.probe_anime_matte import MODEL_SHA256, digest, load_official_model
from motion_background import observed_median_sample
import reconstruct


def component_guard(probability, component, margin=3):
    confident = probability >= .5
    success = bool((confident & component).any())
    filled = reconstruct.fill_holes(confident)
    veto = cv2.dilate(filled.astype(np.uint8), np.ones((2*margin+1, 2*margin+1), np.uint8)).astype(bool)
    return success, veto


def run(shot, layers, vote_directory, output):
    shot, layers, vote_directory, output = map(lambda p: Path(p).resolve(), (shot, layers, vote_directory, output))
    if output.exists() or output.is_relative_to(layers) or output.is_relative_to(vote_directory):
        raise ValueError('fresh private output outside inputs required')
    prior_path = vote_directory/'report.json'
    prior = json.loads(prior_path.read_bytes())
    votes_path = vote_directory/'selection-evidence.npz'
    if digest(votes_path) != prior['output_bindings']['selection-evidence.npz']:
        raise ValueError('frozen classification evidence changed')
    with np.load(votes_path, allow_pickle=False) as evidence:
        targets, prior_votes, pool = evidence['target_frames'], evidence['target_clear'], evidence['accepted']
    manifest_path, plate_evidence = layers/'layers.json', layers/'plate-evidence.npz'
    scene = json.loads(manifest_path.read_bytes())
    plate_path = layers/scene['plate']['file']
    plate = cv2.imread(str(plate_path), -1)
    with np.load(plate_evidence, allow_pickle=False) as evidence:
        spots, contested = evidence['spots'], evidence['contested']
    paths = [shot/f'f{int(index):05d}.png' for index in targets]
    for path in [manifest_path, plate_path, plate_evidence, *paths]:
        if digest(path) != prior['selection_input_bindings'][str(path)]:
            raise ValueError('source or baseline differs from frozen motion classification')
    if plate.dtype != np.uint16 or plate.shape != (*contested.shape, 4) or pool.shape != contested.shape:
        raise ValueError('matching16-bit BGRA baseline and frozen votes required')
    repo, checkpoint = ROOT/'work/models/anime-segmentation', ROOT/'work/models/anime-isnetis.ckpt'
    if digest(checkpoint) != MODEL_SHA256:
        raise ValueError('checkpoint differs from pinned official model')
    baseline = {str(p.relative_to(layers)): digest(p) for p in sorted(layers.rglob('*')) if p.is_file()}
    bindings = {str(path): digest(path) for path in [*paths, manifest_path, plate_path, plate_evidence,
        prior_path, votes_path, checkpoint, Path(__file__), ROOT/'test/motion_background.py',
        ROOT/'test/reconstruct.py', ROOT/'probes/probe_anime_matte.py', repo/'model/isnet.py', repo/'inference.py']}
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    model, get_mask, model_info = load_official_model(repo, checkpoint)
    output.mkdir(parents=True)
    (output/'frames').mkdir()
    (output/'inputs.json').write_text(json.dumps(dict(status='running', input_bindings=bindings), indent=2)+'\n')
    votes, packed_samples, frame_rows = [], [], []
    for index, path, original_vote in zip(targets, paths, prior_votes, strict=True):
        frame = cv2.imread(str(path), -1)
        if frame is None or frame.dtype != np.uint16 or frame.shape != (scene['size'][1], scene['size'][0], 3):
            raise ValueError('matching16-bit original required')
        height, width = frame.shape[:2]
        here = reconstruct.view_of(contested.astype(np.float32)*255., *spots[index], height, width) > 127
        count, regions, stats, _ = cv2.connectedComponentsWithStats(here.astype(np.uint8), connectivity=8)
        parts = sorted(range(1, count), key=lambda p: stats[p, cv2.CC_STAT_AREA], reverse=True)[:2]
        bgr = np.clip(np.rint(frame.astype(np.float32)/257.), 0, 255).astype(np.uint8)
        probability = np.full((height, width), np.nan, np.float32)
        successful, veto = np.zeros((height, width), bool), np.zeros((height, width), bool)
        rows = []
        for part in parts:
            x, y, w, h, area = [int(v) for v in stats[part]]
            dx, dy = int(np.ceil(w*.25)), int(np.ceil(h*.25))
            x0, y0, x1, y1 = max(0, x-dx), max(0, y-dy), min(width, x+w+dx), min(height, y+h+dy)
            crop = bgr[y0:y1, x0:x1]
            started = time.perf_counter()
            with torch.inference_mode():
                predicted = get_mask(model, cv2.cvtColor(crop, cv2.COLOR_BGR2RGB), use_amp=False, s=1024)[..., 0]
            if predicted.shape != crop.shape[:2] or not np.isfinite(predicted).all():
                raise ValueError('invalid foreground prediction')
            success, crop_veto = component_guard(predicted, regions[y0:y1, x0:x1] == part)
            probability[y0:y1, x0:x1] = np.fmax(probability[y0:y1, x0:x1], predicted)
            veto[y0:y1, x0:x1] |= crop_veto
            if success:
                successful |= regions == part
            rows.append(dict(component=part, component_pixels=area, source_xyxy=[x0, y0, x1, y1],
                max_probability=float(predicted.max()), confident_inside_component=int(((predicted >= .5) &
                    (regions[y0:y1, x0:x1] == part)).sum()), successful=success,
                veto_pixels=int(crop_veto.sum()), inference_seconds=time.perf_counter()-started))
        mx, my = reconstruct.sample_map(spots[index], 0, plate.shape[1], 0, plate.shape[0])
        screen_clear = successful & ~veto
        world_clear = cv2.remap(screen_clear.astype(np.float32), mx, my, cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_CONSTANT) > .999
        world_veto = cv2.remap(veto.astype(np.float32), mx, my, cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_CONSTANT) > 0.
        world_success = cv2.remap(successful.astype(np.float32), mx, my, cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_CONSTANT) > .999
        sample, whole = reconstruct.take(frame, mx, my)
        vote = original_vote & world_clear & whole
        votes.append(vote)
        packed_samples.append(sample[pool])
        stem = output/'frames'/f'frame-{int(index):03d}'
        np.savez_compressed(str(stem)+'.npz', probability=probability, source_veto=veto,
            successful_source_components=successful, world_semantic_veto=world_veto,
            successful_world_components=world_success, whole_source_support=whole,
            semantic_clear=world_clear, clear_vote=vote)
        overlay = bgr.copy()
        overlay[veto] = np.rint(.7*overlay[veto]+.3*np.array([30, 230, 230])).astype(np.uint8)
        cv2.imwrite(str(stem)+'-overlay.png', overlay)
        row = dict(frame=int(index), crops=rows, unprocessed_components=max(count-1-len(parts), 0),
            old_missing_clear=int((original_vote & (plate[..., 3] == 0)).sum()),
            new_missing_clear=int((vote & (plate[..., 3] == 0)).sum()))
        frame_rows.append(row)
        print(json.dumps(row), flush=True)
    counts = np.count_nonzero(votes, axis=0).astype(np.int16)
    accepted = pool & (counts >= 10)
    selected_pixels = accepted[pool]
    pixels, selected, spread = observed_median_sample([s[selected_pixels] for s in packed_samples],
        [vote[accepted] for vote in votes], targets)
    candidate, chosen = plate.copy(), np.full(contested.shape, -1, np.int16)
    candidate[..., :3][accepted], candidate[..., 3][accepted], chosen[accepted] = pixels, 65535, selected
    if any(digest(path) != checksum for path, checksum in bindings.items()) \
            or any(digest(layers/name) != checksum for name, checksum in baseline.items()):
        raise ValueError('model, producer, source, or baseline changed during inference')
    shutil.copytree(layers, output/'layers')
    if not cv2.imwrite(str(output/'layers'/scene['plate']['file']), candidate):
        raise ValueError('could not write private candidate plate')
    if any(digest(output/'layers'/name) != checksum for name, checksum in baseline.items() if name != scene['plate']['file']):
        raise ValueError('copied artwork or placement changed')
    np.savez_compressed(output/'evidence.npz', target_frames=targets, target_clear=votes,
        distinct_target_counts=counts, accepted=accepted, chosen_source_frame=chosen)
    report = dict(status='private_semantic_veto_background_candidate', source=str(shot), baseline=str(layers),
        targets=targets.tolist(), minimum_distinct_originals=10, accepted_pixels=int(accepted.sum()),
        previous_candidate_pixels=int(pool.sum()), remaining_transparent_pixels=int((candidate[..., 3] == 0).sum()),
        frames=frame_rows, rule='Automatic largest2 contested-component crops,25%context per side; '
            'foreground>=.5 is filled inside enclosed holes then dilated3px as veto. '
            'Failed or unprocessed components refuse all new recovery. Existing coherent motion votes only shrink.',
        source_rule='One eligible real registered sample nearest the channelwise median; no averaged RGB or flow warp.',
        eligible_max_deviation_codes=spread, inpainting=False, artwork_and_manifest_unchanged=True,
        unaccepted_rgba_unchanged=bool(np.array_equal(candidate[~accepted], plate[~accepted])),
        candidate_only=True, semantic_absence_is_background=False, quality_claim=False,
        copied_diagnostics='Copied baseline reports and previews are not recomputed for this private candidate.',
        model_info=model_info, device='cpu', threads=1, checkpoint_sha256=MODEL_SHA256,
        input_bindings=bindings, baseline_bindings=baseline,
        output_bindings={str(p.relative_to(output)): digest(p) for p in sorted(output.rglob('*')) if p.is_file()})
    (output/'report.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(json.dumps(dict(accepted_pixels=report['accepted_pixels'], eligible_max_deviation_codes=spread)), flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('shot', 'layers', 'votes', 'out'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    run(args.shot, args.layers, args.votes, args.out)
