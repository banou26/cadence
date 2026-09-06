"""Attribute a synthetic failure to source occlusion, matte, and donor identity."""
from pathlib import Path
import json
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cadence.camera import CameraPath
from cadence.layers import LayeredRenderer, warp_image, warp_validity
from eval.layered_fixture import FixtureConfig, LayeredFixture


folder = ROOT / 'work/bench/classical-final-seed17-clean'
report = json.loads((folder / 'scores.json').read_text())
fixture = LayeredFixture(FixtureConfig(**report['config']))
saved = np.load(folder / 'automatic.npz')
source = fixture.source_frames.astype(np.float32) / 257
camera = CameraPath.from_matrices(saved['camera_matrices'])
renderer = LayeredRenderer(source, camera, saved['screen_masks'])
time, frame = 2.4, 2
output = renderer.render(time)
layer = renderer.prepare(frame)
truth = fixture.render(time)
truth_pixels = truth.image.astype(np.float32) / 257
current = fixture.render(frame)
error = np.abs(output - truth_pixels).mean(axis=2)
count, labels, stats, _ = cv2.connectedComponentsWithStats((error > 10).astype(np.uint8), 8)
label = next(i for i in range(1, count) if stats[i, :4].tolist() == [171, 89, 12, 56])
blob = labels == label
transform = camera.at(time) @ np.linalg.inv(camera.matrices[frame])
true_source = np.vstack((fixture.camera_matrix(frame), [0, 0, 1]))
true_target = np.vstack((fixture.camera_matrix(time), [0, 0, 1]))
true_transform = true_target @ np.linalg.inv(true_source)
current_cover_nearest = warp_image(current.screen_alpha, true_transform, nearest=True)
current_cover_linear = cv2.warpAffine(current.screen_alpha, true_transform[:2],
                                     (fixture.width, fixture.height), flags=cv2.INTER_LINEAR)
current_clean_footprint = warp_validity(current.screen_alpha < .001, true_transform)
moving_donor = warp_image(layer.donor.astype(np.float32), transform, nearest=True, border=-1).astype(np.int32)
moving_inferred = ~warp_validity(~layer.inferred, transform)
moving_false_mask = warp_image((saved['screen_masks'][frame] & (current.screen_alpha < .001)).astype(np.uint8),
                               transform, nearest=True) > 0
camera_only = np.clip(warp_image(source[frame], transform), 0, 255)

world_color, world_alpha = fixture._layer('world', frame, frame)
painting = fixture._composite(frame, frame)[1]
true_underlay = np.clip(painting * (1 - world_alpha[:, :, None]) + world_color, 0, 255)
true_alpha = current.screen_alpha
target_world_color, target_world_alpha = fixture._layer('world', time, frame)
target_painting = fixture._composite(time, frame)[1]
direct_target_underlay = np.clip(target_painting * (1 - target_world_alpha[:, :, None])
                                + target_world_color, 0, 255)


def compose(alpha, background):
    q = 1 - alpha[:, :, None]
    return np.clip(source[frame] - q * background + q * np.clip(warp_image(background, transform), 0, 255), 0, 255)


counterfactual = {
    'actual': output,
    'camera_only_current_observation': camera_only,
    'oracle_screen_alpha_actual_underlay': compose(true_alpha, layer.background),
    'actual_alpha_oracle_current_drawing_underlay': compose(layer.alpha, true_underlay),
    'oracle_alpha_and_current_drawing_underlay': compose(true_alpha, true_underlay),
    'oracle_alpha_underlay_and_camera': np.clip(
        source[frame] - (1 - true_alpha[:, :, None]) * true_underlay
        + (1 - true_alpha[:, :, None]) * np.clip(warp_image(true_underlay, true_transform), 0, 255), 0, 255),
    'oracle_direct_fractional_underlay_no_resampling': np.clip(
        source[frame] - (1 - true_alpha[:, :, None]) * true_underlay
        + (1 - true_alpha[:, :, None]) * direct_target_underlay, 0, 255),
}


def histogram(values, mask):
    keys, counts = np.unique(values[mask], return_counts=True)
    return {str(int(k)): int(v) for k, v in zip(keys, counts)}


def summary(mask):
    n = int(mask.sum())
    if not n:
        return dict(pixels=0)
    return dict(pixels=n, error_mae=float(error[mask].mean()),
                current_source_coverage_mean=float(current_cover_linear[mask].mean()),
                current_screen_mask_pixels=int(saved['screen_masks'][frame][mask].sum()),
                alpha_mean=float(layer.alpha[mask].mean()), alpha_above_half=int((layer.alpha[mask] > .5).sum()),
                stationary_donors=histogram(layer.donor, mask), moving_donors=histogram(moving_donor, mask),
                stationary_inferred=int(layer.inferred[mask].sum()), moving_inferred=int(moving_inferred[mask].sum()),
                moving_false_screen_mask=int(moving_false_mask[mask].sum()),
                counterfactual_mae={name: float(np.abs(image - truth_pixels).mean(axis=2)[mask].mean())
                                    for name, image in counterfactual.items()})


visible_world = (truth.world_alpha > .001) & (truth.screen_alpha < .999)
regions = {
    'all_bad_pixels': blob,
    'target_world_visible': blob & visible_world,
    'target_screen_contributes': blob & (truth.screen_alpha > .001),
    'target_without_screen': blob & (truth.screen_alpha < .001),
    'current_source_uncovered_point': blob & (current_cover_nearest < .001),
    'current_source_screen_mixed_point': blob & (current_cover_nearest >= .001) & (current_cover_nearest < .999),
    'current_source_screen_opaque_point': blob & (current_cover_nearest >= .999),
    'current_source_clean_cubic_footprint': blob & current_clean_footprint,
    'target_world_current_source_clean_cubic_footprint': blob & visible_world & current_clean_footprint,
    'target_without_screen_current_source_uncovered_point': blob & (truth.screen_alpha < .001) & (current_cover_nearest < .001),
    'newly_disoccluded_point': blob & (truth.screen_alpha < .001) & (current_cover_nearest >= .001),
}

# Each warped underlay value can mix sixteen donor-map samples. Count identities
# in that footprint as well as the nearest donor, without calling them ground truth.
yy, xx = np.nonzero(blob)
points = np.stack((xx, yy, np.ones_like(xx)), axis=0)
positions = np.linalg.inv(transform) @ points
origin_x, origin_y = np.floor(positions[:2]).astype(np.int32)
footprint = []
for dy in (-1, 0, 1, 2):
    for dx in (-1, 0, 1, 2):
        sx = np.clip(origin_x + dx, 0, fixture.width - 1)
        sy = np.clip(origin_y + dy, 0, fixture.height - 1)
        footprint.append(layer.donor[sy, sx])
footprint = np.stack(footprint)
epoch = np.where(footprint >= 0, footprint // 2, -1)
pose = np.where(footprint >= 0, epoch % 4, -1)
same_epoch = epoch == frame // 2
same_pose = pose == (frame // 2) % 4
donors = sorted(int(j) for j in np.unique(footprint))
result = dict(time=time, source_frame=frame, blob_bounds=stats[label].tolist(),
              cached_output_max_difference=float(np.abs(output - saved['output'][6]).max()),
              current_world_epoch=frame // 2, current_world_sprite_pose=(frame // 2) % 4,
              current_screen_epoch=frame // 3,
              donor_identity={str(j): dict(world_epoch=j // 2, world_sprite_pose=(j // 2) % 4,
                                           screen_epoch=j // 3) for j in donors if j >= 0},
              moving_cubic_footprint=dict(any_different_world_epoch=int(((epoch >= 0) & ~same_epoch).any(axis=0).sum()),
                                         any_different_world_pose=int(((pose >= 0) & ~same_pose).any(axis=0).sum()),
                                         only_same_world_epoch=int(same_epoch.all(axis=0).sum()),
                                         only_same_world_pose=int(same_pose.all(axis=0).sum()),
                                         any_inferred=int((footprint < 0).any(axis=0).sum())),
              regions={name: summary(mask) for name, mask in regions.items()})
out = folder / 'occlusion-attribution-t2.4'
out.mkdir(exist_ok=True)
(out / 'diagnosis.json').write_text(json.dumps(result, indent=2) + '\n')
np.savez_compressed(out / 'diagnosis.npz', blob=blob, current_screen_cover=current_cover_linear,
                    current_clean_footprint=current_clean_footprint, alpha=layer.alpha,
                    donor=layer.donor, moving_donor=moving_donor, underlay=layer.background,
                    oracle_underlay=true_underlay, **counterfactual)
colors = np.zeros_like(source[frame])
colors[blob & current_clean_footprint] = (40, 220, 50)
colors[blob & ~current_clean_footprint & (current_cover_nearest < .001)] = (40, 180, 240)
colors[blob & (current_cover_nearest >= .001)] = (40, 40, 255)
variants = {'truth': truth_pixels, 'source2 at screen': source[frame],
            'source2 camera warped': camera_only, 'actual output': output,
            'visible green / occluded red': colors,
            'oracle alpha only': counterfactual['oracle_screen_alpha_actual_underlay'],
            'oracle underlay only': counterfactual['actual_alpha_oracle_current_drawing_underlay'],
            'oracle alpha+underlay': counterfactual['oracle_alpha_and_current_drawing_underlay']}
panels = []
for name, image in variants.items():
    crop = np.clip(image[77:157, 155:200], 0, 255).astype(np.uint8)
    crop = cv2.resize(crop, (135, 240), interpolation=cv2.INTER_NEAREST)
    panel = np.full((268, 220, 3), 24, np.uint8)
    panel[28:, :135] = crop
    cv2.putText(panel, name, (4, 19), cv2.FONT_HERSHEY_SIMPLEX, .39, (235, 235, 235), 1, cv2.LINE_AA)
    panels.append(panel)
cv2.imwrite(str(out / 'counterfactual-crops.png'), np.concatenate((np.concatenate(panels[:4], axis=1),
                                                                np.concatenate(panels[4:], axis=1)), axis=0))
print(json.dumps(result, indent=2), flush=True)
