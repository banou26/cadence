"""Hard camera-evidence matte constraints, diagnostic only and truth-blind."""
from pathlib import Path
import json
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cadence.camera import CameraPath
from cadence.layers import LayeredRenderer, warp_image
from cadence.segmentation import _evidence, segment_screen
from eval.layered_fixture import FixtureConfig, LayeredFixture, evaluate_outputs
from tools.layered import load_frames


class WorldConstrainedRenderer(LayeredRenderer):
    """Compute camera evidence from source inputs only, before filling B."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.world_scores = {}

    def hard_world(self, index):
        if index not in self.world_scores:
            self.world_scores[index] = _evidence(self.frames, self.camera.matrices, index, 3)[0]
        return self.world_scores[index] < -1

    def matte(self, index):
        alpha = super().matte(index)
        alpha[self.hard_world(index)] = 0
        return alpha

    def _temporal_alpha(self, index, alpha, background, inferred):
        alpha = super()._temporal_alpha(index, alpha, background, inferred)
        alpha[self.hard_world(index)] = 0
        return alpha


def values(array, mask):
    return dict(count=int(mask.sum()), mean=float(array[mask].mean()),
                percentiles=np.percentile(array[mask], [0, 5, 25, 50, 75, 95, 100]).tolist(),
                below_minus1=int((array[mask] < -1).sum())) if mask.any() else dict(count=0)


def compare(real):
    if real:
        frames, _ = load_frames('work/shots/street-busy', 640)
        source = frames[::2]
        camera = CameraPath(np.load('work/real-layered/street/analysis.npz')['even_camera'])
        masks, _ = segment_screen(source, camera)
        target = frames[93]
        blob = np.load('work/alpha-feasibility/street93-inputs.npz')['blob']
        time, frame = 46.5, 46
        fixture = None
        times = [time]
        out = ROOT / 'work/audit_segmentation/world-matte-real93'
    else:
        folder = ROOT / 'work/bench/classical-final-seed17-clean'
        report = json.loads((folder / 'scores.json').read_text())
        fixture = LayeredFixture(FixtureConfig(**report['config']))
        source = fixture.source_frames.astype(np.float32) / 257
        cached = np.load(folder / 'automatic.npz')
        camera = CameraPath.from_matrices(cached['camera_matrices'])
        masks = cached['screen_masks']
        time, frame = 2.4, 2
        target = fixture.render(time).image.astype(np.float32) / 257
        blob = np.load(folder / 'occlusion-attribution-t2.4/diagnosis.npz')['blob']
        times = fixture.output_times
        out = ROOT / 'work/audit_segmentation/world-matte-fixture17'
    out.mkdir(parents=True, exist_ok=True)
    baseline = LayeredRenderer(source, camera, masks)
    candidate = WorldConstrainedRenderer(source, camera, masks)
    baseline_output = np.stack([baseline.render(float(t)) for t in times])
    output = np.stack([candidate.render(float(t)) for t in times])
    slot = list(times).index(time)
    base_error = np.abs(baseline_output[slot] - target).mean(axis=2)
    error = np.abs(output[slot] - target).mean(axis=2)
    score = candidate.world_scores[frame]
    transform = camera.at(time) @ np.linalg.inv(camera.matrices[frame])
    moving_score = warp_image(score, transform, nearest=True)
    result = dict(time=time, source_frame=frame, baseline_blob_mae=float(base_error[blob].mean()),
                  constrained_blob_mae=float(error[blob].mean()),
                  baseline_blob_gt10=int((base_error[blob] > 10).sum()),
                  constrained_blob_gt10=int((error[blob] > 10).sum()),
                  baseline_blob_max=float(base_error[blob].max()),
                  constrained_blob_max=float(error[blob].max()),
                  stationary_score=values(score, blob), moving_score=values(moving_score, blob),
                  constrained_alpha=values(candidate.prepare(frame).alpha, blob),
                  baseline_alpha=values(baseline.prepare(frame).alpha, blob))
    if fixture:
        result['baseline'] = evaluate_outputs(fixture, baseline_output)
        result['constrained'] = evaluate_outputs(fixture, output)
        current = fixture.render(frame)
        current_world = (current.world_alpha > .001) & (current.screen_alpha < .001)
        attribution = np.load(folder / 'occlusion-attribution-t2.4/diagnosis.npz')
        clean = attribution['current_clean_footprint']
        result['moving_score_on_clean_source_footprints'] = values(moving_score, blob & clean)
        result['stationary_score_on_current_world'] = values(score, blob & current_world)
        region_damage = []
        for i in range(len(source) - 1):
            true_alpha = fixture.render(i).screen_alpha
            hard = candidate.hard_world(i)
            original_alpha = baseline.matte(i)
            was_matted = original_alpha > .005
            region_damage.append(dict(frame=i, constrained_matte_pixels=int((hard & was_matted).sum()),
                                      true_opaque_removed=int((hard & was_matted & (true_alpha > .999)).sum()),
                                      true_antialias_removed=int((hard & was_matted & (true_alpha > .001) & (true_alpha < .999)).sum()),
                                      removed_true_alpha_mass=float(true_alpha[hard & was_matted].sum()),
                                      true_background_removed=int((hard & was_matted & (true_alpha < .001)).sum())))
        result['source_constraint_diagnostics'] = region_damage
        pixel_tails = {name: [[], []] for name in ('all', 'screen_support', 'world_support', 'boundary')}
        worse = []
        for i, t in enumerate(times):
            if abs(float(t) - round(float(t))) < 1e-8:
                continue
            true = fixture.render(float(t))
            pixels = true.image.astype(np.float32) / 257
            before = np.abs(baseline_output[i] - pixels).mean(axis=2)
            after = np.abs(output[i] - pixels).mean(axis=2)
            regions = dict(all=np.ones(before.shape, bool), screen_support=true.screen_alpha > .001,
                           world_support=(true.world_alpha > .001) & (true.screen_alpha < .001),
                           boundary=true.boundary_mask)
            for name, mask in regions.items():
                pixel_tails[name][0].append(before[mask])
                pixel_tails[name][1].append(after[mask])
            for flat in np.argpartition((after - before).ravel(), -5)[-5:]:
                y, x = np.unravel_index(flat, before.shape)
                worse.append(dict(time=float(t), x=int(x), y=int(y),
                                  before=float(before[y, x]), after=float(after[y, x]),
                                  screen_alpha=float(true.screen_alpha[y, x]), world_alpha=float(true.world_alpha[y, x])))
        result['strict_tail_comparison'] = {}
        for name, pair in pixel_tails.items():
            before, after = map(np.concatenate, pair)
            result['strict_tail_comparison'][name] = dict(
                baseline_mae=float(before.mean()), constrained_mae=float(after.mean()),
                baseline_p999=float(np.percentile(before, 99.9)), constrained_p999=float(np.percentile(after, 99.9)),
                baseline_max=float(before.max()), constrained_max=float(after.max()),
                baseline_gt10=int((before > 10).sum()), constrained_gt10=int((after > 10).sum()),
                newly_over10=int(((after > 10) & (before <= 10)).sum()),
                repaired_over10=int(((after <= 10) & (before > 10)).sum()),
                worse_by_more_than10=int((after - before > 10).sum()))
        result['worst_regressed_pixels'] = sorted(worse, key=lambda row: row['after'] - row['before'], reverse=True)[:10]
        worst = result['worst_regressed_pixels'][0]
        index = list(times).index(worst['time'])
        truth_image = fixture.render(worst['time']).image.astype(np.float32) / 257
        x, y = worst['x'], worst['y']
        crops = []
        for name, image in [('truth', truth_image), ('baseline', baseline_output[index]),
                             ('hard world alpha0', output[index])]:
            crop = image[max(0, y - 18):y + 19, max(0, x - 18):x + 19]
            crop = cv2.resize(np.clip(crop, 0, 255).astype(np.uint8), (222, 222), interpolation=cv2.INTER_NEAREST)
            panel = np.full((250, 222, 3), 24, np.uint8)
            panel[28:] = crop
            cv2.putText(panel, name, (5, 19), cv2.FONT_HERSHEY_SIMPLEX, .43, (235, 235, 235), 1, cv2.LINE_AA)
            crops.append(panel)
        cv2.imwrite(str(out / 'worst-regression.png'), np.concatenate(crops, axis=1))
    panels = []
    for name, image in [('truth', target), ('baseline', baseline_output[slot]),
                         ('hard world alpha0', output[slot])]:
        crop = image[176:264, 472:555] if real else image[77:157, 155:200]
        scale = min(260 / crop.shape[1], 240 / crop.shape[0])
        crop = cv2.resize(crop, (round(crop.shape[1] * scale), round(crop.shape[0] * scale)),
                          interpolation=cv2.INTER_NEAREST)
        canvas = np.full((268, 260, 3), 24, np.uint8)
        canvas[28:28 + crop.shape[0], :crop.shape[1]] = np.clip(crop, 0, 255).astype(np.uint8)
        cv2.putText(canvas, name, (5, 19), cv2.FONT_HERSHEY_SIMPLEX, .5, (235, 235, 235), 1, cv2.LINE_AA)
        panels.append(canvas)
    cv2.imwrite(str(out / 'comparison.png'), np.concatenate(panels, axis=1))
    np.savez_compressed(out / 'analysis.npz', masks=masks, baseline=baseline_output, constrained=output,
                        score=score, moving_score=moving_score, blob=blob,
                        baseline_alpha=baseline.prepare(frame).alpha, constrained_alpha=candidate.prepare(frame).alpha,
                        baseline_donor=baseline.prepare(frame).donor, constrained_donor=candidate.prepare(frame).donor)
    (out / 'scores.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    compare('--real' in sys.argv)
