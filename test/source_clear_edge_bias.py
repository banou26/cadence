"""Read-only native donor/edge audit at an evaluation-only reviewed point."""
import json
from pathlib import Path

import cv2
import numpy as np

from support_diagnostic import digest, picture


def bilinear(image, point):
    x, y = map(float, point)
    ix, iy = int(np.floor(x)), int(np.floor(y))
    fx, fy = x-ix, y-iy
    taps = image[iy:iy+2, ix:ix+2, :3].astype(np.float64).reshape(4, 3) / 257.
    weights = np.array([(1-fx)*(1-fy), fx*(1-fy), (1-fx)*fy, fx*fy])
    mapped = cv2.remap(image[:, :, :3].astype(np.float32)/257.,
                       np.array([[x]], np.float32), np.array([[y]], np.float32),
                       cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)[0, 0]
    return dict(xy=[x, y], raw_taps_BGR=taps.tolist(), weights=weights.tolist(),
                bilinear_BGR=(weights@taps).tolist(), opencv_BGR=mapped.tolist())


def main():
    cv2.setNumThreads(1)
    root = Path('test/out/layers-market-pan').resolve()
    output = root/'diagnostics'
    shot = Path('work/shots/market-pan').resolve()
    scene_path = root/'aligned/layers.json'
    scene = json.loads(scene_path.read_bytes())
    poses = np.asarray(scene['plate']['at'], np.float64)
    clear_path = output/'source-edge-context-plate-evidence.npz'
    support_path = output/'source-clear-support.npz'
    with np.load(clear_path, allow_pickle=False) as archive:
        pool, frames, clear = archive['pool_yx'], archive['selected_frames'], archive['clear']
    with np.load(support_path, allow_pickle=False) as archive:
        chosen = archive['chosen_frame']
    lookup = {tuple(row): index for index, row in enumerate(pool)}
    home, home_xy = 35, np.array([1208., 672.])
    atlas_xy = home_xy + poses[home]
    ax, ay = np.floor(atlas_xy).astype(int)
    indices = [lookup[(y, x)] for y in (ay, ay+1) for x in (ax, ax+1)]
    donors = frames[clear[:, indices].all(axis=1)].tolist()
    bindings = {str(p): digest(p) for p in (scene_path, clear_path, support_path, Path(__file__).resolve())}
    home_path = shot/f'f{home:05d}.png'
    source = picture(home_path, 3)
    home_color = source[672, 1208].astype(np.float64)/257.
    panels, rows, donor_taps, donor_samples = [], [], [], []
    shown = (35, 36, 83, 88, 93, 110)
    for frame in sorted(set(donors + list(shown))):
        path = shot/f'f{frame:05d}.png'
        bindings[str(path)] = digest(path)
        image = picture(path, 3)
        query = atlas_xy - poses[frame]
        direct = bilinear(image, query)
        corners = [bilinear(image, np.array([x, y])-poses[frame])['opencv_BGR']
                   for y in (ay, ay+1) for x in (ax, ax+1)]
        fx, fy = atlas_xy - [ax, ay]
        weight = np.array([(1-fx)*(1-fy), fx*(1-fy), (1-fx)*fy, fx*fy])
        twice = weight @ np.asarray(corners)
        direct.update(frame=frame, camera_pose=poses[frame].tolist(),
                      eligible_clear_all_atlas_corners=frame in donors,
                      double_sample_BGR=twice.tolist(),
                      double_minus_direct_max=float(np.max(np.abs(twice-direct['opencv_BGR']))),
                      direct_minus_home_max=float(np.max(np.abs(np.asarray(direct['opencv_BGR'])-home_color))))
        rows.append(direct)
        if frame in donors:
            donor_taps.extend(np.asarray(direct['raw_taps_BGR'])[np.asarray(direct['weights']) > 0])
            donor_samples.append(direct['opencv_BGR'])
        if frame in shown:
            cx, cy = np.rint(query).astype(int)
            panel = np.zeros((399, 258, 3), np.uint8)
            native = np.rint(image[cy-64:cy+65, cx-64:cx+65]/257.).astype(np.uint8)
            panel[26:284] = cv2.resize(native, (258, 258), interpolation=cv2.INTER_NEAREST)
            small = np.rint(image[cy-5:cy+6, cx-5:cx+6]/257.).astype(np.uint8)
            small = cv2.resize(small, (110, 110), interpolation=cv2.INTER_NEAREST)
            cv2.rectangle(small, (50, 50), (59, 59), (0, 255, 0), 1)
            panel[288:398, :110] = small
            cv2.putText(panel, f'F{frame} native source x2', (4, 17), cv2.FONT_HERSHEY_SIMPLEX, .46, (255,255,255), 1)
            cv2.line(panel, (128, 137), (128, 149), (0,255,0), 1)
            cv2.line(panel, (114, 155), (124, 155), (0,255,0), 1)
            cv2.putText(panel, f'({query[0]:.2f},', (114, 315), cv2.FONT_HERSHEY_SIMPLEX, .42, (255,255,255), 1)
            cv2.putText(panel, f'{query[1]:.2f})', (114, 336), cv2.FONT_HERSHEY_SIMPLEX, .42, (255,255,255), 1)
            panels.append(panel)
    taps, samples = np.asarray(donor_taps), np.asarray(donor_samples)
    def distance(low, high):
        return float(np.maximum(np.maximum(low-home_color, home_color-high), 0).max())
    report = dict(status='complete_read_only_source_edge_diagnostic', evaluation_only_point=True,
                  no_candidate_changes=True, home=home, home_xy=home_xy.tolist(), home_BGR=home_color.tolist(),
                  atlas_xy=atlas_xy.tolist(), atlas_corner_pool_indices=indices,
                  chosen_donors_at_corners=chosen[indices].tolist(), common_eligible_donors=donors,
                  direct_sample_low_BGR=samples.min(axis=0).tolist(), direct_sample_high_BGR=samples.max(axis=0).tolist(),
                  original_positive_tap_low_BGR=taps.min(axis=0).tolist(), original_positive_tap_high_BGR=taps.max(axis=0).tolist(),
                  direct_envelope_distance=distance(samples.min(axis=0),samples.max(axis=0)),
                  raw_footprint_envelope_distance=distance(taps.min(axis=0),taps.max(axis=0)),
                  source_home_neighborhood_BGR=(source[669:676,1205:1212].astype(np.float64)/257.).tolist(),
                  observations=rows, input_bindings=bindings,
                  interpretation='The direct donor contrast remains large. This point is on the blurred upper hair silhouette; its previous pure-background label is uncertain. Native source evidence is consistent with a mixed foreground/background boundary, not a demonstrated atlas resampling failure. No ownership control or inference was changed.')
    png = output/'source-clear-edge-bias.png'
    if not cv2.imwrite(str(png), np.concatenate(panels, axis=1)):
        raise OSError(png)
    report['output_bindings'] = {str(png): digest(png)}
    (output/'source-clear-edge-bias.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({key: report[key] for key in ('home_BGR','direct_sample_low_BGR','direct_sample_high_BGR',
                      'original_positive_tap_low_BGR','original_positive_tap_high_BGR','direct_envelope_distance',
                      'raw_footprint_envelope_distance')}, indent=2))


if __name__ == '__main__':
    main()
