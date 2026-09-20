"""Generate independent Python fixtures for the TypeScript migration tests only.

Production TypeScript commands never import or invoke this file. The fixtures use
the unchanged native scripts so the migration has an independent numerical oracle.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage

import playground
import reconstruct as r
import plate_alpha as alpha
import extract
import planes
import state_geometry

cv2.setNumThreads(1)
out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
y, x = np.indices((101, 107))
frame = np.stack([(x*613+y*113)%65536, (x*87+y*829)%65536, (x*373+y*167)%65536], -1).astype(np.uint16)
cv2.imwrite(str(out/'frame.png'), frame)
data = dict(smooth=r.smooth(frame), shift=r.shift(frame, 1.375, -2.125), tolerance=r.tolerance_of(frame))
_, data['regions'], lines = r.flat_regions(frame)
data['lines'] = lines
mask = ((x*7+y*13)%29 > 3)
data['edt_mask'] = mask
data['edt'], data['nearest'] = ndimage.distance_transform_edt(mask, return_indices=True)
data['filled'] = r.fill_holes(mask)
data['grown'] = r.grow_to_regions(frame, mask)
spots = np.array([[0., 0.], [1.375, .625], [2.75, 1.25]])
frames = np.stack([frame, np.roll(frame, 1, 1), np.roll(frame, 2, 1)])
data['spots'] = spots
data['frames'] = frames
data['plate'], data['seen'] = r.build_plate(frames, spots)
data['sampled'], data['agree'] = r.agreement(frames, spots, data['plate'])
data['refined'] = r.refine(frames, spots, data['plate'])
data['motion'] = np.array(r.motion_between(r.smooth(frames[0]), r.smooth(frames[1])))
data['strangers'] = np.stack(r.strangers(frames, spots, data['plate']))
rgba = np.dstack([frame, ((x*97+y*67)%256*257).astype(np.uint16)])
cv2.imwrite(str(out/'rgba.png'), rgba)
color, opacity = alpha.read_plate(out/'rgba.png')
data['color'], data['alpha'] = color, opacity
data['sample_color'], data['sample_alpha'] = alpha.sample_plate(color, opacity, -1.125, 2.375, 99, 105)
data['over_color'], data['over_alpha'] = color.copy(), opacity.copy()
alpha.over_state(data['over_color'], data['over_alpha'], rgba[:13, :17], -3, 7)
data['checkerboard'] = alpha.checkerboard(color, opacity)
here = (x > 20) & (x < 85) & (y > 10) & (y < 92)
trusted = ~here | ((x + y) % 7 == 0)
window = np.roll(frame.astype(np.float32), 1, 1)
data['here'], data['trusted'], data['window'] = here, trusted, window
data['split_mark'], data['split_matches'], data['split_raw'] = extract.split_frame(frame, window, here, trusted)
data['local_clear'] = extract.local_background_clear(frame, window, here)
data['gap_within'] = extract.gap_within(frame.astype(np.float32), window, 1)
data['contested'] = extract.contested_of(np.full(here.shape, 25, np.int32), np.where(here, 2, 25).astype(np.int32))
data['fit'] = np.array(extract.fit(frame, frame[20:60, 25:65], here[20:60, 25:65], 27, 19))
data['plane_labels'] = np.stack(planes.assign(frames, [spots, spots],
    [data['plate'], np.roll(data['plate'], 3, axis=1)]))
data['masked_motion'] = np.array(planes.masked_motion(r.smooth(frames[0]), r.smooth(frames[1]), here, (0, 0), span=4))
actual = cv2.imread(str(r.ROOT/'work/shots/market-pan/f00000.png'), -1)
if actual is None:
    actual = cv2.imread(str(sorted((r.ROOT/'work/shots/market-pan').glob('f*.png'))[0]), -1)
actual = actual[300:428, 500:660]
cv2.imwrite(str(out/'actual.png'), actual)
data['actual_smooth'] = r.smooth(actual)
data['actual_tolerance'] = r.tolerance_of(actual)
geometry_frames = np.stack([np.roll(actual, 2*i, axis=1) for i in range(3)])
geometry_masks = np.ones((3, 24, 27), bool)
geometry_masks[0, :, 14:] = False
geometry_masks[1, :, :14] = False
geometry_spots = np.array([[0., 0.], [.51, 0.], [0., 0.]])
geometry = state_geometry.states_in_fitted_coordinates(geometry_frames,
    [(i, 50+2*i, 40, 27, 24, geometry_masks[i]) for i in range(3)], [[0, 1, 2]],
    geometry_spots, search=6, max_wrong=0)
assert not geometry.refusals and len(geometry.states) == 1
data['geometry_frames'], data['geometry_masks'], data['geometry_spots'] = geometry_frames, geometry_masks, geometry_spots
data['geometry_rgb'], data['geometry_alpha'] = geometry.states[0]
(out/'geometry.json').write_text(json.dumps(dict(placements=geometry.placements,
    home=geometry.diagnostics[0]['home'], rounds=geometry.diagnostics[0]['rounds']), indent=2)+'\n')
np.savez_compressed(out/'reference.npz', **data)
(out/'versions.json').write_text(json.dumps(dict(opencv=cv2.__version__, numpy=np.__version__)))
