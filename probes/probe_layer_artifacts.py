"""Inspect held-drawing errors without excluding estimated foreground masks."""
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cadence.camera import CameraPath
from cadence.layers import LayeredRenderer
from eval.real_layered import stable_regions
from tools.layered import load_frames, preview


def main():
    root = Path('work/real-layered/street')
    z = np.load(root / 'analysis.npz')
    frames, _ = load_frames('work/shots/street-busy', 640)
    camera = CameraPath.from_matrices(z['even_camera'])
    ref = z['metric_reference_camera']
    masks = np.unpackbits(z['screen_masks'], axis=-1)[..., :640].astype(bool)
    renderer = LayeredRenderer(frames[::2], camera, masks)
    index = int(sys.argv[1]) if len(sys.argv) > 1 else 25
    out = renderer.render(index / 2)
    layer = renderer.prepare(index // 2)
    region = stable_regions(frames[index], frames[index - 1], frames[index + 1],
                            ref[index], ref[index - 1], ref[index + 1])
    error = np.abs(out - frames[index]).mean(axis=2)
    bad = (error > 10) & region['stable_screen_only']
    count, labels, stats, _ = cv2.connectedComponentsWithStats(bad.astype(np.uint8), 8)
    for label in sorted(range(1, count), key=lambda j: -stats[j, 4])[:12]:
        loc = labels == label
        print(dict(box=stats[label].tolist(), error=float(error[loc].mean()),
                   mask=float(masks[index // 2][loc].mean()),
                   alpha=float(layer.alpha[loc].mean()),
                   donor=np.unique(layer.donor[loc]).tolist(),
                   inferred=float(layer.inferred[loc].mean())))
    near = cv2.dilate(masks[index // 2].astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    count, labels, stats, _ = cv2.connectedComponentsWithStats((bad & near).astype(np.uint8), 8)
    print('Near the predicted layer:')
    for label in sorted(range(1, count), key=lambda j: -stats[j, 4])[:12]:
        loc = labels == label
        print(dict(box=stats[label].tolist(), error=float(error[loc].mean()),
                   mask=float(masks[index // 2][loc].mean()), alpha=float(layer.alpha[loc].mean()),
                   donor=np.unique(layer.donor[loc]).tolist(), inferred=float(layer.inferred[loc].mean())))
    heat = cv2.applyColorMap(np.clip(error * 10, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    heat[~region['stable_screen_only']] = 0
    matte = cv2.cvtColor(preview(layer.alpha * 255), cv2.COLOR_GRAY2BGR)
    cv2.imwrite('work/new-prototype/held-artifacts-%03d.jpg' % index,
                np.vstack([np.hstack([preview(frames[index]), preview(out)]),
                           np.hstack([matte, heat])]))


if __name__ == '__main__':
    main()
