"""Selected real market-pan views, registered for visual diagnosis only."""
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from reconstruct import sample_map, take

ROOT = Path(__file__).resolve().parents[1]
LAYERS = ROOT / 'test/out/layers-market-pan'
SHOT = ROOT / 'work/shots/market-pan'
ROI = (2080, 550, 2720, 1080)
FRAMES = (36, 48, 60, 72, 84, 96, 108, 116)


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    cv2.setNumThreads(1)
    output = LAYERS / 'review/wagon-source-evidence.png'
    report_path = output.with_suffix('.json')
    if output.exists() or report_path.exists():
        raise ValueError('evidence outputs must be fresh')
    files = [LAYERS/'layers.json', LAYERS/'plate-evidence.npz', LAYERS/'layer-0-plate.png',
             Path(__file__).resolve(), Path(__file__).with_name('reconstruct.py')]
    files.extend(SHOT/f'f{i:05d}.png' for i in FRAMES)
    bindings = {str(p): sha(p) for p in files}
    scene = json.loads((LAYERS/'layers.json').read_text())
    with np.load(LAYERS/'plate-evidence.npz', allow_pickle=False) as archive:
        spots = archive['spots']
        zero = archive['contested'] & (archive['clear_seen'] == 0)
        counts = archive['clear_seen']
    if not np.allclose(spots, scene['plate']['at'], rtol=0, atol=.005001):
        raise ValueError('evidence and manifest poses disagree')
    plate = cv2.imread(str(LAYERS/'layer-0-plate.png'), cv2.IMREAD_UNCHANGED)
    x0, y0, x1, y1 = ROI
    h, w = y1-y0, x1-x0
    yy, xx = np.indices((h, w))
    checker = np.where((xx//12 + yy//12) % 2, 208, 160).astype(np.float32)
    crop = plate[y0:y1, x0:x1]
    alpha = crop[..., 3].astype(np.float32)/65535
    preview = crop[..., :3].astype(np.float32)/257*alpha[..., None]
    preview += checker[..., None]*(1-alpha[..., None])
    panels, rows = [], []
    def panel(rgb, title):
        tile = np.full((h+42, w, 3), 245, np.uint8)
        tile[42:] = np.clip(np.rint(rgb), 0, 255).astype(np.uint8)
        cv2.putText(tile, title, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, .65, (20, 20, 20), 1, cv2.LINE_AA)
        panels.append(tile)
    panel(preview, 'EXPORTED PLATE / checker = missing')
    for index in FRAMES:
        source_path = SHOT/f'f{index:05d}.png'
        source = cv2.imread(str(source_path), cv2.IMREAD_UNCHANGED)
        registered, whole = take(source, *sample_map(spots[index], x0, x1, y0, y1))
        rgb = registered/257
        rgb[~whole] = np.repeat(checker[..., None], 3, axis=2)[~whole]
        panel(rgb, f'ORIGINAL frame {index:03d} / camera-registered')
        rows.append({'frame': index, 'camera': spots[index].tolist(),
                     'whole_source_pixels': int(whole.sum()),
                     'zero_clear_with_source_coverage': int((whole & zero[y0:y1, x0:x1]).sum())})
    sheet = np.vstack([np.hstack(panels[i:i+3]) for i in range(0, 9, 3)])
    output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output), sheet):
        raise ValueError('failed to save source evidence')
    if any(sha(Path(p)) != expected for p, expected in bindings.items()):
        raise ValueError('input changed during evidence generation')
    report = {'scope': 'selected real-source views, diagnostic ROI only; not a segmentation benchmark',
              'roi_plate_xyxy': ROI, 'frames': rows, 'roi_pixels': h*w,
              'roi_zero_clear_pixels': int(zero[y0:y1, x0:x1].sum()),
              'roi_unmeasured_pixels': int((counts[y0:y1, x0:x1] < 0).sum()),
              'registration': 'saved unrounded evidence poses; original uint16 samples, bilinear',
              'display': '8-bit rounded contact sheet; checker only for missing/unsupported pixels',
              'limitation': 'clear_seen is accepted after raw region verdict dilation; per-frame '
                            'verdict and dilation masks are not retained in this archive',
              'input_bindings': bindings, 'output_sha256': sha(output)}
    report_path.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({'output': str(output), 'sha256': sha(output),
                      'roi_zero_clear_pixels': report['roi_zero_clear_pixels']}))


if __name__ == '__main__':
    main()
