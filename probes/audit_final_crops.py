"""Save the most severe coherent fractional-frame error crops against truth."""
from pathlib import Path
import json
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eval.layered_fixture import FixtureConfig, LayeredFixture


def run(folder):
    folder = Path(folder)
    config = json.loads((folder / 'scores.json').read_text())['config']
    fixture = LayeredFixture(FixtureConfig(**config))
    data = np.load(folder / 'automatic.npz')
    components = []
    for index, time in enumerate(data['output_times']):
        if abs(float(time) - round(float(time))) < 1e-8:
            continue
        truth = fixture.render(float(time))
        error = np.abs(data['output'][index] - truth.image.astype(np.float32) / 257).mean(axis=2)
        count, labels, stats, _ = cv2.connectedComponentsWithStats((error > 10).astype(np.uint8), 8)
        for component in range(1, count):
            if stats[component, 4] < 8:
                continue
            mask = labels == component
            components.append(dict(index=index, time=float(time), bounds=stats[component, :4].tolist(),
                                   pixels=int(mask.sum()), mae=float(error[mask].mean()),
                                   maximum=float(error[mask].max()), mass=float(error[mask].sum()),
                                   world_fraction=float(((truth.world_alpha > .01) & mask).sum() / mask.sum()),
                                   screen_fraction=float(((truth.screen_alpha > .01) & mask).sum() / mask.sum())))
    components.sort(key=lambda x: x['mass'], reverse=True)
    selected, seen = [], set()
    for component in components:
        if component['index'] not in seen:
            selected.append(component)
            seen.add(component['index'])
        if len(selected) == 4:
            break
    rows = []
    for component in selected:
        index, time = component['index'], component['time']
        x, y, w, h = component['bounds']
        x0, y0 = max(0, x - 12), max(0, y - 12)
        x1, y1 = min(fixture.width, x + w + 12), min(fixture.height, y + h + 12)
        truth = fixture.render(time).image.astype(np.float32) / 257
        result = data['output'][index]
        error = np.abs(result - truth).mean(axis=2)
        heat = cv2.applyColorMap(np.clip(error * 5, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
        cells = []
        for name, image in [('truth', truth), ('current output', result), ('absolute error x5', heat)]:
            crop = image[y0:y1, x0:x1]
            scale = min(300 / crop.shape[1], 220 / crop.shape[0])
            crop = cv2.resize(crop, (round(crop.shape[1] * scale), round(crop.shape[0] * scale)),
                              interpolation=cv2.INTER_NEAREST)
            canvas = np.full((246, 300, 3), 24, np.uint8)
            canvas[26:26 + crop.shape[0], :crop.shape[1]] = np.clip(crop, 0, 255).astype(np.uint8)
            cv2.putText(canvas, '%s t=%.1f' % (name, time), (5, 18), cv2.FONT_HERSHEY_SIMPLEX,
                        .45, (235, 235, 235), 1, cv2.LINE_AA)
            cells.append(canvas)
        rows.append(np.concatenate(cells, axis=1))
    cv2.imwrite(str(folder / 'worst-error-crops.png'), np.concatenate(rows, axis=0))
    (folder / 'worst-error-components.json').write_text(json.dumps(dict(
        threshold='mean absolute BGR error >10; component size >=8; no image-border exclusions',
        largest_component=max(components, key=lambda x: x['pixels']),
        selected=selected), indent=2) + '\n')
    print(folder.name, json.dumps(selected), flush=True)


if __name__ == '__main__':
    for folder in sys.argv[1:]:
        run(folder)
