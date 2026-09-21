"""Small native source-region controls in the existing shared output directory."""
import json
from pathlib import Path

import cv2
import numpy as np

from compare_layers import comparison_frame, digest
from source_region_completion import complete
from sheets import thumbnail


ROOT = Path(__file__).resolve().parents[1]


def run():
    root = ROOT/'test/out/layers-market-pan'
    output_root = root/'diagnostics'
    if not output_root.is_dir():
        raise ValueError('existing output directory required')
    scene_path, receipt_path = root/'guarded-layers.json', root/'guarded-report.json'
    scene, receipt = json.loads(scene_path.read_bytes()), json.loads(receipt_path.read_bytes())
    bindings = {str(path): digest(path) for path in (scene_path, receipt_path, Path(__file__),
        Path(__file__).with_name('source_region_completion.py'))}
    controls = [(3, 5), (3, 8), (3, 9), (3, 10), (3, 13), (1, 23), (1, 26)]
    rows, outputs = [], {}
    cv2.setNumThreads(1)
    for layer, state in controls:
        data = receipt['layers'][layer - 1]['geometry']['runs'][state]
        frame_path = ROOT/'work/shots/market-pan'/f'f{data["home"]:05d}.png'
        state_path = root/scene['layers'][layer - 1]['files'][state]
        frame, sprite = (cv2.imread(str(path), -1) for path in (frame_path, state_path))
        bindings.update({str(path): digest(path) for path in (frame_path, state_path)})
        alpha = sprite[..., 3] > 0
        x, y = data['source_origin']
        result = complete(frame, alpha, (x, y))
        h, w = alpha.shape
        rgb = frame[y:y+h, x:x+w]
        if not np.array_equal(rgb, sprite[..., :3]):
            raise ValueError('sprite no longer matches declared source')
        pictures = [thumbnail(rgb, (w, h)), thumbnail(sprite, (w, h)),
                    thumbnail(np.dstack((rgb, result.alpha.astype(np.uint16)*65535)), (w, h))]
        output = output_root/f'source-regions-layer-{layer}-state-{state:03d}.png'
        cv2.imwrite(str(output), comparison_frame(pictures, w if w % 2 == 0 else w+1,
            exact_height=h, labels=('ORIGINAL', 'CURRENT MASK', 'REGION PROPOSAL')))
        outputs[str(output)] = digest(output)
        row = dict(layer=layer, state=state, frame=data['home'], source_origin=[x, y],
                   report=result.report, image=str(output))
        rows.append(row)
        print(json.dumps({key: row[key] for key in ('layer', 'state', 'frame')}
                         | {key: result.report[key] for key in ('added_region_pixels', 'added_ink_pixels')}), flush=True)
    if any(digest(path) != value for path, value in bindings.items()):
        raise ValueError('inputs changed during review')
    (output_root/'source-regions-report.json').write_text(json.dumps(dict(
        status='source_region_completion_controls', inputs=bindings, outputs=outputs,
        controls=rows, plate_used=False, recomposition_scores_used=False,
        semantic_ownership_certified=False, default_extractor_changed=False), indent=2)+'\n')


if __name__ == '__main__':
    run()
