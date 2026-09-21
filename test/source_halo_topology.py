"""Eight reviewed source spots: alpha topology only, never an ownership gate."""
import json
from pathlib import Path

import cv2
import numpy as np

from compare_layers import manifest, require, review_outputs
from layer_files import state_paths
from result_paths import RESULT_ROOT
from review_source_outline import expand_mask
from support_diagnostic import digest, picture, verify


CASES = ((3, 8, 1765, 483, 'character'), (3, 10, 1631, 483, 'character'),
         (3, 18, 1430, 633, 'character'), (3, 8, 1851, 568, 'character'),
         (3, 10, 1722, 558, 'character'), (3, 18, 1315, 691, 'character'),
         (1, 33, 865, 765, 'background'), (1, 39, 670, 673, 'background'))


def closest(mask, point):
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return None
    distance = (xs-point[0])**2+(ys-point[1])**2
    selected = int(np.argmin(distance))
    return [int(xs[selected]), int(ys[selected])], float(np.sqrt(distance[selected]))


def topology(mask, point):
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    found = closest(mask, point)
    require(found is not None, 'nonempty reviewed source alpha required')
    anchor, distance = found
    component = int(labels[anchor[1], anchor[0]])
    part = labels == component
    row = dict(alpha_at_point=bool(mask[point[1], point[0]]), foreground_pixels=int(mask.sum()),
        foreground_components=count-1, nearest_alpha_xy=anchor, nearest_alpha_distance=distance,
        anchor_component=component, anchor_component_pixels=int(part.sum()),
        anchor_component_bbox=stats[component, :4].tolist(),
        largest_alpha_component_pixels=int(stats[1:, cv2.CC_STAT_AREA].max()), cores=[])
    for size in (3, 5, 7):
        core = cv2.erode(part.astype(np.uint8), np.ones((size, size), np.uint8),
                        borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(core.astype(np.uint8), connectivity=8)
        found = closest(core, point)
        item = dict(kernel=size, component_core_pixels=int(core.sum()), core_components=count-1)
        if found is not None:
            xy, gap = found
            label = int(labels[xy[1], xy[0]])
            dominant = 1+int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
            item.update(nearest_core_xy=xy, nearest_core_distance=gap,
                nearest_core_component_pixels=int(stats[label, cv2.CC_STAT_AREA]),
                largest_core_component_pixels=int(stats[dominant, cv2.CC_STAT_AREA]),
                nearest_core_connected_to_dominant=label == dominant,
                nearest_alpha_to_core_distance=closest(core, anchor)[1])
        row['cores'].append(item)
    return row


def run():
    layers, output = RESULT_ROOT/'aligned', RESULT_ROOT/'diagnostics'
    scene, _, _, _, bindings = manifest(layers)
    source_path, outline_path = layers/'source-report.json', output/'source-clear-outline.json'
    source = json.loads(source_path.read_bytes())
    outline = json.loads(outline_path.read_bytes())
    verify(outline['input_bindings'])
    verify(outline['output_bindings'])
    require(all(outline['input_bindings'].get(k) == v for k, v in bindings.items()), 'current layers changed')
    bindings.update(outline['input_bindings'])
    masks_path = output/'source-clear-outline.npz'
    for path in (source_path, outline_path, masks_path, Path(__file__).resolve()):
        bindings[str(path)] = digest(path)
    files = review_outputs(output, ('source-halo-topology.json',), bindings)
    source_rows = {(row['layer'], row['state']): row for row in source['state_rows']}
    outlines = {(row['layer'], row['state']): row for row in outline['states']}
    paths = {layer['layer']: state_paths(layers, layer) for layer in scene['layers']}
    rows = []
    threads = cv2.getNumThreads()
    cv2.setNumThreads(1)
    try:
        with np.load(masks_path, allow_pickle=False) as archive:
            for layer, state, x, y, ownership in CASES:
                row, control = source_rows[layer, state], outlines[layer, state]
                alpha = picture(paths[layer][state], 4)[..., 3] > 0
                added = expand_mask(archive[control['masks']['accepted']], control['shape'])
                ox, oy = row['crop_origin']
                point = x-ox, y-oy
                require(0 <= point[0] < alpha.shape[1] and 0 <= point[1] < alpha.shape[0], 'point outside source')
                rows.append(dict(layer=layer, state=state, home=row['home'], source_xy=[x, y],
                    crop_origin=[ox, oy], local_xy=list(point), reviewed_ownership=ownership,
                    original_alpha=topology(alpha, point), expanded_alpha=topology(alpha | added, point)))
    finally:
        cv2.setNumThreads(threads)
    verify(bindings)
    report = dict(status='complete_read_only_eight_spot_alpha_topology', spots=rows,
        input_bindings=bindings, output_bindings={},
        scope=dict(changed_current=False, inference_gate=False, threshold_tuning=False,
            note='Nearest alpha uses Euclidean distance with row-major ties. Cores are square3/5/7 erosion '
                 'of that original connected component. A separated nearest core indicates an erosion-scale '
                 'connection, not semantic ownership; even a large connected core can contain background. '
                 'This is not an exhaustive graph articulation/bottleneck-width measurement.'))
    files['source-halo-topology.json'].write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    for row in rows:
        print(json.dumps({key: row[key] for key in ('layer', 'state', 'source_xy', 'reviewed_ownership')}
            | {mode: dict(component=row[mode]['anchor_component_pixels'],
                 nearest_core=[r.get('nearest_core_distance') for r in row[mode]['cores']],
                 core_component=[r.get('nearest_core_component_pixels') for r in row[mode]['cores']],
                 dominant=[r.get('nearest_core_connected_to_dominant') for r in row[mode]['cores']])
               for mode in ('original_alpha', 'expanded_alpha')}))
    return report


if __name__ == '__main__':
    run()
