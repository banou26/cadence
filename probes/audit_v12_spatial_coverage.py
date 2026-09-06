"""Post-freeze spatial-query coverage and existing-error intersection audit."""
import argparse
from collections import Counter
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from probes.audit_v11_complexity import arrays, fixture
from probes.audit_v11_conditioned_grain import read, write, sha


def run(args):
    output = args.out/'coverage-audit.json'
    if output.exists():
        raise ValueError('completed coverage audit is never overwritten')
    frozen = read(args.run/'all-fits-frozen.json')
    assert frozen['all_candidates_fixed_before_any_oracle_scoring']
    fit_path = args.run/'grain/fit-frozen.json'
    assert sha(fit_path) == frozen['cases']['grain']['fit_sha256']
    fit = read(fit_path)
    baseline_path = args.baseline/'grain/fit-frozen.json'
    baseline_marker = read(args.baseline/'all-fits-frozen.json')
    assert sha(baseline_path) == baseline_marker['cases']['grain']['fit_sha256']
    baseline = read(baseline_path)
    assert fit['source_hashes'] == baseline['source_hashes']
    verified = {}
    for directory, meta in ((args.run/'grain', fit), (args.baseline/'grain', baseline)):
        for label in ('a', 'b'):
            item = meta['files'][label]
            path = directory/item['path']
            assert sha(path) == item['sha256']
            verified[str(path)] = item['sha256']
    model_path = args.run/'grain'/fit['files']['spatial-model']['path']
    assert sha(model_path) == fit['files']['spatial-model']['sha256']
    verified[str(model_path)] = fit['files']['spatial-model']['sha256']
    context_path = Path(fit['imported_conditioned_directory'])/'fit-frozen.json'
    assert sha(context_path) == fit['imported_files'][str(context_path)]
    case = fixture(read(context_path))
    current = arrays(args.run/'grain', fit, '')
    previous = arrays(args.baseline/'grain', baseline, '')
    with np.load(model_path) as archive:
        accepted = archive['spatial_accepted']
    counts = {identity: np.zeros(case.local_shape, np.int32) for identity in ('a', 'b')}
    h, w = case.local_shape
    sh, sw = case.screen_shape
    for source_id in range(49):
        tx, ty = case.source_local_to_screen(source_id)[:2, 2].astype(int)
        x0, y0, x1, y1 = max(0, tx), max(0, ty), min(sw, tx+w), min(sh, ty+h)
        if x1 > x0 and y1 > y0:
            counts[case.drawing_id_at_source(source_id)][y0-ty:y1-ty, x0-tx:x1-tx] += accepted[source_id, y0:y1, x0:x1]
    assert sum(int(value.sum()) for value in counts.values()) == int(accepted.sum()) == fit['spatial_summary']['accepted_queries']
    yy, xx = np.indices(case.local_shape)
    edge_distance = np.minimum.reduce((xx, yy, w-1-xx, h-1-yy))
    changed = {}
    by_drawing = {}
    for identity in ('a', 'b'):
        changed[identity] = ((current[identity]['alpha'] != previous[identity]['alpha'])
            | (current[identity]['premultiplied'] != previous[identity]['premultiplied']).any(axis=-1))
        mask = changed[identity]
        ys, xs = np.nonzero(mask)
        by_drawing[identity] = dict(changed_texels=int(mask.sum()),
            changed_bbox_xyxy=[int(xs.min()), int(ys.min()), int(xs.max()+1), int(ys.max()+1)] if len(xs) else None,
            changed_without_spatial_query=int((mask & (counts[identity] == 0)).sum()),
            accepted_texels=int((counts[identity] > 0).sum()),
            accepted_source_queries=int(counts[identity].sum()),
            accepted_distance_to_canvas_edge_histogram={
                str(int(distance)): int(counts[identity][edge_distance == distance].sum())
                for distance in np.unique(edge_distance[counts[identity] > 0])},
            changed_distance_to_canvas_edge_histogram={
                str(int(distance)): int((mask & (edge_distance == distance)).sum())
                for distance in np.unique(edge_distance[mask])})
    material_path = args.best_audit/'material-audit.json'
    material = read(material_path)
    assert material['freeze_sha256'] == sha(args.baseline/'all-fits-frozen.json')
    old = material['error_pixels']
    intersections = Counter()
    touched = []
    for row in old:
        identity = row['drawing_id']
        flags = {}
        for kind in ('query', 'donor'):
            x, y = row[kind+'_local_xy']
            inside = 0 <= x < w and 0 <= y < h
            flags[kind+'_fit_changed'] = bool(inside and changed[identity][y, x])
            flags[kind+'_has_spatial_query'] = bool(inside and counts[identity][y, x] > 0)
        for flag, value in flags.items():
            intersections[flag] += value
        if any(flags.values()):
            touched.append(dict(output_index=row['output_index'], screen_xy=row['screen_xy'],
                drawing_id=identity, query_local_xy=row['query_local_xy'], donor_local_xy=row['donor_local_xy'],
                previous_error=row['max_error'], material=row['query_material'], **flags))
    write(output, dict(status='complete', producer_sha256=sha(__file__), verified_files=verified,
        run_freeze_sha256=sha(args.run/'all-fits-frozen.json'), baseline_material_sha256=sha(material_path),
        source_id_geometry_only=True, by_drawing=by_drawing, old_error_pixel_frames=len(old),
        old_error_intersections=dict(intersections), touched_old_error_rows=touched,
        interpretation='source-query and exact canonical-array changes only; global quality is evaluated separately in pixel-audit.json'))
    print(dict(by_drawing=by_drawing, old_error_intersections=dict(intersections)), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=ROOT/'work/decomposition-v12/spatial-review')
    parser.add_argument('--baseline', type=Path, default=ROOT/'work/decomposition-v11/complexity-review')
    parser.add_argument('--best-audit', type=Path, default=ROOT/'work/decomposition-v11/complexity-independent-audit')
    parser.add_argument('--out', type=Path, required=True)
    run(parser.parse_args())

