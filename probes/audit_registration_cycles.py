"""Audit retained registration alternatives without changing any graph estimate."""
import argparse
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def transformed(points, matrix):
    """Apply a source-to-target affine matrix to observed coordinates."""
    return np.asarray(points) @ matrix[:2, :2].T + matrix[:2, 2]


def resize_to_native(native_shape, analysis_shape):
    """Map analysis pixel centers to original centers under OpenCV resizing."""
    sy, sx = np.asarray(native_shape) / np.asarray(analysis_shape)
    return np.array([[sx, 0., (sx - 1.) / 2], [0., sy, (sy - 1.) / 2], [0., 0., 1.]])


def support_points(pair, hypothesis_index, observation):
    """Return that hypothesis's observed support in one endpoint frame."""
    name = 'source_points' if observation == pair['source'] else 'target_points'
    if observation not in (pair['source'], pair['target']):
        raise ValueError('observation is not a pair endpoint')
    points = np.asarray(pair['discovery'][name], np.float64)
    indices = pair['discovery']['hypotheses'][hypothesis_index]['support_indices']
    return points[indices]


def common_support(first, second):
    """Count shared cached feature coordinates, not overlap between large hulls."""
    a = set(map(tuple, np.round(np.asarray(first), 5)))
    b = set(map(tuple, np.round(np.asarray(second), 5)))
    intersection = len(a & b)
    return dict(shared_features=intersection, first_features=len(a), second_features=len(b),
                overlap_smaller=intersection / max(1, min(len(a), len(b))),
                jaccard=intersection / max(1, len(a | b)))


def path_steps(graph, cycle, selections=None):
    """Orient tree links from the direct edge's source to its target."""
    direct = graph['pairs'][cycle['edge_index']]
    node, steps = direct['source'], []
    for edge in cycle['path_edge_indices']:
        pair = graph['pairs'][edge]
        index = pair['selected'] if selections is None else selections.get(edge, pair['selected'])
        matrix = np.asarray(pair['discovery']['hypotheses'][index]['matrix'])
        if pair['source'] == node:
            neighbor, oriented = pair['target'], matrix
        elif pair['target'] == node:
            neighbor, oriented = pair['source'], np.linalg.inv(matrix)
        else:
            raise ValueError('cycle path does not form a contiguous sequence')
        steps.append(dict(edge_index=edge, hypothesis=index, source=node, target=neighbor, matrix=oriented))
        node = neighbor
    if node != direct['target']:
        raise ValueError('cycle path ends at wrong observation')
    return steps


def cycle_audit(graph, cycle, selections=None):
    """Measure composition and feature-identity joins for one fixed cycle."""
    direct = graph['pairs'][cycle['edge_index']]
    steps = path_steps(graph, cycle, selections)
    product = np.eye(3)
    for step in steps:
        product = step['matrix'] @ product
    selected_matrix = np.asarray(direct['matrix'])
    points = support_points(direct, direct['selected'], direct['source'])
    residual = np.linalg.norm(transformed(points, product) - transformed(points, selected_matrix), axis=1)
    joins = []
    wrapped = [dict(edge_index=cycle['edge_index'], hypothesis=direct['selected'],
                    source=direct['target'], target=direct['source'])] + steps
    for incoming, outgoing in zip(wrapped, wrapped[1:] + wrapped[:1]):
        node = incoming['target']
        a = support_points(graph['pairs'][incoming['edge_index']], incoming['hypothesis'], node)
        b = support_points(graph['pairs'][outgoing['edge_index']], outgoing['hypothesis'], node)
        joins.append(dict(observation=node, source_frame_index=int(graph['frame_indices'][node]),
                          incoming_edge=incoming['edge_index'], outgoing_edge=outgoing['edge_index'],
                          **common_support(a, b)))
    return dict(edge_index=cycle['edge_index'], source=direct['source'], target=direct['target'],
                original_status=cycle['status'], path_edge_indices=cycle['path_edge_indices'],
                selected_path=[{k: v for k, v in step.items() if k != 'matrix'} for step in steps],
                direct_matrix=selected_matrix.tolist(), path_matrix=product.tolist(),
                median_error=float(np.median(residual)), p90_error=float(np.percentile(residual, 90)),
                max_error=float(residual.max()), joins=joins,
                minimum_shared_features=min(join['shared_features'] for join in joins),
                minimum_overlap_smaller=min(join['overlap_smaller'] for join in joins))


def continuity_alternative(graph, cycle):
    """Select retained validated path hypotheses by observed feature continuity.

    The direct edge is fixed. A small dynamic program maximizes the summed
    neighboring feature overlap around that cycle. Closure
    error is measured only afterward and never influences hypothesis selection.
    This is an audit counterfactual, not a recovered layer or replacement graph.
    """
    direct = graph['pairs'][cycle['edge_index']]
    steps = path_steps(graph, cycle)
    initial = support_points(direct, direct['selected'], direct['source'])
    states = {None: (1., 0., {}, initial)}
    for step in steps:
        pair = graph['pairs'][step['edge_index']]
        options = [index for index, h in enumerate(pair['discovery']['hypotheses']) if h['validated']]
        updated = {}
        for index in options:
            source = support_points(pair, index, step['source'])
            target = support_points(pair, index, step['target'])
            candidates = []
            for weakest, total, selection, previous in states.values():
                overlap = common_support(previous, source)['overlap_smaller']
                candidates.append((min(weakest, overlap), total + overlap,
                                   dict(selection, **{str(step['edge_index']): index}), target))
            updated[index] = max(candidates, key=lambda candidate: (candidate[1], candidate[0]))
        states = updated
    final = support_points(direct, direct['selected'], direct['target'])
    ranked = []
    for weakest, total, selection, previous in states.values():
        overlap = common_support(previous, final)['overlap_smaller']
        ranked.append((min(weakest, overlap), total + overlap, selection))
    best = max(ranked, key=lambda candidate: (candidate[1], candidate[0]))
    selections = {int(edge): index for edge, index in best[2].items()}
    report = cycle_audit(graph, cycle, selections)
    report.update(selection_rule='maximize shared observed feature support at neighboring links; no cycle-error objective',
                  selections={str(edge): index for edge, index in selections.items()},
                  changed_edges=[edge for edge, index in selections.items()
                                 if graph['pairs'][edge]['selected'] != index])
    return report


def native_patch_scores(source, target, points, matrix, radius=12):
    """Compare fixed source patches to the target under a supplied native matrix.

    Raw RGB and spatially filtered diagnostics are both retained. No shift search,
    brightness fitting, mask selection, or reconstruction occurs. A low residual
    is conditional local support, not proof of unchanging whole-object artwork.
    """
    source_low = cv2.GaussianBlur(source, (9, 9), 1.2)
    target_low = cv2.GaussianBlur(target, (9, 9), 1.2)
    yy, xx = np.mgrid[-radius:radius + 1, -radius:radius + 1]
    offsets = np.stack((xx, yy), axis=-1)
    rows = []
    for point in points:
        source_xy = offsets + point
        target_xy = transformed(source_xy.reshape(-1, 2), matrix).reshape(source_xy.shape)
        valid = all((xy[..., 0] >= 5).all() and (xy[..., 0] <= source.shape[1] - 6).all()
                    and (xy[..., 1] >= 5).all() and (xy[..., 1] <= source.shape[0] - 6).all()
                    for xy in (source_xy, target_xy))
        row = dict(source_center_native=point.tolist(), observed=bool(valid))
        if valid:
            raw_a, raw_b, low_a, low_b = [cv2.remap(image, xy[..., 0].astype(np.float32),
                xy[..., 1].astype(np.float32), cv2.INTER_LINEAR)
                for image, xy in ((source, source_xy), (target, target_xy),
                                  (source_low, source_xy), (target_low, target_xy))]
            a = cv2.cvtColor(low_a, cv2.COLOR_BGR2GRAY).ravel()
            b = cv2.cvtColor(low_b, cv2.COLOR_BGR2GRAY).ravel()
            a, b = a - a.mean(), b - b.mean()
            denominator = np.linalg.norm(a) * np.linalg.norm(b)
            row.update(raw_rgb_mae=float(np.abs(raw_a - raw_b).mean()),
                       structure_rgb_mae=float(np.abs(low_a - low_b).mean()),
                       structure_rgb_p90=float(np.percentile(np.abs(low_a - low_b), 90)),
                       structure_ncc=float(np.dot(a, b) / denominator) if denominator > 1e-6 else None)
        rows.append(row)
    observed = [row for row in rows if row['observed']]
    summary = dict(attempted_patches=len(rows), observed_patches=len(observed))
    for key in ('raw_rgb_mae', 'structure_rgb_mae', 'structure_rgb_p90', 'structure_ncc'):
        values = [row[key] for row in observed if row[key] is not None]
        summary[key] = dict(p50=float(np.median(values)), p90=float(np.percentile(values, 90))) if values else None
    summary['structure_mae_below_2'] = sum(row['structure_rgb_mae'] < 2 for row in observed)
    return dict(summary=summary, patches=rows)


def hash_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('registration', type=Path)
    parser.add_argument('shot', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error('output must be a new directory')
    cv2.setNumThreads(4)
    graph = json.loads(args.registration.read_text())
    failed = sorted([cycle for cycle in graph['cycles'] if cycle['status'] == 'inconsistent_cycle'],
                    key=lambda cycle: cycle['p90_error'])
    if not failed:
        parser.error('this audit needs at least one conflicting cycle')
    all_cycles = [cycle_audit(graph, cycle) for cycle in graph['cycles']]
    alternatives = [continuity_alternative(graph, cycle) for cycle in failed]
    indices = {0, len(failed) // 2, len(failed) - 1}
    indices.add(min(range(len(failed)), key=lambda i: failed[i]['points']))
    indices.add(max(range(len(failed)), key=lambda i: len(failed[i]['path_edge_indices'])))
    representative = [failed[index] for index in sorted(indices)]
    pair_ids = sorted({edge for cycle in representative
                       for edge in [cycle['edge_index'], *cycle['path_edge_indices']]})
    args.out.mkdir(parents=True)
    parent_report = json.loads((args.registration.parent / 'report.json').read_text())
    source_manifest = {Path(row['path']).name: row['sha256'] for row in parent_report['sources']}
    hashes = {}

    @lru_cache(maxsize=6)
    def load(observation):
        source_index = graph['frame_indices'][observation]
        path = args.shot / f'f{source_index:05d}.png'
        digest = hash_file(path)
        if digest != source_manifest[path.name]:
            raise ValueError(f'source hash changed: {path}')
        hashes[str(path.resolve())] = digest
        raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if raw is None or raw.dtype != np.uint16:
            raise ValueError('native original must decode as uint16 BGR')
        return raw.astype(np.float32) / 257.

    native = load(0).shape[:2]
    resize = resize_to_native(native, graph['diagnostics']['analysis_shape'])
    native_pairs = []
    for count, edge in enumerate(pair_ids):
        pair = graph['pairs'][edge]
        source, target = load(pair['source']), load(pair['target'])
        hypotheses = pair['discovery']['hypotheses']
        points = np.asarray(pair['discovery']['source_points'])
        cohorts = []
        display = cv2.resize(np.clip(source, 0, 255).astype(np.uint8), (960, 540))
        palette = [(70, 230, 110), (40, 190, 250), (240, 160, 80), (190, 100, 240)]
        for index, hypothesis in enumerate(hypotheses):
            support = points[hypothesis['validation_indices']]
            kind = 'held-out feature support'
            if not len(support):
                support = points[hypothesis['training_indices']]
                kind = 'training support fallback, no independent validation cohort'
            occupied, selected = set(), []
            for point in support:
                cell = tuple(np.floor(point / 24).astype(int))
                if cell not in occupied:
                    occupied.add(cell)
                    selected.append(point)
            selected = np.asarray(selected[:64], np.float64).reshape(-1, 2)
            native_points = transformed(selected, resize)
            evaluations = []
            for alternative, proposed in enumerate(hypotheses):
                matrix = resize @ np.asarray(proposed['matrix']) @ np.linalg.inv(resize)
                evaluations.append(dict(hypothesis=alternative,
                    **native_patch_scores(source, target, native_points, matrix)))
            cohorts.append(dict(hypothesis=index, selection=kind, grid_cell_analysis=24,
                                max_patches=64, evaluations=evaluations))
            color = palette[index % len(palette)]
            for point in support:
                xy = tuple(np.rint(transformed(point[None], resize)[0] / 2).astype(int))
                cv2.circle(display, xy, 3, color, 1, cv2.LINE_AA)
            label = f'H{index} {hypothesis["model"]} valid={hypothesis["validated"]} selected={index == pair["selected"]}'
            cv2.putText(display, label, (12, 25 + index * 23), cv2.FONT_HERSHEY_SIMPLEX, .52, color, 1, cv2.LINE_AA)
        overlay = f'pair-{edge:03d}-{pair["source"]:03d}-{pair["target"]:03d}-supports.jpg'
        cv2.imwrite(str(args.out / overlay), display, [cv2.IMWRITE_JPEG_QUALITY, 95])
        native_pairs.append(dict(edge_index=edge, source=pair['source'], target=pair['target'],
            selected=pair['selected'], status=pair['status'], overlay=overlay, cohorts=cohorts,
            hypotheses=[dict(index=index, validated=h['validated'], matrix=h['matrix'], model=h['model'],
                support_count=len(h['support_indices']), source_coverage=h['source_coverage'],
                validation=h['validation']) for index, h in enumerate(hypotheses)]))
        print(f'Audited native link {count + 1}/{len(pair_ids)}: {pair["source"]}->{pair["target"]}', flush=True)
    for row in native_pairs:
        path = args.out / row['overlay']
        row['overlay_sha256'] = hash_file(path)
    report = dict(registration_path=str(args.registration.resolve()), registration_sha256=hash_file(args.registration),
        parent_report_sha256=hash_file(args.registration.parent / 'report.json'),
        source_hashes=hashes, native_shape=list(native), analysis_shape=graph['diagnostics']['analysis_shape'],
        native_from_analysis=resize.tolist(), cycles=all_cycles, continuity_alternatives=alternatives,
        representative_cycle_edges=[cycle['edge_index'] for cycle in representative], native_pairs=native_pairs,
        scope='read-only diagnosis; no graph, source, layer mask, or motion trajectory changed',
        limitations=['Patch selection is conditional on existing matched feature support.',
                     'Filtered photometry tolerates some grain but is not a calibrated noise test.',
                     'Shared cached features are identity evidence for local material, not complete semantic layers.',
                     'Continuity alternatives are counterfactual diagnostics, not accepted replacement registration.'])
    producer = args.out / 'producer.py'
    producer.write_bytes(Path(__file__).read_bytes())
    report['producer_sha256'] = hash_file(producer)
    (args.out / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps(dict(cycles=len(all_cycles), conflicts=len(failed),
        continuity_alternatives_below_original_tolerance=sum(row['p90_error'] <= failed[index]['tolerance']
            for index, row in enumerate(alternatives)), native_links=len(native_pairs)), indent=2))


if __name__ == '__main__':
    main()
