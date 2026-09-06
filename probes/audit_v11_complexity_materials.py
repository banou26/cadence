"""Post-freeze sparse material attribution; never input to a recovery model."""
import argparse
from collections import Counter
from fractions import Fraction
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from probes.audit_v11_complexity import arrays, fixture, composite
from probes.audit_v11_conditioned_grain import read, write, sha
from probes.probe_hd_drawing import _observation_hash


def material(alpha):
    return 'transparent' if alpha == 0 else 'opaque' if alpha == 1 else 'fractional'


def local_sample(drawing, position, x, y, *, default=0):
    lx, ly = x-int(position[0]), y-int(position[1])
    inside = 0 <= ly < drawing.shape[0] and 0 <= lx < drawing.shape[1]
    return drawing[ly, lx] if inside else default


def run(args):
    audit = read(args.out/'pixel-audit.json')
    assert audit['status'] == 'complete'
    assert sha(args.run/'all-fits-frozen.json') == audit['run_freeze_sha256']
    assert read(args.run/'all-fits-frozen.json')['all_candidates_fixed_before_any_oracle_scoring']
    current_meta = read(args.run/'grain/fit-frozen.json')
    prior_meta = read(args.conditioned/'grain/fit-frozen.json')
    assert current_meta['source_hashes'] == prior_meta['source_hashes']
    current = arrays(args.run/'grain', current_meta, '')
    prior = arrays(args.conditioned/'grain', prior_meta, 'drawing-')
    bindings = {}
    for directory, meta, keys in ((args.run/'grain', current_meta, ('a', 'b', 'diagnostics-a', 'diagnostics-b')),
                                  (args.conditioned/'grain', prior_meta, ('drawing-a', 'drawing-b'))):
        for key in keys:
            item = meta['files'][key]
            path = directory/item['path']
            assert sha(path) == item['sha256']
            bindings[str(path)] = item['sha256']
    case = fixture(prior_meta)
    states = {}
    for identity in ('a', 'b'):
        with np.load(args.run/'grain'/current_meta['files']['diagnostics-'+identity]['path']) as archive:
            states[identity] = archive['state']
    truth = {identity: dict(premultiplied=case.truth.premultiplied[identity],
                           alpha=case.truth.alpha[identity],
                           supported=np.ones(case.local_shape, bool)) for identity in ('a', 'b')}
    canonical = {}
    for identity in ('a', 'b'):
        a, old, expected = current[identity]['alpha'], prior[identity]['alpha'], truth[identity]['alpha']
        valid = current[identity]['supported']
        thin = case.truth.thin_appendage[identity] & (expected > 0) & valid
        opaque, partial = (expected == 1) & valid, (expected > 0) & (expected < 1) & valid
        canonical[identity] = dict(
            supported=int(valid.sum()), true_opaque=int(opaque.sum()), true_fractional=int(partial.sum()),
            true_transparent_painted=int(((expected == 0) & valid & (a > 0)).sum()),
            true_opaque_not_opaque=int((opaque & (a < 1)).sum()),
            true_opaque_erased=int((opaque & (a == 0)).sum()),
            newly_erased_opaque=int((opaque & (a == 0) & (old > 0)).sum()),
            new_fractional_to_transparent=int((partial & (a == 0) & (old > 0)).sum()),
            new_fractional_to_opaque=int((partial & (a == 1) & (old < 1)).sum()),
            marked_thin_supported=int(thin.sum()), marked_thin_erased=int((thin & (a == 0)).sum()),
            marked_thin_newly_erased=int((thin & (a == 0) & (old > 0)).sum()),
            marked_thin_new_fractional_endpoint=int((thin & partial & (a != old) & ((a == 0) | (a == 1))).sum()))
    transforms = [case.source_local_to_screen(i)[:2, 2].astype(int) for i in range(49)]
    front_p, front_a = case.truth._occluder
    totals = Counter()
    material_counts, mechanisms, primary = Counter(), Counter(), Counter()
    new_material_counts, new_mechanisms = Counter(), Counter()
    rows, frames = [], []
    previous = None
    for frame in audit['cases']['grain']['frames']:
        if not (frame['current_bad'] or frame['conditioned_bad']):
            continue
        index = frame['output_index']
        position = Fraction(index*24, 60)
        donor = position.numerator//position.denominator
        fraction, identity = float(position-donor), case.drawing_id_at_source(donor)
        source_position = transforms[donor]
        query_position = np.rint((1-fraction)*source_position+fraction*transforms[min(donor+1, 48)]).astype(int)
        h, w = case.local_shape
        sh, sw = case.screen_shape
        x0 = max(0, min(source_position[0], query_position[0]))
        y0 = max(0, min(source_position[1], query_position[1]))
        x1 = min(sw, max(source_position[0], query_position[0])+w)
        y1 = min(sh, max(source_position[1], query_position[1])+h)
        assert x1 > x0 and y1 > y0
        region, offset = np.s_[y0:y1, x0:x1], np.array([x0, y0])
        if donor != previous:
            previous = donor
            source = case.source_observation(donor)
            assert _observation_hash(source) == current_meta['source_hashes'][str(donor)]
            source_background = case.truth.background_at(source.time)
        backgrounds = (source_background[region], case.truth.background_at(index/60)[region])
        positions = (source_position-offset, query_position-offset)
        fitted = {}
        known = np.ones((y1-y0, x1-x0), bool)
        for key, drawing in (('current', current[identity]), ('conditioned', prior[identity]), ('truth', truth[identity])):
            fitted[key] = []
            for transform, background in zip(positions, backgrounds, strict=True):
                image, supported = composite(drawing, transform, background, front_p[region], front_a[region])
                fitted[key].append(image)
                known &= supported
        source_rgb = source.image[region].astype(float)
        result = {key: np.clip(value[1].astype(float)+source_rgb-value[0], 0, 255).astype(np.float32)
                  for key, value in fitted.items()}
        errors = {key: np.abs(value-result['truth']).max(axis=-1) for key, value in result.items() if key != 'truth'}
        bad = {key: known & (value > 4) for key, value in errors.items()}
        new = bad['current'] & ~bad['conditioned']
        resolved = bad['conditioned'] & ~bad['current']
        counts = dict(current_bad=int(bad['current'].sum()), conditioned_bad=int(bad['conditioned'].sum()),
                      newly_bad_vs_conditioned=int(new.sum()), resolved_vs_conditioned=int(resolved.sum()))
        assert all(value == frame[key] for key, value in counts.items()), (index, counts, frame)
        totals.update(counts)
        frames.append(dict(output_index=index, crop_xywh=[int(x0), int(y0), int(x1-x0), int(y1-y0)], **counts))
        for cy, cx in zip(*np.nonzero(bad['current']), strict=True):
            x, y = int(cx+x0), int(cy+y0)
            query_truth_alpha = float(local_sample(truth[identity]['alpha'], query_position, x, y))
            source_truth_alpha = float(local_sample(truth[identity]['alpha'], source_position, x, y))
            query_error = fitted['current'][1][cy, cx].astype(float)-fitted['truth'][1][cy, cx]
            held_error = fitted['truth'][0][cy, cx].astype(float)-fitted['current'][0][cy, cx]
            query_large, held_large = np.max(np.abs(query_error)) > 4, np.max(np.abs(held_error)) > 4
            mechanism = ('both_query_and_held' if query_large and held_large else 'query_only' if query_large
                         else 'held_residual_only' if held_large else 'two_subthreshold_terms')
            category = material(query_truth_alpha)
            key = category+' query / '+material(source_truth_alpha)+' donor'
            material_counts[key] += 1
            mechanisms[mechanism] += 1
            primary['held_residual_only' if mechanism == 'held_residual_only' else category+'_query'] += 1
            is_new = bool(new[cy, cx])
            if is_new:
                new_material_counts[key] += 1
                new_mechanisms[mechanism] += 1
            local_x, local_y = (np.array([x, y])-query_position).tolist()
            rows.append(dict(output_index=index, source_id=donor, drawing_id=identity, screen_xy=[x, y],
                query_local_xy=[int(local_x), int(local_y)],
                donor_local_xy=[int(x-source_position[0]), int(y-source_position[1])],
                newly_bad_vs_conditioned=is_new, query_material=category, donor_material=material(source_truth_alpha),
                mechanism=mechanism, max_error=float(errors['current'][cy, cx]),
                conditioned_max_error=float(errors['conditioned'][cy, cx]),
                query_truth_alpha=query_truth_alpha, donor_truth_alpha=source_truth_alpha,
                query_alpha=float(local_sample(current[identity]['alpha'], query_position, x, y)),
                conditioned_query_alpha=float(local_sample(prior[identity]['alpha'], query_position, x, y)),
                donor_alpha=float(local_sample(current[identity]['alpha'], source_position, x, y)),
                conditioned_donor_alpha=float(local_sample(prior[identity]['alpha'], source_position, x, y)),
                query_state=int(local_sample(states[identity], query_position, x, y, default=-2)),
                query_fit_error_bgr=query_error.tolist(), held_model_error_bgr=held_error.tolist(),
                actual_source_grain_bgr=(source_rgb[cy, cx]-fitted['truth'][0][cy, cx]).tolist(),
                query_marked_thin=bool(local_sample(case.truth.thin_appendage[identity], query_position, x, y))))
    expected = audit['cases']['grain']['totals']
    assert all(count == expected[key] for key, count in totals.items())
    assert len(rows) == expected['current_bad']
    report = dict(status='complete', producer_sha256=sha(__file__),
        pixel_audit_sha256=sha(args.out/'pixel-audit.json'), candidate_files_verified=bindings,
        freeze_sha256=sha(args.run/'all-fits-frozen.json'), canonical=canonical, totals=dict(totals),
        mutually_exclusive_primary=dict(primary), query_donor_materials=dict(material_counts),
        error_mechanisms=dict(mechanisms), newly_bad_query_donor_materials=dict(new_material_counts),
        newly_bad_mechanisms=dict(new_mechanisms), frames=frames, error_pixels=rows,
        definitions=dict(
            threshold='strict max absolute BGR error >4 code values, same frozen quality metric',
            material='oracle alpha exactly 0 transparent, exactly 1 opaque, otherwise fractional; outside canvas alpha 0',
            residual_only='query fit error <=4 but model error in held source residual >4; not pure grain',
            primary='held-residual-only first; otherwise query material. Detailed query/donor cross-table is independent.',
            grain='original source grain appears identically in candidate and oracle reference; source fitting error is separate',
            sparse_domain='union of donor/query finite canvases; outside both all treatments equal supplied context exactly',
            thin='fixture-declared one-pixel appendage mask only, not a detector for every thin or isolated art feature',
            scope='post-freeze diagnosis only; no fit, mask, donor, parameter, or candidate changed'))
    write(args.out/'material-audit.json', report)
    print(dict(totals=report['totals'], primary=report['mutually_exclusive_primary'],
               mechanisms=report['error_mechanisms'], canonical=canonical), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=ROOT/'work/decomposition-v11/complexity-review')
    parser.add_argument('--conditioned', type=Path, default=ROOT/'work/decomposition-v11/conditioned-grain-review')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if (args.out/'material-audit.json').exists():
        parser.error('material-audit.json already exists; refusing overwrite')
    run(args)
