"""Replay exact old-metric art gains on matched null paths; no opacity decisions."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cadence.covariance_integer_drawing import _solve_blocks
from probes.probe_v13_trajectory_metric import _hash, _write, verified_bundle


def physical_profiles(images, backgrounds, precision):
    image, background, w = np.asarray(images, float), np.asarray(backgrounds, float), np.asarray(precision, float)
    if (image.ndim != 3 or image.shape[2:] != (3,) or image.shape[1:] != background.shape
            or not 2 <= len(background) <= 64 or not 1 <= len(image) <= 4096
            or not np.isfinite(image).all() or not np.isfinite(background).all()
            or (background < 0).any() or (background > 255).any()
            or w.shape != (3, 3) or not np.isfinite(w).all()
            or not np.allclose(w, w.T, atol=1e-12, rtol=0) or np.linalg.eigvalsh(w).min() <= 0):
        raise ValueError('bounded complete finite paths, code-range B and SPD channel precision required')
    b = background/255
    d = image/255-b
    mean_b = np.broadcast_to(b.mean(axis=0), (len(image), 3))
    mean_d = d.mean(axis=1)
    bc, dc = b-b.mean(axis=0), d-mean_d[:, None]
    vb = np.full(len(image), np.einsum('ti,ij,tj->', bc, w, bc))
    vd = np.einsum('kti,ij,ktj->k', dc, w, dc)
    bd = np.einsum('ti,ij,ktj->k', bc, w, dc)
    n = np.full(len(image), len(background))
    zero = np.zeros(len(image))
    alpha, p, _ = _solve_blocks(n, mean_b, mean_d, vb, vd, bd, zero, zero, w)
    residual = 255*p[:, None]-alpha[:, None, None]*background-(image-background)
    continuous = np.einsum('kti,ij,ktj->k', residual, w, residual)
    delta = image-background
    transparent = np.einsum('kti,ij,ktj->k', delta, w, delta)
    return dict(alpha=alpha, premultiplied=255*p, continuous_cost=continuous,
                transparent_cost=transparent, null_profile_gain=transparent-continuous)


def summarize(gains):
    return dict(minimum=float(np.min(gains)), median=float(np.median(gains)),
                mean=float(np.mean(gains)), q95=float(np.quantile(gains, .95)),
                q99=float(np.quantile(gains, .99)), maximum=float(np.max(gains)))


def run(directory, out):
    directory, out = Path(directory).resolve(), Path(out).resolve()
    metadata, bound = verified_bundle(directory)
    model_paths = [Path(path) for path in metadata['imported_files'] if path.endswith('grain-model.npz')]
    if len(model_paths) != 1:
        raise ValueError('one original frozen conditioning model required')
    conditioned_path = model_paths[0].parent/'fit-frozen.json'
    if str(conditioned_path) not in bound:
        raise ValueError('bound conditioned fit metadata required')
    conditioned = json.loads(conditioned_path.read_text())
    original_path = Path(conditioned['imported_baseline']['directory'])/'fit-frozen.json'
    if str(original_path) not in bound:
        raise ValueError('bound original covariance fit metadata required')
    original = json.loads(original_path.read_text())
    precision = np.asarray(original['drawings']['a']['covariance_metric']['precision'])
    if not np.array_equal(precision, original['drawings']['b']['covariance_metric']['precision']):
        raise ValueError('original drawings have different channel precision')
    out.mkdir(parents=True, exist_ok=False)
    names = ('probes/probe_v13_null_profile.py', 'eval/test_v13_null_profile.py',
             'cadence/covariance_integer_drawing.py', 'probes/probe_v13_trajectory_metric.py')
    producers = {}
    for name in names:
        path = out/'producers'/name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes((ROOT/name).read_bytes())
        producers[name] = _hash(path)
    _write(out/'design-frozen.json', dict(imported_files=bound, producers=producers,
        empirical_quantiles=[.95, .99], empirical_max_reported=True, probability_claim=False,
        old_rule=dict(endpoint_energy_factor=.25, complexity_dimensions=2),
        target_oracle_access=False, drawing_updates=False))
    design_hash = _hash(out/'design-frozen.json')
    reports, files = {}, {}
    for key, row in metadata['files'].items():
        with np.load(directory/row['path'], allow_pickle=False) as archive:
            data = {name: archive[name] for name in archive.files}
        source = metadata['probes'][key]
        b, e = data['target_backgrounds'], data['corrected']
        noise_energy = float(np.sum(source['original_conditional_marginal_energy']))
        # The existing J0 versus Jcontinuous rule is equivalent to this raw
        # cost cap. Its source-cost metric is unchanged in this replay.
        cap = .25*noise_energy + 4*noise_energy/len(b)
        query = physical_profiles(data['query_corrected_images'][None], b, precision)
        null = physical_profiles(b[None]+e, b, precision)
        profile = dict(identity=source['identity'], canonical_xy=source['canonical_xy'],
            source_ids=data['source_ids'].tolist(), noise_energy_sum=noise_energy,
            old_raw_null_excess_cap=cap, query={name: values[0].tolist() for name, values in query.items()},
            query_null_allowed_by_old_cost_cap=bool(query['null_profile_gain'][0] <= cap), groups={},
            opacity_decision=None, calibrated_probability_bound=False,
            limitations=['Complete matching null controls remain spatially transported nuisance assumptions.',
                'A nuisance-compatible art gain does not prove transparency; weak art can be indistinguishable.',
                'No domain, endpoint prior, drawing, grain or rendering was changed.',
                'Reported old cap omits its tiny separate arithmetic allowance.'])
        for group in (0, 1):
            gains = null['null_profile_gain'][data['groups'] == group]
            profile['groups'][str(group)] = dict(paths=len(gains), gain=summarize(gains),
                above_old_null_cap=int(np.count_nonzero(gains > cap)),
                query_gain_above_empirical_max=bool(query['null_profile_gain'][0] > np.max(gains)),
                at_least_256_paths=len(gains) >= 256)
        path = out/(key+'-profiles.npz')
        np.savez_compressed(path, **null, groups=data['groups'], precision=precision)
        files[key] = dict(path=path.name, sha256=_hash(path))
        reports[key] = profile
        print(json.dumps(dict(probe=key, **profile), allow_nan=False), flush=True)
    for path, expected in bound.items():
        if _hash(path) != expected:
            raise ValueError('matched null evidence changed during profile replay')
    for name, expected in producers.items():
        if _hash(ROOT/name) != expected or _hash(out/'producers'/name) != expected:
            raise ValueError('profile replay producer changed')
    _write(out/'report.json', dict(status='complete', probes=reports, files=files,
        producers=producers, imported_files=bound, design_sha256=design_hash,
        source_only=True, native_art_changed=False, output_video_changed=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    run(args.input, args.out)
