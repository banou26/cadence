"""Test translation-difference transport, not a replacement renderer.

The exact model is I_k(x) = P(x) + B(x-d_k). Held additive light is part of P.
Varying opacity, redraws, clipping, and unsupported spatial frequencies violate
or underdetermine that model. Every result remains an experimental candidate.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy import fft

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.layered import load_frames, output16, preview
from cadence.layers import warp_image, warp_validity


def transport_differences(frames, shifts, target_shift, *, regularization=1e-4,
                          pad=0):
    """Return an anchored spectral candidate and observability diagnostics.

Inputs are finite float RGB/BGR images and source-to-destination (dx,dy)
translations relative to the first frame. No mask or semantic prior is used.
The regularized least-squares plate only uses observed temporal differences;
unsupported frequencies contribute no correction. Reflection padding reduces
periodic frame-border coupling but does not make those borders observed.
"""
    frames = np.asarray(frames)
    shifts = np.asarray(shifts, np.float64)
    target_shift = np.asarray(target_shift, np.float64)
    if (frames.ndim != 4 or frames.shape[-1] != 3 or len(frames) < 2
            or not np.isfinite(frames).all()):
        raise ValueError('at least two finite (H,W,3) frames are required')
    if (shifts.shape != (len(frames), 2) or not np.isfinite(shifts).all()
            or not np.allclose(shifts[0], 0) or target_shift.shape != (2,)
            or not np.isfinite(target_shift).all()):
        raise ValueError('finite relative (dx,dy) shifts must start at zero')
    if regularization <= 0 or not np.isfinite(regularization):
        raise ValueError('regularization must be finite and positive')
    if not isinstance(pad, int) or pad < 0:
        raise ValueError('pad must be a nonnegative integer')
    source = frames[0].astype(np.float32)
    h, w = source.shape[:2]
    hp, wp = h + 2 * pad, w + 2 * pad
    fy = fft.fftfreq(hp)[:, None]
    fx = fft.rfftfreq(wp)[None, :]
    numerator = np.zeros((hp, wp // 2 + 1, 3), np.complex64)
    energy = np.zeros((hp, wp // 2 + 1), np.float64)
    operators = []
    differences = []
    for frame, shift in zip(frames[1:], shifts[1:]):
        operator = np.expm1(-2j * np.pi * (fx * shift[0] + fy * shift[1]))
        difference = (frame - source).astype(np.float32)
        if pad:
            difference = np.pad(difference, ((pad, pad), (pad, pad), (0, 0)),
                                mode='reflect')
        spectrum = fft.rfft2(difference, axes=(0, 1), workers=2)
        numerator += operator.conj()[..., None] * spectrum
        energy += np.abs(operator) ** 2
        operators.append(operator)
        differences.append(spectrum)
    plate = numerator / (energy + regularization)[..., None]
    target_operator = np.expm1(-2j * np.pi * (
        fx * target_shift[0] + fy * target_shift[1]))
    correction = fft.irfft2(plate * target_operator[..., None], s=(hp, wp),
                            axes=(0, 1), workers=2).astype(np.float32)
    residual = np.zeros((hp, wp), np.float32)
    for operator, difference in zip(operators, differences):
        error = fft.irfft2(plate * operator[..., None] - difference,
                          s=(hp, wp), axes=(0, 1), workers=2)
        residual += np.mean(np.abs(error), axis=2) / len(operators)
    if pad:
        correction = correction[pad:-pad, pad:-pad]
        residual = residual[pad:-pad, pad:-pad]
    gain = np.abs(target_operator) * np.sqrt(energy) / (energy + regularization)
    needed = np.abs(target_operator) > .01
    report = dict(
        model='held additive foreground plus one translated plate',
        regularization=regularization, padding=pad,
        spectral_bin_count=int(energy.size),
        target_needed_bins=int(needed.sum()),
        target_needed_low_observability_bins=int(((energy < regularization) & needed).sum()),
        maximum_noise_gain=float(gain.max()),
        fitted_difference_mae=float(residual.mean()),
        fitted_difference_p99=float(np.quantile(residual, .99)),
        correction_mae=float(np.abs(correction).mean()),
        correction_p99=float(np.quantile(np.abs(correction), .99)),
        out_of_range_pixels=int(np.count_nonzero(
            ((source + correction) < 0).any(axis=2) | ((source + correction) > 255).any(axis=2))),
        exact_anchor=bool(np.array_equal(source + correction, source))
        if np.all(target_shift == 0) else None,
    )
    return source + correction, residual, report


def synthetic_fixture(*, opaque=False, noise=0):
    """Independent analytic textured plate and static additive light fixture."""
    h, w = 160, 256
    y, x = np.mgrid[:h, :w].astype(np.float64)
    rng = np.random.default_rng(7193)
    modes = [(int(rng.integers(1, 25)), int(rng.integers(-12, 13)),
              float(rng.uniform(-np.pi, np.pi)), rng.uniform(1, 5, 3))
             for _ in range(32)]
    glow = np.exp(-((x - 94) ** 2 / 26 ** 2 + (y - 57) ** 2 / 24 ** 2))
    emission = glow[..., None] * np.array([7, 43, 82])
    transmission = np.ones((h, w), np.float64)
    if opaque:
        shape = ((x - 175) / 34) ** 2 + ((y - 94) / 58) ** 2 < 1
        shape |= (np.abs(y - (.43 * x + 38)) < 1.2) & (x > 115)
        transmission[shape] = 0
        emission[shape] = (41, 70, 111)
        emission[(np.abs(x - 176) < 1.4) & shape] = (5, 9, 12)

    def observed(shift, *, grain=False):
        plate = np.full((h, w, 3), 66., np.float64)
        for kx, ky, phase, amplitude in modes:
            wave = np.cos(2 * np.pi * (
                kx * (x - shift[0]) / w + ky * (y - shift[1]) / h) + phase)
            plate += wave[..., None] * amplitude
        result = emission + transmission[..., None] * plate
        if grain:
            result += rng.normal(0, noise, result.shape)
        return result.astype(np.float32)

    shifts = np.array([[0, 0], [-7.35, .07], [-14.62, -.03]])
    return np.stack([observed(s, grain=True) for s in shifts]), shifts, observed, transmission


def local_transport(frames, shifts, target_shift, *, tile=128, stride=32,
                    regularization=.1, residual_limit=1.5):
    """Blend local spectral candidates and expose model-based abstention.

Three observed inputs are required for a nontrivial held-model residual. A
smooth residual gate reduces correction where that model fails; it does not
certify the other pixels, and a zero correction deliberately holds the source.
The gate and fixed grid do not use object or evaluation-region coordinates.
"""
    frames = np.asarray(frames)
    if len(frames) < 3 or tile < 16 or tile % 2 or not 0 < stride <= tile // 2:
        raise ValueError('use three frames, an even tile >=16, and stride <= tile/2')
    if not np.isfinite(residual_limit) or residual_limit <= 0:
        raise ValueError('residual limit must be finite and positive')
    h, w = frames.shape[1:3]
    pad = tile
    padded = np.pad(frames, ((0, 0), (pad, pad), (pad, pad), (0, 0)), mode='reflect')
    weight = np.maximum(np.outer(np.hanning(tile), np.hanning(tile)), 1e-8).astype(np.float32)
    sums = np.zeros((h, w, 3), np.float64)
    gated_sums = np.zeros_like(sums)
    coverage = np.zeros((h, w), np.float64)
    confidence = np.zeros((h, w), np.float64)
    residual_sum = np.zeros((h, w), np.float64)
    count = 0
    for y in range(-tile // 2, h, stride):
        for x in range(-tile // 2, w, stride):
            inputs = padded[:, pad + y:pad + y + tile, pad + x:pad + x + tile]
            candidate, residual, _ = transport_differences(
                inputs, shifts, target_shift, regularization=regularization)
            correction = candidate - inputs[0]
            local_residual = cv2.GaussianBlur(residual, (0, 0), tile / 12)
            gate = np.exp(-(local_residual / residual_limit) ** 2)
            y0, x0, y1, x1 = max(0, y), max(0, x), min(h, y + tile), min(w, x + tile)
            source = np.s_[y0 - y:y1 - y, x0 - x:x1 - x]
            target = np.s_[y0:y1, x0:x1]
            weighted = weight[source]
            sums[target] += correction[source] * weighted[..., None]
            gated_sums[target] += correction[source] * (weighted * gate[source])[..., None]
            coverage[target] += weighted
            confidence[target] += weighted * gate[source]
            residual_sum[target] += weighted * residual[source]
            count += 1
    if not np.all(coverage > 0):
        raise RuntimeError('local window coverage is incomplete')
    ungated = frames[0] + (sums / coverage[..., None]).astype(np.float32)
    gated = frames[0] + (gated_sums / coverage[..., None]).astype(np.float32)
    confidence = (confidence / coverage).astype(np.float32)
    residual = (residual_sum / coverage).astype(np.float32)
    return ungated, gated, confidence, dict(
        tile=tile, stride=stride, tiles=count, regularization=regularization,
        residual_limit=residual_limit, mean_confidence=float(confidence.mean()),
        confidence_below_half_pixels=int((confidence < .5).sum()),
        fitted_difference_mae=float(residual.mean()),
        warning='Low confidence suppresses motion; confidence is not a correctness probability.')


def _metrics(candidate, truth, region=None):
    error = np.abs(candidate - truth)
    if region is not None:
        error = error[region]
    return dict(mae=float(error.mean()), p99=float(np.quantile(error, .99)),
                maximum=float(error.max()),
                pixels_over_10=int(np.count_nonzero(error.max(axis=-1) > 10)))


def native_witness_metrics(frames, matrices, candidate, target_transform):
    """Measure only independently agreeing SCREEN/WORLD observations.

The controls are derived without the candidate from both observed neighboring
frames. They exclude neutral texture and unsupported warp footprints. These
are conditional motion controls, not the missing fractional ground truth.
"""
    smooth = [cv2.GaussianBlur(f, (0, 0), 1) for f in frames]
    shape = frames.shape[1:3]
    screen = np.ones(shape, bool)
    world = np.ones(shape, bool)
    for j in range(1, len(frames)):
        transform = matrices[0] @ np.linalg.inv(matrices[j])
        valid = warp_validity(np.ones(shape, bool), transform)
        screen_error = np.abs(smooth[0] - smooth[j]).mean(axis=2)
        world_error = np.abs(smooth[0] - warp_image(smooth[j], transform)).mean(axis=2)
        screen &= valid & (screen_error <= 2) & (world_error >= 4) & (world_error >= 3 * screen_error)
        world &= valid & (world_error <= 2) & (screen_error >= 4) & (screen_error >= 3 * world_error)
    screen = cv2.erode(screen.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    world &= warp_validity(world, target_transform)
    world_control = warp_image(frames[0], target_transform)
    return dict(screen_pixels=int(screen.sum()), world_pixels=int(world.sum()),
                screen_error=_metrics(candidate, frames[0], screen) if screen.any() else None,
                world_error=_metrics(candidate, world_control, world) if world.any() else None,
                caveat='Conditional source-derived controls; not fractional ground truth.')


def _save_panel(path, images, labels, width=640):
    panels = []
    for image, label in zip(images, labels):
        h, w = image.shape[:2]
        panel = cv2.resize(preview(image), (width, round(h * width / w)),
                           interpolation=cv2.INTER_AREA)
        panel = cv2.copyMakeBorder(panel, 26, 0, 0, 0, cv2.BORDER_CONSTANT)
        cv2.putText(panel, label, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, .46,
                    (230, 230, 230), 1, cv2.LINE_AA)
        panels.append(panel)
    cv2.imwrite(str(path), np.concatenate(panels, axis=1))


def run_synthetic(out, *, local=False):
    """Save known-truth additive, opacity-boundary, noise, and null controls."""
    rows = []
    for name, opaque, noise in [('additive', False, 0), ('opaque-boundary', True, 0),
                                ('additive-grain', False, .5)]:
        frames, shifts, observed, transmission = synthetic_fixture(opaque=opaque, noise=noise)
        target = shifts[1] * .4
        candidate, residual, diagnostics = transport_differences(frames, shifts, target)
        truth = observed(target)
        error = np.minimum(np.abs(candidate - truth) * 12, 255)
        row = dict(name=name, **diagnostics, error=_metrics(candidate, truth),
                   hold_error=_metrics(frames[0], truth),
                   linear_error=_metrics(.6 * frames[0] + .4 * frames[1], truth))
        if opaque:
            interior = cv2.erode((transmission == 0).astype(np.uint8),
                                  np.ones((9, 9), np.uint8)) > 0
            row['opaque_interior_error'] = _metrics(candidate, truth, interior)
        if local:
            ungated, gated, confidence, local_diagnostics = local_transport(frames, shifts, target)
            row['local'] = dict(**local_diagnostics, ungated_error=_metrics(ungated, truth),
                                gated_error=_metrics(gated, truth))
            if opaque:
                row['local']['opaque_interior_ungated_error'] = _metrics(ungated, truth, interior)
                row['local']['opaque_interior_gated_error'] = _metrics(gated, truth, interior)
            _save_panel(out / f'synthetic-local-{name}.png', [truth, ungated, gated],
                        ['Known target', 'Local difference transport', 'Residual-gated local candidate'], 512)
        rows.append(row)
        _save_panel(out / f'synthetic-{name}.png', [truth, candidate, error],
                    ['Known target', 'Difference transport', 'Absolute error x12'], 512)
    h, w = 64, 256
    _, x = np.mgrid[:h, :w]
    first = np.broadcast_to((80 + 30 * np.cos(2 * np.pi * x / 8))[..., None],
                            (h, w, 3)).astype(np.float32)
    truth = 160 - first
    candidate, _, diagnostics = transport_differences(np.stack([first] * 3),
                                                      [[0, 0], [-8, 0], [-16, 0]], [-4, 0])
    rows.append(dict(name='unobservable-period-eight', **diagnostics,
                     error=_metrics(candidate, truth),
                     explanation='All observed frames agree exactly, but a half-step changes the plate.'))
    _save_panel(out / 'synthetic-null-frequency.png', [first, truth, candidate],
                ['All three observations', 'Known half-step', 'Unobservable candidate'], 512)
    return rows


def main():
    """Run source-only native probes; all outputs are diagnostic, not accepted."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--shot', type=Path, default=Path('work/shots/street-busy'))
    parser.add_argument('--analysis', type=Path,
                        default=Path('work/layered/street-classical-v2/analysis.npz'))
    parser.add_argument('--out', type=Path, default=Path('work/temporal-plate'))
    parser.add_argument('--synthetic-only', action='store_true')
    parser.add_argument('--regularization', type=float, default=.01)
    parser.add_argument('--local', action='store_true')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'report.json').write_text(json.dumps(dict(status='running')) + '\n')
    report = dict(status='experimental-unaccepted', inference_uses_manual_regions=False,
                   limitations=['constant transmission model only', 'redraws are not detected',
                                'no guaranteed reconstruction of unobserved spatial frequencies',
                                'translation-only approximation to fitted similarity camera'],
                   synthetic=run_synthetic(args.out, local=args.local), native=[])
    if not args.synthetic_only:
        frames, _ = load_frames(args.shot, limit=8)
        with np.load(args.analysis) as cached:
            matrices = cached['camera'][:8]
            cached_shape = tuple(cached['shape'])
        if (len(frames) != 8 or matrices.shape != (8, 3, 3)
                or tuple(frames.shape[1:3]) != cached_shape[1:]):
            raise ValueError('eight native frames and matching cached camera geometry are required')
        translations = matrices[:, :2, 2]
        report['source_sha256'] = [hashlib.sha256(f.tobytes()).hexdigest() for f in frames]
        report['camera_max_linear_deviation'] = float(np.abs(matrices[:, :2, :2] - np.eye(2)).max())
        for index in range(6):
            shifts = translations[index:index + 3] - translations[index]
            candidate, residual, diagnostics = transport_differences(
                frames[index:index + 3], shifts, shifts[1] * .4,
                regularization=args.regularization, pad=128)
            cv2.imwrite(str(args.out / f'candidate-{index:05d}.png'), output16(candidate))
            cv2.imwrite(str(args.out / f'residual-{index:05d}.png'), preview(
                np.repeat(residual[..., None], 3, axis=2) * 8))
            _save_panel(args.out / f'comparison-{index:05d}.png',
                        [frames[index], candidate, np.minimum(np.abs(candidate - frames[index]) * 8, 255)],
                        [f'Source {index}', f'Candidate {index} + 0.4', 'Source correction x8'])
            holdout, _, holdout_diagnostics = transport_differences(
                frames[[index, index + 2]], shifts[[0, 2]], shifts[1],
                regularization=args.regularization, pad=128)
            _save_panel(args.out / f'heldout-{index + 1:05d}.png',
                        [frames[index + 1], holdout,
                         np.minimum(np.abs(holdout - frames[index + 1]) * 8, 255)],
                        [f'Observed held-out source {index + 1}', 'Reconstruction from neighbors', 'Error x8'])
            row = dict(source_index=index, target_source_time=index + .4, **diagnostics,
                        heldout=dict(source_index=index + 1, error=_metrics(holdout, frames[index + 1]),
                                     diagnostics=holdout_diagnostics,
                                     caveat='Redraws invalidate this held-screen control.'))
            target_transform = np.eye(3)
            target_transform[:2, 2] = shifts[1] * .4
            row['witness_controls'] = native_witness_metrics(
                frames[index:index + 3], matrices[index:index + 3], candidate, target_transform)
            if args.local:
                ungated, gated, confidence, local_diagnostics = local_transport(
                    frames[index:index + 3], shifts, shifts[1] * .4, stride=64)
                row['local'] = local_diagnostics
                row['local']['ungated_witness_controls'] = native_witness_metrics(
                    frames[index:index + 3], matrices[index:index + 3], ungated, target_transform)
                row['local']['gated_witness_controls'] = native_witness_metrics(
                    frames[index:index + 3], matrices[index:index + 3], gated, target_transform)
                cv2.imwrite(str(args.out / f'local-candidate-{index:05d}.png'), output16(ungated))
                cv2.imwrite(str(args.out / f'local-gated-{index:05d}.png'), output16(gated))
                cv2.imwrite(str(args.out / f'local-confidence-{index:05d}.png'),
                            np.rint(confidence * 65535).astype(np.uint16))
                _save_panel(args.out / f'local-comparison-{index:05d}.png',
                            [frames[index], ungated, gated],
                            [f'Source {index}', 'Local candidate', 'Residual-gated local candidate'])
            report['native'].append(row)
            print(json.dumps(row), flush=True)
    report['conclusion'] = ('Not suitable as a general compositor: variable opacity and redraws '
                             'violate the model, and null frequencies are not recovered.')
    (args.out / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(args.out / 'report.json')


if __name__ == '__main__':
    main()
