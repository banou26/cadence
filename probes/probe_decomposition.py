"""First decomposition-stage checks, not an automatic anime interpolation export.

Fixture mode recovers target artwork from supplied identities/geometry/support;
the evaluator supplies background and occluder layers. Native mode measures
shot-local dominant registration evidence only, without reusing old masks.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cadence.cels import TransformTrack
from cadence.drawing_recovery import DrawingObservation, recover_drawing
from cadence.io import frame_paths, load16
from probes.probe_cel_motion import _video


def recover_fixture_inputs(observations, color_tolerance):
    """Recovery adapter with no oracle access; identity and binary masks are supplied."""
    groups = {}
    for index, drawing_id in enumerate(observations.drawing_ids):
        groups.setdefault(drawing_id, []).append(DrawingObservation(
            index, drawing_id, observations.frames[index], observations.local_to_screen[index],
            observations.visible_opaque[index], observations.confirmed_transparent[index]))
    return {name: recover_drawing(group, observations.local_shape,
                                  color_tolerance=color_tolerance, outside_known=True)
            for name, group in groups.items()}


def observed_drawing(observations, time):
    """Select right-continuous source artwork without changing its exposure timing."""
    if not observations.times[0] <= time <= observations.times[-1]:
        raise ValueError('time outside observed interval')
    index = int(np.searchsorted(observations.times, time, side='right') - 1)
    return index, observations.drawing_ids[index]


def composite_for_evaluation(sample, context):
    """Supply only non-target oracle layers; unknown target stays unknown unless hidden."""
    pixels = sample.premultiplied + (1 - sample.alpha[..., None]) * context.background
    pixels = context.occluder_premultiplied + (1 - context.occluder_alpha[..., None]) * pixels
    known = sample.known | (context.occluder_alpha == 1)
    return pixels, known


def reconstruction_score(reference, candidate, known, *, tolerance):
    """Score all supported pixels and report every unknown in the full denominator.

    No alignment is fitted to the result and no region is excused as grain.
    Tolerance is declared by the experiment, not optimized from the residual.
    """
    reference, candidate, known = np.asarray(reference), np.asarray(candidate), np.asarray(known)
    if (reference.shape != candidate.shape or reference.ndim != 3 or reference.shape[2] != 3
            or known.shape != reference.shape[:2] or known.dtype != bool
            or not np.isfinite(reference).all() or not np.isfinite(candidate).all()
            or not np.isfinite(tolerance) or tolerance < 0):
        raise ValueError('finite matching images, boolean support and finite tolerance required')
    error = np.abs(reference - candidate).max(axis=2)
    known_count, unknown_count = int(known.sum()), int((~known).sum())
    violations = int((known & (error > tolerance)).sum())
    return dict(pixels=int(known.size), known_pixels=known_count, unknown_pixels=unknown_count,
                maximum_known_error=float(error[known].max()) if known_count else None,
                mean_known_error=float(error[known].mean()) if known_count else None,
                pixels_over_tolerance=violations, tolerance=tolerance,
                reconstruction_complete=unknown_count == 0,
                within_declared_tolerance=unknown_count == 0 and violations == 0)


def _tile(image, title):
    pixels = np.clip(np.rint(image), 0, 255).astype(np.uint8)
    pixels = cv2.resize(pixels, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
    tile = cv2.copyMakeBorder(pixels, 30, 0, 0, 0, cv2.BORDER_CONSTANT)
    cv2.putText(tile, title, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, .46, (230, 230, 230), 1, cv2.LINE_AA)
    return tile


def fixture_probe(out):
    """Measure reconstruction before 60fps sampling, then export labeled controls."""
    from eval.decomposition_fixture import make_decomposition_suite

    reports, panels = [], []
    for case in make_decomposition_suite():
        observations = case.observations
        # The synthetic noise scale is part of this declared experiment, not a
        # native calibration. Resampling disagreements are not given a free pass.
        tolerance = 12. if 'noise' in case.name else .01
        recovered = recover_fixture_inputs(observations, tolerance)
        motion = TransformTrack(observations.times, observations.local_to_screen)
        source_scores, output_scores = [], []
        shape = observations.frames.shape[1:3]
        for index, time in enumerate(observations.times):
            sample = recovered[observations.drawing_ids[index]].render(
                motion.at(time), shape, require_complete=False)
            candidate, known = composite_for_evaluation(sample, case.truth.layers_at(time))
            source_scores.append(reconstruction_score(observations.frames[index], candidate, known,
                                                      tolerance=tolerance))
        coverage = {}
        for name, drawing in recovered.items():
            never = case.truth.never_observed_foreground[name]
            thin = case.truth.thin_appendage[name]
            coverage[name] = dict(never_observed_pixels=int(never.sum()),
                                  never_observed_falsely_known=int((never & drawing.known).sum()),
                                  thin_pixels=int(thin.sum()),
                                  recovered_thin_pixels=int((thin & drawing.known & drawing.opaque).sum()))
        for frame_index in range(121):
            time = frame_index / 60
            source_index, drawing_id = observed_drawing(observations, time)
            sample = recovered[drawing_id].render(motion.at(time), shape, require_complete=False)
            candidate, known = composite_for_evaluation(sample, case.truth.layers_at(time))
            expected = case.truth.render(time)
            output_scores.append(reconstruction_score(expected, candidate, known, tolerance=tolerance))
            diagnostic = candidate.copy()
            diagnostic[~known] = [25, 25, 255]
            support = np.full_like(candidate, 35)
            support[known] = [80, 145, 70]
            support[~known] = [25, 25, 255]
            top = np.concatenate((_tile(observations.frames[source_index], 'Source observations: 24 fps'),
                                  _tile(diagnostic, 'Recovered target: 60 fps; unknown red')), axis=1)
            bottom = np.concatenate((_tile(expected, 'Independent synthetic truth: 60 fps'),
                                     _tile(support, 'Known support; not an error heatmap')), axis=1)
            panel = cv2.copyMakeBorder(np.concatenate((top, bottom), axis=0), 34, 0, 0, 0,
                                       cv2.BORDER_CONSTANT)
            cv2.putText(panel, f'{case.name} | supplied tracking/masks/context | t={time:.2f}s',
                        (8, 23), cv2.FONT_HERSHEY_SIMPLEX, .52, (235, 235, 235), 1, cv2.LINE_AA)
            panels.append(panel)
            if frame_index in (0, 30, 60, 90, 120):
                cv2.imwrite(str(out / f'{case.name}-{frame_index:03d}.png'), panel)
        case_report = dict(name=case.name, drawing_recovery=[d.summary() for d in recovered.values()],
                           coverage=coverage, source_reconstruction=source_scores,
                           output_reconstruction=output_scores,
                           source_reconstruction_accepted=all(s['within_declared_tolerance'] for s in source_scores),
                           output_reconstruction_accepted=all(s['within_declared_tolerance'] for s in output_scores))
        reports.append(case_report)
        print(json.dumps(dict(case=case.name, coverage=coverage,
                              source_unknown=sum(s['unknown_pixels'] for s in source_scores),
                              output_unknown=sum(s['unknown_pixels'] for s in output_scores))), flush=True)
    export = _video(out / 'comparison-rgb8.mp4', panels, 60)
    preview = out / 'comparison-preview.mp4'
    subprocess.run(['ffmpeg', '-v', 'error', '-nostdin', '-n', '-i', str(out / 'comparison-rgb8.mp4'),
                    '-an', '-c:v', 'libx264', '-crf', '18', '-preset', 'fast', '-pix_fmt', 'yuv420p',
                    '-threads', '2', '-movflags', '+faststart', str(preview)], check=True)
    return dict(scope='supplied-support drawing recovery; not automatic anime decomposition',
                cases=reports, export=export, preview=preview.name,
                quality_status='incomplete; diagnostic export includes failing stress controls',
                limitations=['Drawing identity, transforms, complete canvas exterior and binary support are supplied.',
                             'Background and occluder are supplied by evaluation, not recovered.',
                             'Partial native alpha, unseen content and automatic layer discovery remain unsolved.',
                             'Red marks unknown output; it is not inpainted or replaced with source RGB.',
                             'Known support alone does not certify fine-color reconstruction at new sampling phases.',
                             'Color tolerance is a declared fixture parameter, not calibrated native grain.',
                             'Compatibility preview is lossy; all scores precede video quantization.'])


def native_probe(shot, out, width, baselines):
    """Analyze every source frame at declared analysis resolution, never render it."""
    from cadence.analysis import analyze_sequence
    from cadence.registration_graph import register_sequence

    paths, frames, manifest = frame_paths(str(shot)), [], []
    if len(paths) < 2:
        raise ValueError('native probe needs at least two RGB16 PNG source frames')
    source_shape = None
    for index, path in enumerate(paths):
        image = load16(path)
        if source_shape is None:
            source_shape = image.shape[:2]
        if image.shape[:2] != source_shape:
            raise ValueError('native input geometry changed')
        scale = min(1., width / image.shape[1])
        size = (round(image.shape[1] * scale), round(image.shape[0] * scale))
        frames.append(cv2.resize(image.astype(np.float32) / 257., size, interpolation=cv2.INTER_AREA))
        manifest.append(dict(path=str(Path(path).resolve()), sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest()))
        if index % 25 == 0:
            print(f'Loaded {index + 1}/{len(paths)} native frames for analysis', flush=True)
    analysis = analyze_sequence(frames)
    reports = []
    for index, part in enumerate(analysis.candidate_scenes):
        print(f'Registration segment {index}: [{part.start}, {part.stop})', flush=True)
        images = [frame.analysis_bgr for frame in analysis.frames[part.start:part.stop]]
        graph = register_sequence(images, frame_indices=np.arange(part.start, part.stop), baselines=baselines)
        reports.append(dict(**graph.summary(), candidate_scene=part.summary()))
        (out / f'registration-{index:03d}.json').write_text(
            json.dumps(graph.to_dict(include_correspondences=True), indent=2, allow_nan=False) + '\n')
        np.savez_compressed(out / f'registration-{index:03d}.npz',
                            source_to_reference=graph.source_to_reference,
                            reference_connected=graph.reference_connected,
                            reference_consistent=graph.reference_consistent,
                            reference_cycle_checked=graph.reference_cycle_checked)
    return dict(scope='source-only shot partition and dominant motion evidence; no interpolated video',
                sources=manifest, native_shape=list(source_shape), analysis_shape=list(frames[0].shape[:2]),
                source_precision='RGB16 originals read unchanged; separate float32 downscaled analysis',
                analysis=analysis.summary(), registration=reports,
                limitations=['Dominant coherent registration is a candidate, not identified background.',
                             'Candidate scenes may span explicitly unresolved boundaries; no temporal averaging is allowed there.',
                             'Analysis-resolution evidence is not native pixel-accuracy validation.',
                             'No old masks, manual character seeds, prior velocity fills or renderer are used.',
                             'All rejected links and disconnected frames remain reported.',
                             'Layer segmentation, drawing identities and native source reconstruction remain future stages.'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('fixture', 'native'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--shot', type=Path)
    parser.add_argument('--analysis-width', type=int, default=640)
    parser.add_argument('--baselines', type=int, nargs='+', default=[1, 2, 4, 8])
    args = parser.parse_args()
    if args.out.exists() or args.analysis_width < 32 or (args.mode == 'native' and args.shot is None):
        parser.error('use a new output directory, valid analysis width and --shot for native mode')
    args.out.mkdir(parents=True)
    cv2.setNumThreads(4)
    code = ['probes/probe_decomposition.py', 'cadence/drawing_recovery.py', 'cadence/cels.py']
    code += (['eval/decomposition_fixture.py'] if args.mode == 'fixture'
             else ['cadence/analysis.py', 'cadence/grain.py', 'cadence/registration_graph.py',
                   'cadence/motion_discovery.py'])
    hashes = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in code}
    for name in code:
        archived = args.out / 'producers' / name
        archived.parent.mkdir(parents=True, exist_ok=True)
        archived.write_bytes((ROOT / name).read_bytes())
    try:
        report = (fixture_probe(args.out) if args.mode == 'fixture'
                  else native_probe(args.shot, args.out, args.analysis_width, tuple(args.baselines)))
        if any(hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest for name, digest in hashes.items()):
            raise RuntimeError('producer code changed during the experiment')
        report.update(status='complete', code_sha256=hashes)
    except BaseException as error:
        report = dict(status='failed', error=str(error), code_sha256=hashes)
        raise
    finally:
        if 'report' in locals():
            (args.out / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
