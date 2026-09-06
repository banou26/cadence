"""Fixed neutral-axis chroma scores on unchanged native motion witnesses.

This removes the additive equal-channel direction algebraically, not inferred
grain. Achromatic artwork evidence is also lost. Negative projected channels
are analysis coordinates only and are never rendered or supplied to a fitter.
"""
from dataclasses import asdict, replace
import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from probes.probe_hd_entry_motion import file_hash, pixel_hash, write_json
from probes.probe_v9_multiscale_motion_witnesses import PatchConfig, compare_patch, evaluate_labels

REPRESENTATIONS = ('bgr', 'neutral_chroma')
DEFAULT_STUDY = ROOT/'work/decomposition-v9/multiscale-native-witnesses'
DEFAULT_NATIVE = ROOT/'work/decomposition-v9/hd-entry-image-motion-native'


def neutral_chroma(image):
    """P*BGR with P=I-11.T/3, using float64 arithmetic then float32 storage."""
    image = np.asarray(image)
    if (image.dtype != np.float32 or image.ndim != 3 or image.shape[2] != 3
            or not np.isfinite(image).all() or np.any((image < 0) | (image > 255))):
        raise ValueError('finite original float32 BGR in0..255 required')
    value = image.astype(np.float64)
    return (value-value.mean(axis=2, keepdims=True)).astype(np.float32)


def _prepared(source, target):
    return dict(bgr=(source, target), neutral_chroma=(neutral_chroma(source), neutral_chroma(target)))


def _compare_prepared(prepared, point, candidates, config):
    return {name: compare_patch([(source, 0)], [(target, 0)], point, candidates, config)
            for name, (source, target) in prepared.items()}


def compare_representations(source, target, point, candidates, config=None):
    """Same unblurred source footprint and candidates in two declared metrics."""
    config = replace(PatchConfig() if config is None else config, sigmas=(0.,))
    return _compare_prepared(_prepared(source, target), point, candidates, config)


def measure_frozen_witnesses(study, native):
    report_path, previous_path = study/'report.json', study/'measurements-frozen.json'
    previous_report = json.loads(report_path.read_text())
    if previous_report.get('status') != 'complete' or file_hash(previous_path) != previous_report['frozen_measurements_sha256']:
        raise ValueError('complete unchanged multiscale witness archive required')
    previous = json.loads(previous_path.read_text())
    config = replace(PatchConfig(**previous['config']), sigmas=(0.,))
    for path, expected in previous['input_bindings'].items():
        if file_hash(path) != expected:
            raise ValueError('original source/proposal binding changed')
    records, bindings = {}, dict(previous['input_bindings'])
    bindings.update({str(report_path): file_hash(report_path), str(previous_path): file_hash(previous_path)})
    for case_name, pairs in previous['cases'].items():
        manifest_path = native/case_name/'source-manifest.json'
        if file_hash(manifest_path) != bindings[str(manifest_path)]:
            raise ValueError('source manifest is not the frozen native input')
        manifest = json.loads(manifest_path.read_text())
        case_records = []
        for pair in pairs:
            if pair['status'] != 'measured':
                case_records.append(pair)
                continue
            images = []
            for index in (pair['source'], pair['target']):
                row = manifest[index]
                if row['file_sha256'] != bindings[row['path']] or file_hash(row['path']) != row['file_sha256']:
                    raise ValueError('source pixels outside the bound original pair')
                image = np.load(row['path'], allow_pickle=False)
                if pixel_hash(image) != row['pixel_sha256']:
                    raise ValueError('original RGB pixel hash mismatch')
                images.append(image)
            prepared = _prepared(*images)
            cohorts = []
            for cohort in pair['cohorts']:
                measurements = []
                for witness in cohort['measurements']:
                    representations = _compare_prepared(prepared, witness['source_xy'], pair['candidates'], config)
                    if representations['bgr']['levels'][0] != witness['levels'][0]:
                        raise RuntimeError('raw BGR score/state does not exactly reproduce frozen sigma0 arm')
                    measurements.append(dict(training_row=witness['training_row'], source_xy=witness['source_xy'],
                                             representations=representations))
                cohorts.append(dict(cohort, measurements=measurements))
            case_records.append(dict(pair, cohorts=cohorts))
            print(json.dumps(dict(stage='source_only_unblurred_chroma', case=case_name,
                                 pair=[pair['source'], pair['target']])), flush=True)
        records[case_name] = case_records
    return dict(config=asdict(config), source_pairs=previous['source_pairs'], cases=records,
        input_bindings=bindings, original_bgr_scores_reproduced_exactly=True, oracle_accessed=False,
        projection_matrix=(np.eye(3)-np.ones((3, 3))/3).tolist(),
        scope='additional source-only analysis metric, not grain extraction or an automatic motion gate',
        rules=[
            'Exactly the same frozen native training witnesses and competitor matrices as the multiscale diagnostic.',
            'No blur, resampling before patch measurement, feature redetection, geometry fitting, masks or semantic labels.',
            'Per-pixel BGR channel mean is subtracted; signed float32 projection coordinates are never output pixels.',
            'BGR and projected-coordinate RMS/MAE have separately declared units; equal numeric margins do not imply equal signal energy.',
            'Both metrics keep fixed spatialRMS1, MAE marginmax(.25,.1best), radius12 and local geometry-family tolerance1pixel.',
            'Equal-channel additive perturbations cancel up to rounding only before unequal clipping, compositing or nonlinear transfer.',
            'Achromatic artwork also cancels; nonneutral colored noise remains and can still support incorrect stationary preferences.',
            'Flat, aperture, border and competing-family states remain unresolved, not semantic or unique-motion certificates.',
            'Whole-patch ownership is unknown; color-rich neighboring layers can dominate a thin feature at the center.'])


def _evaluation_view(measurements, representation):
    cases = {}
    for name, pairs in measurements['cases'].items():
        converted = []
        for pair in pairs:
            if pair['status'] != 'measured':
                converted.append(pair)
                continue
            cohorts = []
            for cohort in pair['cohorts']:
                rows = [dict(witness['representations'][representation], training_row=witness['training_row'])
                        for witness in cohort['measurements']]
                cohorts.append(dict(cohort, measurements=rows))
            converted.append(dict(pair, cohorts=cohorts))
        cases[name] = converted
    return dict(cases=cases)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, default=DEFAULT_STUDY)
    parser.add_argument('--native', type=Path, default=DEFAULT_NATIVE)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(4)
    producers = {}
    for name in ('probes/probe_v9_chroma_motion_witnesses.py', 'eval/test_v9_chroma_motion_witnesses.py',
                 'probes/probe_v9_multiscale_motion_witnesses.py', 'probes/probe_hd_entry_motion.py',
                 'eval/hd_entry_fixture.py', 'eval/hd_drawing_fixture.py'):
        path = args.out/'producers'/name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes((ROOT/name).read_bytes())
        producers[name] = file_hash(path)
    measurements = measure_frozen_witnesses(args.study.resolve(), args.native.resolve())
    measurements['producer_sha256'] = producers
    freeze_path = args.out/'measurements-frozen.json'
    write_json(freeze_path, measurements)
    before = file_hash(freeze_path)
    evaluations = {name: evaluate_labels(_evaluation_view(measurements, name)) for name in REPRESENTATIONS}
    if file_hash(freeze_path) != before or any(file_hash(path) != digest for path, digest in measurements['input_bindings'].items()):
        raise RuntimeError('frozen witness measurements or original inputs changed')
    if any(file_hash(ROOT/name) != digest for name, digest in producers.items()):
        raise RuntimeError('diagnostic producer changed')
    write_json(args.out/'report.json', dict(status='complete', frozen_measurements_sha256=before,
        config=measurements['config'], source_pairs=measurements['source_pairs'], scope=measurements['scope'],
        rules=measurements['rules'], oracle_evaluation_after_freeze=evaluations,
        original_bgr_scores_reproduced_exactly=True))
    print(json.dumps(dict(status='complete', output=str(args.out))), flush=True)


if __name__ == '__main__':
    main()
