"""A native, explicitly speculative fill of never-revealed plate pixels.

This experiment changes no extraction masks, drawings, or placements. It fills
only contested pixels measured as having zero clear observations, not regions
where clear observations were never measured. The result is not recovered truth.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

import cv2
import numpy as np


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def unknown_mask(contested, clear_seen):
    require(contested.dtype == np.bool_ and contested.ndim == 2, 'contested must be a 2D bool array')
    require(clear_seen.dtype == np.int32 and clear_seen.shape == contested.shape,
            'clear_seen must be an int32 array matching contested')
    require(np.all(clear_seen >= -1), 'clear_seen counts must be nonnegative or -1 (unmeasured)')
    return contested & (clear_seen == 0)


def repair(plate, mask):
    require(plate.dtype == np.uint16 and plate.ndim == 3 and plate.shape[2] == 3
            and min(plate.shape[:2]) > 0, 'nonempty uint16 BGR plate required')
    require(mask.dtype == np.bool_ and mask.shape == plate.shape[:2], 'bool plate-sized mask required')
    require(not mask.all(), 'no valid context: the entire plate is masked')
    result = plate.copy()
    if not mask.any():
        return result
    encoded_mask = mask.astype(np.uint8) * 255
    for channel in range(3):
        values = plate[..., channel].astype(np.float32) / 257.
        values[mask] = 0.  # Unknown RGB must not influence the background hypothesis.
        filled = cv2.inpaint(values, encoded_mask, 3., cv2.INPAINT_NS)
        require(np.isfinite(filled[mask]).all(), 'inpainting produced non-finite values')
        result[..., channel][mask] = np.clip(np.rint(filled[mask] * 257.), 0, 65535).astype(np.uint16)
    require(np.array_equal(result[~mask], plate[~mask]), 'known plate pixels changed')
    return result


def run(source, output):
    source, output = Path(source).resolve(), Path(output).absolute()
    require(source.is_dir(), 'existing extraction directory required')
    require(not output.exists() and not output.is_symlink(), 'fresh output directory required')
    output = output.resolve()
    require(not output.is_relative_to(source), 'output must be outside the source extraction')
    files = sorted(path for path in source.rglob('*') if path.is_file() or path.is_symlink())
    require(all(not path.is_symlink() for path in source.rglob('*')), 'source symlinks are not supported')
    inputs = {str(path.relative_to(source)): sha(path) for path in files}
    utility = sha(__file__)
    require('repair-report.json' not in inputs and 'plate-unknown-mask.png' not in inputs,
            'source is already a repair output')
    manifest = json.loads((source/'layers.json').read_bytes())
    plate_relative = Path(manifest['plate']['file'])
    require(not plate_relative.is_absolute() and '..' not in plate_relative.parts,
            'plate filename must stay inside the extraction')
    plate_path = source/plate_relative
    require(str(plate_relative) in inputs, 'manifest plate is missing')
    plate = cv2.imread(str(plate_path), cv2.IMREAD_UNCHANGED)
    require(plate is not None, 'plate PNG could not be decoded')
    with np.load(source/'plate-evidence.npz', allow_pickle=False) as evidence:
        contested, clear_seen = evidence['contested'], evidence['clear_seen']
        recovered, spots = evidence['recovered'], evidence['spots']
    mask = unknown_mask(contested, clear_seen)
    require(recovered.dtype == np.bool_ and recovered.shape == mask.shape, 'invalid recovered evidence')
    require(spots.dtype == np.float64 and spots.shape == (manifest['frames'], 2)
            and np.isfinite(spots).all(), 'invalid camera spots evidence')
    require(np.asarray(manifest['plate']['at']).shape == spots.shape
            and np.allclose(manifest['plate']['at'], spots, rtol=0., atol=.005001),
            'evidence camera spots do not match the manifest')
    old_threads = cv2.getNumThreads()
    cv2.setNumThreads(1)
    try:
        repaired = repair(plate, mask)
    finally:
        cv2.setNumThreads(old_threads)
    require(all(sha(source/name) == digest for name, digest in inputs.items())
            and sha(__file__) == utility, 'input or utility changed during repair')
    shutil.copytree(source, output)
    if mask.any():
        require(cv2.imwrite(str(output/plate_relative), repaired), 'failed to save repaired plate')
    require(cv2.imwrite(str(output/'plate-unknown-mask.png'), mask.astype(np.uint8)*255),
            'failed to save unknown-region mask')
    require(all(sha(source/name) == digest for name, digest in inputs.items()), 'source changed during copy')
    require(all(sha(output/name) == digest for name, digest in inputs.items()
                if name != str(plate_relative)), 'copied extraction files changed')
    decoded = cv2.imread(str(output/plate_relative), cv2.IMREAD_UNCHANGED)
    require(np.array_equal(decoded, repaired), 'saved plate differs from repaired pixels')
    outputs = {str(path.relative_to(output)): sha(path) for path in sorted(output.rglob('*')) if path.is_file()}
    report = dict(status='complete_native_plate_repair_hypothesis', source=str(source), output=str(output),
        hypothesis='Navier-Stokes inpainting is a background guess, not source-observed recovery. '
            'Clear-observation counts depend on segmentation verdicts, not ground truth.',
        mask_rule='contested & (clear_seen == 0); -1 means unmeasured and is never painted',
        masked_pixels=int(mask.sum()), unmeasured_pixels=int((clear_seen == -1).sum()),
        contested_strata=dict(unmeasured=int((contested & (clear_seen == -1)).sum()),
            zero_clear=int(mask.sum()), one_to_nine_clear=int((contested & (clear_seen >= 1) & (clear_seen <= 9)).sum()),
            ten_or_more_clear=int((contested & (clear_seen >= 10)).sum()), recovered=int((contested & recovered).sum())),
        donor_caution='All unmasked pixels remain context, including unmeasured and 1-9 clear-view pixels; '
            'these may retain foreground contamination.',
        changed_pixels=int(np.any(plate != repaired, axis=2).sum()),
        known_pixels_byte_identical=True, drawing_and_placement_files_byte_identical=True,
        segmentation_feedback=False, extraction_quality_claim=False,
        algorithm=dict(method='cv2.INPAINT_NS', radius=3., channels='independent float32 BGR in 0..255 code units'),
        copied_diagnostics='Any copied scores or previews describe the input; this tool does not recompute them.',
        source_bindings=inputs, output_bindings=outputs, utility_sha256=utility,
        runtime=dict(opencv=cv2.__version__, numpy=np.__version__))
    with (output/'repair-report.json').open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    report = run(args.source, args.out)
    print(f"Repaired {report['masked_pixels']} unsupported pixels into {args.out}; background hypothesis only.")


if __name__ == '__main__':
    main()
