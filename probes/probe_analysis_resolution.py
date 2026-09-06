#!/usr/bin/env python3
"""Compare segmentation resolutions with identical native held-out inputs.

This changes only the segmentation analysis grid. It does not give the omitted
images to inference or change the independent metric scopes.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cadence.segmentation import segment_screen
from eval.real_layered import run_evaluation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('shot', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--width', type=int, default=1920)
    parser.add_argument('--limit', type=int, default=31)
    parser.add_argument('--analysis-width', type=int, required=True)
    parser.add_argument('--reference-motion', type=Path)
    args = parser.parse_args()
    if args.width < 32 or args.analysis_width < 16 or args.limit < 0:
        parser.error('invalid image width, analysis width, or frame limit')

    def at_resolution(frames, camera, **kwargs):
        kwargs['max_width'] = args.analysis_width
        return segment_screen(frames, camera, **kwargs)

    with patch('cadence.segmentation.segment_screen', side_effect=at_resolution):
        report = run_evaluation(args.shot, args.out, args.width, args.limit, args.reference_motion)
    report['analysis_resolution_experiment'] = dict(
        requested_width=args.analysis_width,
        probe_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        note='Only the analysis resolution differs; this is not an oracle experiment.')
    (args.out / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
