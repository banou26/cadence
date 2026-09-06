"""Native-HD clean entrance recovery from training RGB observations only.

This wrapper changes the supplied character placement to begin offscreen. It
reuses the original integer inverse fit, source archives, held-out scoring and
verified video exporter without editing the frozen original experiment. Clean
background, visibility, drawing identity and geometry remain supplied controls.
The separate supplied-RGBA source_layer_crop API is not used here.
"""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cadence.inverse_drawing import InverseConfig
from eval.hd_entry_fixture import make_hd_entry_case
from probes.probe_hd_drawing import run_case


PRODUCERS = (
    'cadence/integer_drawing.py',
    'cadence/inverse_drawing.py',
    'cadence/drawing_recovery.py',
    'cadence/inverse_observability.py',
    'cadence/sampling_operator.py',
    'eval/hd_drawing_fixture.py',
    'eval/hd_entry_fixture.py',
    'eval/inverse_drawing_fixture.py',
    'eval/decomposition_fixture.py',
    'probes/probe_hd_drawing.py',
    'probes/probe_hd_entry_recovery.py',
    'probes/hd_video.py',
    'probes/probe_decomposition.py',
    'tools/playback.py',
)


def main():
    """Run one frozen clean entry treatment into a new output directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error('use a new output directory')
    args.out.mkdir(parents=True)
    cv2.setNumThreads(4)
    config = InverseConfig()
    hashes = {}
    for name in PRODUCERS:
        source = (ROOT / name).read_bytes()
        hashes[name] = hashlib.sha256(source).hexdigest()
        destination = args.out / 'producers' / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(source)
    report = dict(
        status='running',
        scope='native HD clean offscreen-entry inverse recovery from training RGB',
        code_sha256=hashes, config=asdict(config), cases={},
        runtime=dict(numpy=np.__version__, opencv=cv2.__version__, python=sys.version),
        input_contract='37 training RGB observations; clean B, visibility, identity and integer geometry supplied',
        supplied_layer_crop_used=False,
        fit_scope='same-art training observations only; no held-out pixels, grain, TV or source-crop selector',
        geometry=dict(native_shape=[1080, 1920], local_shape=[680, 520],
                      source_frames=49, source_rate=24, output_frames=121, output_rate=60,
                      source_translation='x=-520+22*source_id, y=200',
                      query_translation='linear source-anchor interpolation rounded to whole pixels',
                      exposure='a/b alternate every six source frames; right-continuous'),
        limitations=['This is a supplied-context fixture, not automatic anime layer discovery.',
                     'Conditional numerical recovery does not prove general artifact-free interpolation.',
                     'Unsupported output pixels remain visible and included in scoring.'])
    report_path = args.out / 'report.json'
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    try:
        case = make_hd_entry_case(noise_sigma=0)
        result = run_case(case, args.out / 'clean', config=config, noise_sigma=0)
        report['cases']['clean'] = dict(output=result['output_summary'],
                                       foreground=result['foreground_summary'],
                                       accepted=result['conditional_recovery_accepted'])
        for name, digest in hashes.items():
            if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest:
                raise RuntimeError(f'producer changed during the experiment: {name}')
            archived = args.out / 'producers' / name
            if hashlib.sha256(archived.read_bytes()).hexdigest() != digest:
                raise RuntimeError(f'archived producer does not match its bound hash: {name}')
        report['status'] = 'complete'
        print(json.dumps(dict(status='complete', out=str(args.out), **report['cases']['clean'])), flush=True)
    except BaseException as error:
        report.update(status='failed', error=str(error))
        raise
    finally:
        report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
