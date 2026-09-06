"""Reuse the verified v16 reel assembler on a new, fully audited twelve-case run."""
import argparse
import hashlib
import importlib.util
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
ASSEMBLER = ROOT / 'work/regression/runs/v16-context-v1/reels/assemble_reels.py'
ASSEMBLER_SHA256 = 'e6353fe7dfa1243e42cec2dda5ea987d7af8304531e618af1e54da82f7339e5e'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    args = parser.parse_args()
    if hashlib.sha256(ASSEMBLER.read_bytes()).hexdigest() != ASSEMBLER_SHA256:
        raise ValueError('the preserved, verified reel assembler changed')
    spec = importlib.util.spec_from_file_location('frozen_reel_assembler', ASSEMBLER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.RUN = args.run.resolve()
    module.REVIEW = module.RUN / 'review'
    module.HERE = module.RUN / 'reels'
    module.HERE.mkdir(exist_ok=False)
    module.main()
    module.save(module.HERE / 'assembly-wrapper.json', dict(
        wrapper_path=str(Path(__file__).resolve()), wrapper_sha256=module.digest(__file__),
        assembler_path=str(ASSEMBLER), assembler_sha256=ASSEMBLER_SHA256,
        run=str(module.RUN), report_sha256=module.digest(module.HERE / 'report.json'),
        numerical_candidate_modified=False))


if __name__ == '__main__':
    main()
