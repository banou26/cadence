"""Stable result destinations; historical flat files remain read-only inputs."""
from pathlib import Path


RESULT_ROOT = Path(__file__).resolve().parent/'out/layers-market-pan'
RESULT_DIRS = tuple(RESULT_ROOT/name for name in ('original', 'aligned', 'diagnostics'))


def validate_result_directory(directory):
    directory = Path(directory).resolve()
    if directory == RESULT_ROOT:
        raise ValueError('write results in original/, aligned/, or diagnostics/, not the parent')
    if directory.is_relative_to(RESULT_ROOT) and directory not in RESULT_DIRS:
        raise ValueError('reuse the three result folders; no additional experiment folders')
    return directory


def result_directory(source, output=None):
    source = Path(source).resolve()
    if output is None:
        output = RESULT_ROOT/'aligned' if source == RESULT_ROOT else source
    return validate_result_directory(output)
