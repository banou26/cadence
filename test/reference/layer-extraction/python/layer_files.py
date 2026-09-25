"""Resolve declared drawings in flat exports and historical layer directories."""
from pathlib import Path


def state_paths(root, layer):
    root = Path(root).resolve()
    number, count = layer['layer'], layer['states']
    if type(number) is not int or number < 1 or type(count) is not int or count < 0:
        raise ValueError('positive layer ID and nonnegative state count required')
    names = layer.get('files')
    if names is None:
        names = [f'layer-{number}/state-{index:03d}.png' for index in range(count)]
    if not isinstance(names, list) or len(names) != count:
        raise ValueError('state files must be a list matching the declared state count')
    result, seen = [], set()
    for name in names:
        if not isinstance(name, str) or not name:
            raise ValueError('state filename must be a nonempty relative PNG path')
        relative = Path(name)
        path = root / relative
        resolved = path.resolve()
        if relative.is_absolute() or '..' in relative.parts or relative.suffix.lower() != '.png' \
                or not resolved.is_relative_to(root) or resolved == root:
            raise ValueError('state path escapes source directory or is not a relative PNG')
        if resolved in seen:
            raise ValueError('duplicate state file')
        seen.add(resolved)
        result.append(path)
    return result
