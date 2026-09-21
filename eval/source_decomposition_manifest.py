"""Independent evaluator for extract.py's saved, straight-alpha PNG layers.

This reads an existing extraction; it does not infer drawings, fill missing plate
pixels, or interpolate placements between different state coordinate systems.
Support describes geometric sampling coverage, not the correctness of a plate.
"""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

import cv2
import numpy as np


def _readonly(value):
    array = np.ascontiguousarray(value)
    return np.frombuffer(array.tobytes(), dtype=array.dtype).reshape(array.shape)


def _integer(value, name, *, minimum=None):
    if type(value) is not int or (minimum is not None and value < minimum):
        raise ValueError(f"invalid {name}")
    return value


def _number(value, name):
    if type(value) not in (int, float) or not np.isfinite(value):
        raise ValueError(f"invalid {name}")
    return float(value)


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate manifest field: {key}")
        result[key] = value
    return result


@dataclass(frozen=True)
class Placement:
    frame: int
    state: int
    x: int
    y: int


@dataclass(frozen=True)
class DecompositionLayer:
    layer_id: int
    states: tuple[np.ndarray, ...]
    placements: Mapping[int, Placement]


@dataclass(frozen=True)
class SourceDecompositionManifest:
    shot: str
    frames: int
    size: tuple[int, int]  # Width, height, as written by extract.py.
    plate: np.ndarray  # Original uint16 BGR, shared by every recomposition.
    plate_at: np.ndarray
    layers: tuple[DecompositionLayer, ...]
    input_bindings: Mapping[str, str]


@dataclass(frozen=True)
class Recomposition:
    image: np.ndarray
    supported: np.ndarray
    painted_alpha: np.ndarray
    layer_contributions: Mapping[int, np.ndarray]
    plate_coverage: np.ndarray


def load_manifest(path_or_directory, *, expected_frames=None, expected_size=None,
                  expected_shot=None):
    """Validate and privately snapshot precisely the images declared in layers.json.

    State files are addressed by their declared layer/state number, never globbed.
    Unrelated stale files are neither read nor included in the input bindings.
    Declared but unused states are validated, but cannot paint any frame.
    """
    path = Path(path_or_directory)
    if path.is_dir():
        path = path / "layers.json"
    path = path.resolve(strict=True)
    root = path.parent
    data = path.read_bytes()
    try:
        scene = json.loads(data, object_pairs_hook=_unique_object)
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError("invalid layers manifest") from exc
    if not isinstance(scene, dict):
        raise ValueError("manifest must be an object")
    bindings = {str(path): hashlib.sha256(data).hexdigest()}

    def image(relative, channels):
        if not isinstance(relative, str) or not relative or Path(relative).is_absolute():
            raise ValueError("image path must be relative")
        unresolved = root / relative
        resolved = unresolved.resolve(strict=True)
        if resolved != unresolved or not resolved.is_relative_to(root):
            raise ValueError("image path must stay inside the manifest without aliases")
        if resolved.suffix != ".png" or str(resolved) in bindings:
            raise ValueError("duplicate or non-PNG image association")
        encoded = resolved.read_bytes()
        if not encoded.startswith(b"\x89PNG\r\n\x1a\n"):
            raise ValueError(f"not a PNG: {relative}")
        try:
            decoded = cv2.imdecode(np.frombuffer(encoded, np.uint8), cv2.IMREAD_UNCHANGED)
        except cv2.error as exc:
            raise ValueError(f"invalid PNG: {relative}") from exc
        if (decoded is None or decoded.dtype != np.uint16 or decoded.ndim != 3
                or decoded.shape[2] != channels or min(decoded.shape[:2]) < 1
                or max(decoded.shape[:2]) >= 32767):
            raise ValueError(f"expected a nonempty uint16 {channels}-channel PNG: {relative}")
        bindings[str(resolved)] = hashlib.sha256(encoded).hexdigest()
        return _readonly(decoded)

    try:
        shot = scene["shot"]
        if not isinstance(shot, str) or not shot:
            raise ValueError("invalid shot")
        frames = _integer(scene["frames"], "frame count", minimum=1)
        size = scene["size"]
        if not isinstance(size, list) or len(size) != 2:
            raise ValueError("size must be [width, height]")
        size = tuple(_integer(v, "screen dimension", minimum=1) for v in size)
        if max(size) >= 32767:
            raise ValueError("screen dimension exceeds cv2.remap's limit")
        if expected_frames is not None and frames != _integer(expected_frames, "expected frames", minimum=1):
            raise ValueError("frame count does not match the source")
        if expected_size is not None:
            if (len(expected_size) != 2
                    or tuple(_integer(v, "expected dimension", minimum=1) for v in expected_size) != size):
                raise ValueError("screen size does not match the source")
        if expected_shot is not None and shot != expected_shot:
            raise ValueError("shot does not match the source")
        plate_spec = scene["plate"]
        at = plate_spec["at"]
        if not isinstance(at, list) or len(at) != frames:
            raise ValueError("plate positions must cover every frame")
        positions = []
        for pair in at:
            if not isinstance(pair, list) or len(pair) != 2:
                raise ValueError("plate position must be [x, y]")
            xy = [_number(v, "plate coordinate") for v in pair]
            if max(abs(v) for v in xy) > np.finfo(np.float32).max / 2:
                raise ValueError("plate coordinate cannot be represented by remap")
            positions.append(xy)
        plate = image(plate_spec["file"], 3)
        raw_layers = scene["layers"]
        if not isinstance(raw_layers, list):
            raise ValueError("layers must be a list")
        layers, seen = [], set()
        for item in raw_layers:
            layer_id = _integer(item["layer"], "layer ID", minimum=1)
            if layer_id in seen:
                raise ValueError("duplicate layer ID")
            seen.add(layer_id)
            state_count = _integer(item["states"], "state count", minimum=0)
            placements = {}
            if not isinstance(item["placements"], list):
                raise ValueError("placements must be a list")
            for row in item["placements"]:
                frame = _integer(row["frame"], "placement frame", minimum=0)
                state = _integer(row["state"], "placement state", minimum=0)
                if frame >= frames or state >= state_count:
                    raise ValueError("placement refers to a missing frame or state")
                if frame in placements:
                    raise ValueError("one layer cannot have two placements in a frame")
                if "error" in row and _number(row["error"], "placement error") < 0:
                    raise ValueError("negative placement error")
                placements[frame] = Placement(frame, state,
                    _integer(row["x"], "placement x"), _integer(row["y"], "placement y"))
            states = tuple(image(f"layer-{layer_id}/state-{i:03d}.png", 4)
                           for i in range(state_count))
            layers.append(DecompositionLayer(layer_id, states, MappingProxyType(placements)))
    except (KeyError, TypeError) as exc:
        raise ValueError("malformed layers manifest") from exc
    result = SourceDecompositionManifest(shot, frames, size, plate,
        _readonly(np.array(positions, np.float64)), tuple(layers), MappingProxyType(bindings))
    verify_manifest(result)
    return result


def verify_manifest(manifest):
    """Reject changed/deleted declared inputs before or after an evaluation loop."""
    for name, expected in manifest.input_bindings.items():
        if hashlib.sha256(Path(name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"decomposition input changed: {name}")


def recompose_frame(manifest, frame_index):
    """Recompose exactly one declared original frame, with clipped integer sprites.

    Layer order is manifest order, bottom to top. Diagnostic contributions include
    layer 0 (the covered plate); their sum can be below one at unknown borders.
    An opaque sprite can cover an unknown plate, but a translucent sprite cannot.
    """
    index = _integer(frame_index, "frame index", minimum=0)
    if index >= manifest.frames:
        raise ValueError("frame index is outside the manifest")
    width, height = manifest.size
    x, y = manifest.plate_at[index]
    mx, my = np.meshgrid(np.arange(width, dtype=np.float32) + np.float32(x),
                         np.arange(height, dtype=np.float32) + np.float32(y))
    options = dict(interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.)
    coverage = cv2.remap(np.ones(manifest.plate.shape[:2], np.float32), mx, my, **options)
    picture = cv2.remap(manifest.plate.astype(np.float32) / np.float32(257), mx, my,
                        **options).astype(np.float64)
    supported = coverage == 1.
    alphas = {}
    for layer in manifest.layers:
        alpha_map = np.zeros((height, width), np.float64)
        placement = layer.placements.get(index)
        if placement is not None:
            state = layer.states[placement.state]
            sh, sw = state.shape[:2]
            x0, y0 = max(0, placement.x), max(0, placement.y)
            x1, y1 = min(width, placement.x + sw), min(height, placement.y + sh)
            if x0 < x1 and y0 < y1:
                crop = state[y0-placement.y:y1-placement.y, x0-placement.x:x1-placement.x]
                alpha = crop[..., 3].astype(np.float64) / 65535.
                alpha_map[y0:y1, x0:x1] = alpha
                current = picture[y0:y1, x0:x1]
                current[:] = crop[..., :3].astype(np.float64) / 257. * alpha[..., None] + current * (1. - alpha[..., None])
                supported[y0:y1, x0:x1] |= crop[..., 3] == 65535
        alphas[layer.layer_id] = alpha_map
    remaining = np.ones((height, width), np.float64)
    contributions = {}
    for layer in reversed(manifest.layers):
        alpha = alphas[layer.layer_id]
        contributions[layer.layer_id] = _readonly((alpha * remaining).astype(np.float32))
        remaining *= 1. - alpha
    contributions[0] = _readonly((coverage * remaining).astype(np.float32))
    return Recomposition(_readonly(picture.astype(np.float32)), _readonly(supported),
        _readonly((1. - remaining).astype(np.float32)), MappingProxyType(contributions),
        _readonly(coverage))
