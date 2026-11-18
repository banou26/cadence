"""Tracks: the compositing motions of a shot, and their continuous form. See DESIGN.md, section 4.1."""

import numpy as np
import torch
from scipy.interpolate import PchipInterpolator
from torch import Tensor

from .model import Track

REST = 4
EQUAL = 1e-3


def _corners(size: tuple[int, int]) -> np.ndarray:
    h, w = size
    return np.array([[0, 0], [w - 1, 0], [0, h - 1], [w - 1, h - 1]], dtype=np.float64)


def _to_track(matrix: np.ndarray, points: np.ndarray) -> np.ndarray:
    p = np.linalg.solve(matrix, np.c_[points, np.ones(len(points))].T).T
    return p[:, :2] / p[:, 2:]


def _from_corners(track_points: np.ndarray, screen_points: np.ndarray) -> np.ndarray:
    rows, rhs = [], []
    for (u, v), (x, y) in zip(track_points, screen_points):
        rows += [[u, v, 1, 0, 0, 0, -x * u, -x * v], [0, 0, 0, u, v, 1, -y * u, -y * v]]
        rhs += [x, y]
    return np.append(np.linalg.solve(np.array(rows), np.array(rhs)), 1).reshape(3, 3)


def runs(track: Track) -> list[tuple[int, int]]:
    """The track's holds as (first frame, last frame): consecutive frames whose matrices are equal."""
    corners = _corners(track.size)
    seen = [_to_track(m, corners) for m in track.matrices.cpu().numpy()]
    out, first = [], 0
    for n in range(1, len(seen) + 1):
        if n == len(seen) or np.abs(seen[n] - seen[first]).max() > EQUAL:
            out.append((first, n - 1))
            first = n
    return out


def knots(track: Track) -> tuple[np.ndarray, np.ndarray]:
    """Times and matrices the continuous track passes through.

    A hold of up to `REST` frames gives one knot at its centre time. A longer hold is a rest and gives
    one at each end, so the track stays on it.
    """
    matrices = track.matrices.cpu().numpy()
    times, values = [], []
    for first, last in runs(track):
        ends = [first, last] if last - first + 1 > REST else [(first + last) / 2]
        times += ends
        values += [matrices[first]] * len(ends)
    return np.array(times, dtype=np.float64), np.stack(values)


def sample(track: Track, t: float) -> Tensor:
    """The track's matrix at time `t` (in source frames), float64, on the track's device.

    A shape preserving cubic through the knots, so a start or a stop does not overshoot. Before the
    first knot and after the last the track holds still. On a track that moves every frame the result
    at a whole `t` is the measured matrix. The curve interpolates where the four screen corners sit in
    track coordinates, which is exact for a translation and well behaved for a zoom or a perspective.
    """
    times, values = knots(track)
    device = track.matrices.device
    if len(times) == 1 or t <= times[0]:
        return torch.from_numpy(values[0]).to(device)
    if t >= times[-1]:
        return torch.from_numpy(values[-1]).to(device)
    if track.model in ('identity', 'translation'):
        offset = PchipInterpolator(times, values[:, :2, 2])(t)
        m = np.eye(3)
        m[:2, 2] = offset
        return torch.from_numpy(m).to(device)
    screen = _corners(track.size)
    seen = np.stack([_to_track(v, screen) for v in values])
    at = PchipInterpolator(times, seen.reshape(len(times), -1))(t).reshape(4, 2)
    return torch.from_numpy(_from_corners(at, screen)).to(device)
