"""Transforms and resampling. Matrices are 3 x 3, homogeneous, in pixel coordinates (x = column, y = row)."""

import math

import torch
import torch.nn.functional as F
from torch import Tensor

LOBES = 4


def up(x: Tensor, device) -> Tensor:
    """`x` on `device`: from the host through pinned memory, so the host does not wait for what the card has queued."""
    if x.is_cuda or torch.device(device).type != 'cuda':
        return x.to(device)
    return x.pin_memory().to(device, non_blocking=True)


def inv(m: Tensor) -> Tensor:
    """`torch.linalg.inv` without reading back whether a matrix was singular (the same kernels, so the same bits): every
    entry point reads a shot's track matrices on the host first (`tracks.runs`), where a singular one raises."""
    return torch.linalg.inv_ex(m)[0]


def corners(size: tuple[int, int], device) -> Tensor:
    """The (x, y) of the four corner pixels of a screen of `size` (H, W), float64 (4, 2) on `device`."""
    h, w = size
    return up(torch.tensor([[0, 0], [w - 1, 0], [0, h - 1], [w - 1, h - 1]], dtype=torch.float64), device)


def translation(dx: float, dy: float, device=None) -> Tensor:
    """The matrix that adds (dx, dy) to a point, made on the host (writing into a matrix on the card waits for it)."""
    m = torch.eye(3, dtype=torch.float64)
    m[0, 2], m[1, 2] = dx, dy
    return m if device is None else up(m, device)


def similarity(scale: float, angle: float, tx: float, ty: float, device=None) -> Tensor:
    """Scale and rotate about the origin, then translate by (tx, ty)."""
    c, s = scale * math.cos(angle), scale * math.sin(angle)
    return torch.tensor([[c, -s, tx], [s, c, ty], [0, 0, 1]], dtype=torch.float64, device=device)


def about(m: Tensor, cx: float, cy: float) -> Tensor:
    """The same transform applied about (cx, cy) instead of the origin."""
    return translation(cx, cy, m.device) @ m @ translation(-cx, -cy, m.device)


def is_translation(m: Tensor, tol: float = 1e-9) -> bool:
    """Whether the matrix only translates."""
    r = m / m[2, 2]
    eye = torch.eye(3, dtype=r.dtype, device=r.device)
    return bool((r[:, :2] - eye[:, :2]).abs().max() <= tol)


def apply(m: Tensor, xy: Tensor) -> Tensor:
    """Map points (..., 2) through the matrix."""
    m = m.to(xy.dtype)
    p = xy @ m[:2, :2].T + m[:2, 2]
    w = xy @ m[2, :2] + m[2, 2]
    return p / w[..., None]


def grid(m: Tensor, size: tuple[int, int], device) -> tuple[Tensor, Tensor]:
    """Source coordinates (sx, sy), each (H, W), read by every pixel of an output of `size` under `m`."""
    h, w = size
    m = m.to(device=device, dtype=torch.float64)
    y, x = torch.meshgrid(
        torch.arange(h, device=device, dtype=torch.float64),
        torch.arange(w, device=device, dtype=torch.float64),
        indexing='ij',
    )
    d = m[2, 0] * x + m[2, 1] * y + m[2, 2]
    return (m[0, 0] * x + m[0, 1] * y + m[0, 2]) / d, (m[1, 0] * x + m[1, 1] * y + m[1, 2]) / d


def _lanczos(x: Tensor) -> Tensor:
    w = torch.sinc(x) * torch.sinc(x / LOBES)
    return torch.where(x.abs() < LOBES, w, torch.zeros_like(w))


def _taps(frac: Tensor) -> Tensor:
    offsets = torch.arange(1 - LOBES, LOBES + 1, device=frac.device, dtype=frac.dtype)
    w = _lanczos(frac[..., None] - offsets)
    return w / w.sum(-1, keepdim=True)


def _inside(sx: Tensor, sy: Tensor, h: int, w: int) -> Tensor:
    return (sx >= -0.5) & (sx <= w - 0.5) & (sy >= -0.5) & (sy <= h - 0.5)


def _shift_axis(image: Tensor, d: float, n_out: int, dim: int, lo: int = 0, first: int = 0,
                n_in: int | None = None) -> Tensor:
    """Output positions `lo` to `n_out` of the shift along `dim`. `image` may be the slice from `first` on of an input
    `n_in` long, as long as it holds every position those outputs read."""
    n_in = image.shape[dim] if n_in is None else n_in
    base = math.floor(d + 1e-7)
    frac = max(d - base, 0.0)
    pos = torch.arange(lo, n_out, device=image.device) + base
    if frac < 1e-7:
        return image.index_select(dim, pos.clamp(0, n_in - 1) - first)
    weights = _taps(up(torch.tensor(frac, dtype=torch.float64), image.device)).to(image.dtype)
    out = None
    for k in range(2 * LOBES):
        part = image.index_select(dim, (pos + k + 1 - LOBES).clamp(0, n_in - 1) - first) * weights[k]
        out = part if out is None else out + part
    return out


def _warp_translation(image: Tensor, dx: float, dy: float, size: tuple[int, int]) -> Tensor:
    return _shift_axis(_shift_axis(image, dy, size[0], -2), dx, size[1], -1)


def warp_box(image: Tensor, m: Tensor, box: tuple[int, int, int, int]) -> Tensor:
    """`warp(image, m)[0][..., r0:r1, c0:c1]` for `box` (r0, r1, c0, c1), the same numbers: a translation computes only
    those pixels, each by the same sums."""
    r0, r1, c0, c1 = box
    r = (m / m[2, 2]).cpu()
    if not is_translation(r):
        return warp(image, m, r=r)[0][..., r0:r1, c0:c1]
    dx, dy, w = float(r[0, 2]), float(r[1, 2]), image.shape[-1]
    base = math.floor(dx + 1e-7)
    first, last = (min(max(c + base + k, 0), w - 1) for c, k in ((c0, 1 - LOBES), (c1 - 1, LOBES)))
    rows = _shift_axis(image[..., first:last + 1], dy, r1, -2, r0)
    return _shift_axis(rows, dx, c1, -1, c0, first, w)


def _warp_general(image: Tensor, sx: Tensor, sy: Tensor, rows: int = 96) -> Tensor:
    h, w = image.shape[-2:]
    flat = image.reshape(-1, h * w)
    out = torch.empty((flat.shape[0], *sx.shape), dtype=image.dtype, device=image.device)
    offsets = torch.arange(1 - LOBES, LOBES + 1, device=image.device)
    for r in range(0, sx.shape[0], rows):
        x, y = sx[r:r + rows], sy[r:r + rows]
        fx, fy = torch.floor(x), torch.floor(y)
        wx = _taps(x - fx).to(image.dtype)
        wy = _taps(y - fy).to(image.dtype)
        ix = (fx.long()[..., None] + offsets).clamp(0, w - 1)
        iy = (fy.long()[..., None] + offsets).clamp(0, h - 1)
        acc = torch.zeros((flat.shape[0], *x.shape), dtype=image.dtype, device=image.device)
        for k in range(2 * LOBES):
            index = (iy[..., k, None] * w + ix).reshape(-1)
            row = flat[:, index].reshape(flat.shape[0], *x.shape, 2 * LOBES)
            acc += (row * wx).sum(-1) * wy[..., k]
        out[:, r:r + rows] = acc
    return out.reshape(*image.shape[:-2], *sx.shape)


def warp(image: Tensor, m: Tensor, size: tuple[int, int] | None = None,
         r: Tensor | None = None) -> tuple[Tensor, Tensor]:
    """Resample `image` (..., H, W) with a 4 lobe Lanczos kernel.

    Output pixel `x` reads the source at `m @ x`. Returns the image and a bool mask (H, W) of the output
    pixels whose source position lies inside the source. Outside it the edge is repeated. A translation
    by whole pixels copies values exactly. The kernel does not prefilter: keep the scale change small.
    `r`, when given, is `m / m[2, 2]` on the host, which saves reading it from the card.
    """
    size = size or tuple(image.shape[-2:])
    sx, sy = grid(m, size, image.device)
    valid = _inside(sx, sy, *image.shape[-2:])
    r = (m / m[2, 2]).cpu() if r is None else r
    if is_translation(r):
        return _warp_translation(image, float(r[0, 2]), float(r[1, 2]), size), valid
    return _warp_general(image, sx, sy), valid


def sample(image: Tensor, m: Tensor, size: tuple[int, int] | None = None, mode: str = 'bilinear') -> tuple[Tensor, Tensor]:
    """Like `warp` with a bilinear or nearest kernel, for masks, bounds and other non image data."""
    size = size or tuple(image.shape[-2:])
    h, w = image.shape[-2:]
    sx, sy = grid(m, size, image.device)
    valid = _inside(sx, sy, h, w)
    g = torch.stack([sx * 2 / (w - 1) - 1, sy * 2 / (h - 1) - 1], -1).to(image.dtype)[None]
    flat = image.reshape(1, -1, h, w)
    out = F.grid_sample(flat, g, mode=mode, padding_mode='border', align_corners=True)
    return out.reshape(*image.shape[:-2], *size), valid


def interval_residual(a: Tensor, b: Tensor, m: Tensor) -> tuple[Tensor, Tensor]:
    """How far `a` (C, H, W) falls outside what `b` shows around the matching position.

    `m` maps a pixel of `a` to its position in `b`. The result (H, W) is the largest distance over the
    channels from `a` to the range of `b` over the 3 x 3 around that position, 0 inside the range, with a
    bool mask of the pixels whose position lies inside `b`. It ignores the resampling difference between
    two frames that show the same thing at different sub pixel phases.
    """
    hi = F.max_pool2d(b[None], 3, 1, 1)[0]
    lo = -F.max_pool2d(-b[None], 3, 1, 1)[0]
    bounds, valid = sample(torch.cat([lo, hi]), m, tuple(a.shape[-2:]))
    c = a.shape[0]
    outside = F.relu(bounds[:c] - a) + F.relu(a - bounds[c:])
    return outside.amax(0), valid
