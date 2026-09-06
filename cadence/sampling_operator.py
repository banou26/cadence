"""Sparse forward bilinear sampling with an explicit OpenCV rasterizer dtype.

The matrix samples a local raster into selected screen pixels; it does not warp
an observed source back into another source. Constant-zero exterior weights are
omitted, never reflected, replicated, cropped, or renormalized.

OpenCV 5.0 float32 affine warps use floating coordinates, unlike the legacy
float64 path with 1/32-pixel phases. CSR arithmetic is float64: the float32 path
is numerically matched, not bit-exact floating-point arithmetic. Integer output
rounding is nonlinear and is intentionally outside this linear operator.

Coordinate conventions were checked against OpenCV's 5.0.0 imgwarp.cpp and
warp_kernels.simd.hpp in https://github.com/opencv/opencv/tree/5.0.0/modules/imgproc/src.
"""
from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np
from scipy.sparse import csr_matrix


def _immutable(array):
    array = np.ascontiguousarray(array)
    return np.frombuffer(array.tobytes(), dtype=array.dtype).reshape(array.shape)


def _shape(shape):
    try:
        values = tuple(shape)
    except TypeError as error:
        raise ValueError('shape must be integer (height, width)') from error
    if (len(values) != 2 or any(isinstance(value, (bool, np.bool_))
                               or not isinstance(value, (int, np.integer))
                               or not 0 < value < 32767 for value in values)):
        raise ValueError('shape must be integer (height, width), each in 1..32766')
    return tuple(int(value) for value in values)


def _affine(matrix):
    raw = np.asarray(matrix)
    if not np.issubdtype(raw.dtype, np.number) or np.issubdtype(raw.dtype, np.complexfloating):
        raise ValueError('a real finite nonsingular affine matrix is required')
    matrix = np.array(raw, dtype=np.float64, copy=True)
    if matrix.shape == (2, 3):
        matrix = np.vstack((matrix, [0., 0., 1.]))
    if (matrix.shape != (3, 3) or not np.isfinite(matrix).all()
            or not np.array_equal(matrix[2], [0, 0, 1])):
        raise ValueError('local_to_screen must be finite affine 2x3 or 3x3')
    with np.errstate(over='ignore', invalid='ignore'):
        determinant = matrix[0, 0] * matrix[1, 1] - matrix[0, 1] * matrix[1, 0]
    if not np.isfinite(determinant) or determinant == 0:
        raise ValueError('local_to_screen must be numerically nonsingular')
    inverse = cv2.invertAffineTransform(matrix[:2])
    if not np.isfinite(inverse).all():
        raise ValueError('inverse affine transform is not finite')
    return matrix, inverse


def _legacy_coordinates(inverse, x, y):
    coordinates = []
    for row in inverse:
        # OpenCV rounds column and row contributions separately at 1/1024,
        # then shifts to the 1/32 interpolation table. Rounding x directly to
        # 1/32 is not equivalent at phase boundaries for general affines.
        column = np.rint(row[0] * x * 1024.0)
        base = np.rint((row[1] * y + row[2]) * 1024.0)
        total = column + base + 16.0
        if (not np.isfinite(total).all() or np.any(np.abs(column) > 2147483600)
                or np.any(np.abs(base) > 2147483600) or np.any(np.abs(total) > 2147483600)):
            raise ValueError('affine coordinates exceed the supported OpenCV fixed-point range')
        phase = (column.astype(np.int64) + base.astype(np.int64) + 16) >> 5
        integer = np.clip(phase >> 5, -32768, 32767)
        coordinates.append((integer, (phase & 31).astype(np.float64) / 32.0))
    return coordinates


def _float32_coordinates(inverse, x, y, screen_width, block, fused):
    coordinates = []
    xf, yf = x.astype(np.float32), y.astype(np.float32)
    scalar = np.ones(len(x), bool) if block == 0 else x >= screen_width // block * block
    with np.errstate(over='ignore', invalid='ignore'):
        inverse32 = inverse.astype(np.float32)
        for row in inverse32:
            y_product = yf * row[1]
            base = y_product + row[2]
            if fused:
                # SIMD fuses x into the rounded row offset; scalar tails fuse
                # x into y's product before adding the translation separately.
                position = (float(row[0]) * x + base.astype(np.float64)).astype(np.float32)
                tail = (float(row[0]) * x + y_product.astype(np.float64)).astype(np.float32) + row[2]
            else:
                position = xf * row[0] + base
                tail = (xf * row[0] + y_product) + row[2]
            position[scalar] = tail[scalar]
            if (not np.isfinite(position).all() or np.any(np.abs(position) > 2147483000)):
                raise ValueError('affine coordinates exceed the supported OpenCV float32 range')
            integer = np.floor(position).astype(np.int64)
            fraction = position.astype(np.float64) - integer
            coordinates.append((integer, fraction))
    return coordinates


@lru_cache(maxsize=8)
def _float32_backend(version, features, optimized, ipp):
    """Identify CPU coordinate ordering once; never sample observed artwork.

    Lane width and fused arithmetic depend on OpenCV's build/dispatch. One small
    fixed synthetic probe distinguishes those schedules. Operators thereafter
    use direct sparse weights, not source warps or per-pixel basis experiments.
    """
    shape, screen_shape = (73, 173), (59, 155)
    sy, sx = np.indices(shape)
    pattern = np.stack((sx % 2, sy % 2, (sx + sy) % 2), axis=2).astype(np.float32) * 255
    transform = np.array([[.97, .13, -.43], [-.07, 1.01, .71]], np.float64)
    inverse = cv2.invertAffineTransform(transform)
    expected = cv2.warpAffine(pattern, transform, screen_shape[::-1], flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=0).reshape(-1, 3)
    y, x = np.indices(screen_shape).reshape(2, -1)
    candidates = []
    for block in (0, 8, 16, 32):
        for fused in (False, True):
            (ix, fx), (iy, fy) = _float32_coordinates(inverse, x, y, screen_shape[1], block, fused)
            actual = np.zeros_like(expected, dtype=np.float64)
            for dy, wy in ((0, 1 - fy), (1, fy)):
                for dx, wx in ((0, 1 - fx), (1, fx)):
                    xx, yy = ix + dx, iy + dy
                    valid = (xx >= 0) & (xx < shape[1]) & (yy >= 0) & (yy < shape[0])
                    actual[valid] += (wx * wy)[valid, None] * pattern[yy[valid], xx[valid]]
            candidates.append((float(np.abs(actual - expected).max()), block, fused))
    error, block, fused = min(candidates)
    if error > 1e-4:
        raise RuntimeError(f'unsupported OpenCV float32 coordinate backend; probe error={error:.6g}')
    return block, fused, error


@dataclass(frozen=True)
class BilinearSamplingOperator:
    """Rows are selected screen pixels; columns are row-major local pixels.

    ``matrix @ raster.reshape(-1, channels)`` samples all channels independently.
    The OpenCV 5 float32 comparison covers its 1-, 3-, and 4-channel CPU paths;
    its 2-channel fallback uses different coordinates and is not this contract.
    ``row_support`` is the in-canvas weight sum, not a visibility or confidence
    estimate. Values below one explicitly retain constant-zero exterior support.
    ``screen_indices`` are sorted, flat row-major indices in the full destination.
    """

    matrix: csr_matrix
    screen_indices: np.ndarray
    row_support: np.ndarray
    local_shape: tuple
    screen_shape: tuple
    local_to_screen: np.ndarray
    source_dtype: str
    coordinate_model: str
    opencv_version: str
    backend_probe_max_error: float | None

    def summary(self):
        return dict(local_shape=list(self.local_shape), screen_shape=list(self.screen_shape),
                    local_to_screen=self.local_to_screen.tolist(), source_dtype=self.source_dtype,
                    coordinate_model=self.coordinate_model, opencv_version=self.opencv_version,
                    opencv_module=cv2.__file__,
                    backend_probe_max_error=self.backend_probe_max_error,
                    matrix_shape=list(self.matrix.shape), nonzeros=int(self.matrix.nnz),
                    selected_pixels=len(self.screen_indices),
                    complete_support_rows=int(np.count_nonzero(self.row_support == 1)),
                    partial_support_rows=int(np.count_nonzero((self.row_support > 0) & (self.row_support < 1))),
                    exterior_only_rows=int(np.count_nonzero(self.row_support == 0)),
                    border='constant_zero', ordering='row_major',
                    limitations=['Float32 matching is numerical, not bit-exact accumulation.',
                                 'Integer output quantization and nonzero exterior are not modeled.',
                                 'OpenCV CPU rasterization is tested; GPU/OpenCL and approximate hints are not.'])


def bilinear_operator(local_shape, local_to_screen, screen_shape, screen_mask=None, *, source_dtype=np.float32):
    """Build a CSR forward sampler without rendering basis images or source art.

    Only float32/float64 source rasterizers are supported. OpenCV 5.x float32
    follows its floating-coordinate 1/3/4-channel paths; float64 uses the legacy fixed-point
    interpolation phases. ``screen_mask`` must be boolean with screen_shape;
    an all-false mask returns a valid zero-row matrix. No mask means every pixel.
    The float32 CPU coordinate schedule is checked once with a small synthetic
    compatibility probe; no source artwork is used in that check.
    Explicitly reject transforms outside representable OpenCV coordinate ranges
    instead of reproducing undefined integer overflow. Negative determinants
    are valid supplied reflections; no reflection is introduced at the border.
    """
    local_shape, screen_shape = _shape(local_shape), _shape(screen_shape)
    transform, inverse = _affine(local_to_screen)
    try:
        dtype = np.dtype(source_dtype)
    except TypeError as error:
        raise ValueError('source_dtype must be float32 or float64') from error
    if dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
        raise ValueError('source_dtype must be float32 or float64')
    major = int(cv2.__version__.split('.')[0])
    if major not in (4, 5):
        raise ValueError('this operator is tested only against OpenCV 4.x/5.x conventions')
    if screen_mask is None:
        indices = np.arange(np.prod(screen_shape), dtype=np.int64)
    else:
        mask = np.asarray(screen_mask)
        if mask.dtype != bool or mask.shape != screen_shape:
            raise ValueError('screen_mask must be boolean with screen_shape')
        indices = np.flatnonzero(mask)
    y, x = np.divmod(indices, screen_shape[1])
    floating = dtype == np.float32 and major == 5
    probe_error = None
    if floating:
        block, fused, probe_error = _float32_backend(cv2.__version__, cv2.getCPUFeaturesLine(),
                                                    cv2.useOptimized(), cv2.ipp.useIPP())
        coords = _float32_coordinates(inverse, x, y, screen_shape[1], block, fused)
        model = f'opencv5_float32_block{block}_fma{int(fused)}'
    else:
        coords = _legacy_coordinates(inverse, x, y)
        model = 'opencv_1024_coordinate_32_phase'
    (ix, fx), (iy, fy) = coords
    rows, columns, weights = [], [], []
    row_ids = np.arange(len(indices), dtype=np.int64)
    for dy, wy in ((0, 1.0 - fy), (1, fy)):
        for dx, wx in ((0, 1.0 - fx), (1, fx)):
            sx, sy, weight = ix + dx, iy + dy, wx * wy
            valid = (sx >= 0) & (sx < local_shape[1]) & (sy >= 0) & (sy < local_shape[0]) & (weight > 0)
            rows.append(row_ids[valid])
            columns.append((sy[valid] * local_shape[1] + sx[valid]))
            weights.append(weight[valid])
    matrix = csr_matrix((np.concatenate(weights), (np.concatenate(rows), np.concatenate(columns))),
                        shape=(len(indices), int(np.prod(local_shape))), dtype=np.float64)
    matrix.sort_indices()
    support = np.asarray(matrix.sum(axis=1)).ravel()
    return BilinearSamplingOperator(matrix, _immutable(indices), _immutable(support), local_shape,
                                    screen_shape, _immutable(transform), str(dtype),
                                    model, cv2.__version__, probe_error)
