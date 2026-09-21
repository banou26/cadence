"""Conditional enclosure of native float32 composition and residual restoration.

The supplied joint contrast bounds refer to exact full composites on ALREADY
STORED float32 layer P/alpha. No coefficient-storage error, observation-noise
bound, contextual replacement, spatial sampling or support inference is added.
Stored layer and foreground inputs need only satisfy 0 <= P <= 255 and
0 <= alpha <= 1. Independent storage rounding need not preserve P<=255*alpha;
this numerical enclosure does not assume that stronger physical coupling.

Each native composite is RN32(front_P + RN32(RN32(1-front_alpha) * layer)),
where an on-canvas layer is RN32(P + RN32(RN32(1-alpha) * background)); an
off-canvas layer is the background itself. Native restoration is
RN32(clip(RN64(query + RN64(source-donor)), 0, 255)). All rounding assumes IEEE
round-to-nearest, ties-to-even, gradual underflow, and separate NumPy ufuncs
without fused multiply-add or reassociation. Exact rational error budgets
enclose this operation order; the implementation does not replace it by a
source-plus-contrast renderer.
"""
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from probes.contrast_linear_bounds import outward_float


MAXIMUM_POINTS = 16384
FACTOR_ERROR = Fraction(1, 2**25)
LAYER_PRODUCT_ERROR = Fraction(1, 2**17)
LAYER_ADDITION_ERROR = Fraction(1, 2**16)
FOREGROUND_PRODUCT_ERROR = Fraction(1, 2**16)
FOREGROUND_ADDITION_ERROR = Fraction(1, 2**15)
RESTORE_SUBTRACTION_ERROR = Fraction(1, 2**44)
RESTORE_ADDITION_ERROR = Fraction(1, 2**44)


def _exact(value):
    return Fraction.from_float(float(value))


def _readonly(array):
    array = np.asarray(array)
    return np.frombuffer(np.ascontiguousarray(array).tobytes(), dtype=array.dtype).reshape(array.shape)


def _bgr(value, name, dtype, *, color=False):
    array = np.asarray(value)
    if (array.dtype != np.dtype(dtype) or array.ndim not in (1, 2) or array.shape[-1] != 3
            or not 1 <= array.size//3 <= MAXIMUM_POINTS or not np.isfinite(array).all()):
        raise ValueError(name+' must be finite '+np.dtype(dtype).name+' (3,) or bounded nonempty (N,3) BGR')
    if color and ((array < 0) | (array > 255)).any():
        raise ValueError(name+' must lie in [0,255]')
    return _readonly(array)


@dataclass(frozen=True, eq=False)
class NativeCompositeSpec:
    """Known float32 compositor inputs around an unknown bounded stored layer.

Shapes are (3,) or (N,3), with alpha shape () or (N,) respectively. A boolean
``layer_present`` scalar broadcasts, or a boolean array matches alpha shape.
False means the native finite-canvas branch copies the background. Missing
observations or unsupported texels must NOT be marked off-canvas by inference.
    Foreground P/alpha ranges are checked, but their physical coupling is not
    assumed. The unobserved stored layer's ranges remain a caller contract.
"""

    background: np.ndarray
    foreground_p: np.ndarray | None = None
    foreground_alpha: np.ndarray | None = None
    layer_present: object = True

    def __post_init__(self):
        background = _bgr(self.background, 'background', np.float32, color=True)
        front = np.zeros_like(background) if self.foreground_p is None else _bgr(
            self.foreground_p, 'foreground P', np.float32, color=True)
        alpha = (np.zeros(background.shape[:-1], np.float32) if self.foreground_alpha is None
            else np.asarray(self.foreground_alpha))
        if (front.shape != background.shape or alpha.dtype != np.float32
                or alpha.shape != background.shape[:-1] or not np.isfinite(alpha).all()
                or ((alpha < 0) | (alpha > 1)).any()):
            raise ValueError('foreground P/alpha must match the background and have physical float32 ranges')
        present = np.asarray(self.layer_present)
        if present.dtype != bool or present.shape not in ((), background.shape[:-1]):
            raise ValueError('layer_present must be boolean scalar or match the pixel shape')
        object.__setattr__(self, 'background', background)
        object.__setattr__(self, 'foreground_p', _readonly(front))
        object.__setattr__(self, 'foreground_alpha', _readonly(alpha))
        object.__setattr__(self, 'layer_present', _readonly(np.broadcast_to(present, background.shape[:-1])))


def _composition_errors(spec):
    """Exact error intervals relative to ideal full foreground-over composition.

    RN32(1-alpha) stays in [0,1] and differs by at most 2**-25.
    The layer product is <=255, layer sum <=510, foreground product <=510,
    and foreground sum <=765, including the rounded values by monotonicity.
    Half-ULP absolute bounds are therefore 2**-17, 2**-16, 2**-16 and 2**-15.
    The full ideal layer is <=255+B; propagate its multiplication by the known
    foreground-factor error separately from the rounded layer's own error.
    """
    lower, upper = [], []
    for background, front, alpha, present in zip(spec.background.reshape(-1, 3),
            spec.foreground_p.reshape(-1, 3), spec.foreground_alpha.reshape(-1), spec.layer_present.reshape(-1)):
        a = _exact(alpha)
        rounded_factor = np.float32(np.float32(1)-alpha)
        r = _exact(rounded_factor)
        row_low, row_high = [], []
        for b, p in zip(background, front):
            b_exact, p_exact = _exact(b), _exact(p)
            if not present or a == 1:
                # All inputs to this channel are known, or the opaque foreground
                # erases the unknown layer. Retain the exact signed error.
                value = b if not present else np.float32(0)
                emitted = np.float32(p+np.float32(rounded_factor*value))
                ideal = p_exact+(1-a)*(b_exact if not present else 0)
                error = _exact(emitted)-ideal
                row_low.append(error); row_high.append(error)
                continue
            layer_error = (Fraction() if b == 0 else
                b_exact*FACTOR_ERROR+LAYER_PRODUCT_ERROR+LAYER_ADDITION_ERROR)
            if a == 0:
                # Multiplication by one is exact. Addition is also an identity
                # only when the independently stored foreground P is zero.
                error = layer_error+(Fraction() if p == 0 else FOREGROUND_ADDITION_ERROR)
            else:
                error = (255+b_exact)*abs(r-(1-a))+r*layer_error+FOREGROUND_PRODUCT_ERROR+FOREGROUND_ADDITION_ERROR
            row_low.append(-error); row_high.append(error)
        lower.append(tuple(row_low)); upper.append(tuple(row_high))
    return tuple(lower), tuple(upper)


def bound_native_restore(source, contrast_lower, contrast_upper, *, query, donor, bound_provenance):
    """Enclose emitted native RGB while preserving a supplied joint contrast.

``contrast_lower/upper`` are float64 componentwise outer bounds on the exact
ideal full query-minus-donor composite, before all native arithmetic rounding.
    Those ideal composites use stored float32 P/alpha satisfying the stated range
    constraints and the known float32 backgrounds/foregrounds. Source is the actual
float32 observed anchor. The caller owns identity, geometry, family feasibility,
and justification of the contrast/noise assumptions; none is inferred here.

Return ``lower/upper`` float32 bounds suitable for V20's
``check_rendered_intervals`` on actual native old/proposed outputs. Numerical
error budgets are not noise confidence. No rendering or support is modified.
This small scalar/batched tool intentionally caps input size, not uncertainty.
"""
    source = _bgr(source, 'source', np.float32, color=True)
    low = _bgr(contrast_lower, 'contrast lower', np.float64)
    high = _bgr(contrast_upper, 'contrast upper', np.float64)
    if (not isinstance(query, NativeCompositeSpec) or not isinstance(donor, NativeCompositeSpec)
            or any(value.shape != source.shape for value in (low, high, query.background, donor.background))
            or np.any(low > high)):
        raise ValueError('matching source, ordered contrast bounds and native composite specifications required')
    if not isinstance(bound_provenance, str) or not bound_provenance.strip():
        raise ValueError('explicit supplied-bound provenance required')
    # Range-only stored constraints give ideal layer<=510 and full composite
    # <=765. This does not assume storage preserved exact physical coupling.
    low, high = np.maximum(low, -765.), np.minimum(high, 765.)
    if np.any(low > high):
        raise ValueError('supplied contrast interval contradicts stored full-composite ranges')
    qlow, qhigh = _composition_errors(query)
    dlow, dhigh = _composition_errors(donor)
    # Native rounded composites are still in [0,765]. Source-donor lies in
    # [-765,255], and query plus that rounded difference lies in [-765,1020].
    # Each binary64 operation is therefore below 1024 in magnitude, making
    # 2**-44 a valid half-ULP bound, including subnormal results.
    restore_error = RESTORE_SUBTRACTION_ERROR+RESTORE_ADDITION_ERROR
    before_low, before_high = np.empty_like(low), np.empty_like(high)
    for i, (s, lo, hi) in enumerate(zip(source.reshape(-1, 3), low.reshape(-1, 3), high.reshape(-1, 3))):
        for c in range(3):
            lower = _exact(s[c])+_exact(lo[c])+qlow[i][c]-dhigh[i][c]-restore_error
            upper = _exact(s[c])+_exact(hi[c])+qhigh[i][c]-dlow[i][c]+restore_error
            before_low.reshape(-1, 3)[i, c] = outward_float(lower, 'lower')
            before_high.reshape(-1, 3)[i, c] = outward_float(upper, 'upper')
    emitted_low = np.clip(before_low, 0, 255).astype(np.float32)
    emitted_high = np.clip(before_high, 0, 255).astype(np.float32)
    exact_rows = lambda rows: [[str(value) for value in row] for row in rows]
    return dict(status='bounded', lower=_readonly(emitted_low), upper=_readonly(emitted_high),
        preclip_lower=_readonly(before_low), preclip_upper=_readonly(before_high),
        query_error_lower_exact=exact_rows(qlow), query_error_upper_exact=exact_rows(qhigh),
        donor_error_lower_exact=exact_rows(dlow), donor_error_upper_exact=exact_rows(dhigh),
        restoration_subtraction_error_exact=str(RESTORE_SUBTRACTION_ERROR),
        restoration_addition_error_exact=str(RESTORE_ADDITION_ERROR),
        operation_absolute_error_bounds_exact=dict(unknown_alpha_subtraction=str(FACTOR_ERROR),
            layer_product=str(LAYER_PRODUCT_ERROR), layer_addition=str(LAYER_ADDITION_ERROR),
            foreground_product=str(FOREGROUND_PRODUCT_ERROR), foreground_addition=str(FOREGROUND_ADDITION_ERROR)),
        bound_provenance=bound_provenance, bound_justification_verified=False,
        stored_layer_range_contract_verified=False, known_foreground_range_contract_verified=True,
        physical_p_alpha_coupling_assumed=False,
        joint_contrast_preserved=True, contextual_replacements_supported=False,
        coefficient_storage_rounding_included=False, native_rendering_changed=False,
        arithmetic='separate IEEE binary32 composition; binary64 source-minus-donor then query addition; clip; binary32',
        assumptions=['Unknown layer P/alpha are already-stored binary32 and satisfy 0<=P<=255, 0<=alpha<=1.',
            'Joint bounds contain the ideal full query-minus-donor composite for the same family.',
            'Default IEEE nearest/ties-even rounding, gradual underflow and no fused/reassociated operations.',
            'No contextual composite replacement or unaccounted sampling/storage operations occur.'])
