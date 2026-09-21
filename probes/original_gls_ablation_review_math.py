"""Independent, chunked arithmetic check of one original-GLS ablation output.

The caller authenticates original-stage archives, supplied geometry, and the
accepted V26 replay. This leaf checks every screen pixel, not a sampled subset;
it does not establish the enclosing 121-frame/49-source/25-anchor completion.
"""
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
import hashlib
from types import MappingProxyType

import numpy as np

from cadence.contextual_composite import observation_fingerprint
from cadence.inverse_drawing import CompositeObservation, _readonly
from probes.accepted_context_stream import AcceptedContextFrame, CandidateContextView
from probes.accepted_opaque_stream import IdentityCandidateView
from probes.audit_occupancy_graph import array_sha
from probes.audit_regression import REGRESSION_POLICY, pair_counts


FIELDS = ('premultiplied', 'alpha', 'supported', 'observation_count', 'information_ratio')


def _same(left, right):
    return left.dtype == right.dtype and left.shape == right.shape and left.tobytes() == right.tobytes()


def _image(value, shape):
    return (isinstance(value, np.ndarray) and value.dtype == np.float32
        and value.shape == (*shape, 3) and np.isfinite(value).all()
        and not np.any((value < 0) | (value > 255)))


def _mask(value, shape):
    return isinstance(value, np.ndarray) and value.dtype == bool and value.shape == shape


def _error(value, shape):
    return (isinstance(value, np.ndarray) and value.dtype == np.float32
        and value.shape == shape and np.isfinite(value).all()
        and not np.any((value < 0) | (value > 255)))


def _position(value):
    value = np.asarray(value)
    if (value.shape != (2,) or value.dtype.kind not in 'iuf' or not np.isfinite(value).all()
            or np.any(value != np.rint(value)) or np.any(np.abs(value.astype(np.float64)) > 2**31-1)):
        raise ValueError('finite exact integer translation required')
    return tuple(map(int, value))


def _stage(fields):
    if not isinstance(fields, Mapping) or set(fields) != set(FIELDS):
        raise ValueError('all five original canonical fields required')
    if any(not isinstance(fields[name], np.ndarray) for name in FIELDS):
        raise ValueError('canonical arrays required')
    p, alpha, known, count, info = (fields[name] for name in FIELDS)
    if (alpha.ndim != 2 or min(alpha.shape) < 1 or alpha.dtype != np.float32
            or not _image(p, alpha.shape) or not _mask(known, alpha.shape)
            or count.shape != alpha.shape or count.dtype.kind not in 'iu' or np.any(count < 0)
            or info.shape != alpha.shape or info.dtype.kind != 'f' or not np.isfinite(info).all()
            or not np.isfinite(alpha).all() or np.any((alpha < 0) | (alpha > 1))
            or np.any((info < 0) | (info > 1))):
        raise ValueError('finite canonical coefficients and matching support metadata required')
    return MappingProxyType({name: _readonly(fields[name]) for name in FIELDS})


def _project(drawing, position, background, y, x, exterior):
    """Gather raw canonical texels, preserving individual float32 operations."""
    local_x, local_y = x-position[0], y-position[1]
    height, width = drawing['alpha'].shape
    inside = (local_x >= 0) & (local_x < width) & (local_y >= 0) & (local_y < height)
    predicted = background[y, x].copy()
    known = np.full(x.shape, exterior, bool)
    if inside.any():
        lx, ly = local_x[inside], local_y[inside]
        transmission = np.subtract(np.float32(1), drawing['alpha'][ly, lx], dtype=np.float32)
        below = np.multiply(transmission[:, None], predicted[inside], dtype=np.float32)
        predicted[inside] = np.add(drawing['premultiplied'][ly, lx], below, dtype=np.float32)
        known[inside] = drawing['supported'][ly, lx]
    # The established zero-upper-layer composition normalizes negative zero.
    predicted = np.add(np.float32(0), np.multiply(np.float32(1), predicted, dtype=np.float32), dtype=np.float32)
    return predicted, known


@dataclass(frozen=True, slots=True, init=False)
class OriginalGLSReviewMath:
    """Private original-stage snapshots and a full-pixel, bounded-workspace check.

    ``review`` receives referee data separately from the source-only packet.
    Target RGB/error can affect quality counts only, never selection/prediction.
    Optional ``applied`` is evidence to check, never the mask used for selection.
    """

    drawings: Mapping
    outside_known: Mapping
    canonical_hashes: Mapping
    chunk_pixels: int

    def __init__(self, drawings, *, outside_known, chunk_pixels=65536):
        if (not isinstance(drawings, Mapping) or not drawings
                or any(not isinstance(art, str) or not art.strip() for art in drawings)
                or not isinstance(outside_known, Mapping) or set(outside_known) != set(drawings)
                or any(type(value) is not bool for value in outside_known.values())
                or type(chunk_pixels) is not int or not 1 <= chunk_pixels <= 1048576):
            raise ValueError('artwork maps, explicit exterior flags and bounded chunk size required')
        copied = {art: _stage(fields) for art, fields in drawings.items()}
        if len({fields['alpha'].shape for fields in copied.values()}) != 1:
            raise ValueError('canonical shapes must agree within the scene')
        object.__setattr__(self, 'drawings', MappingProxyType(copied))
        object.__setattr__(self, 'outside_known', MappingProxyType(dict(outside_known)))
        object.__setattr__(self, 'canonical_hashes', MappingProxyType({art: MappingProxyType({
            name: array_sha(value) for name, value in fields.items()}) for art, fields in copied.items()}))
        object.__setattr__(self, 'chunk_pixels', chunk_pixels)

    def review(self, frame, packet, image, supported, error, *, applied=None):
        if (not isinstance(frame, AcceptedContextFrame) or not isinstance(packet, IdentityCandidateView)
                or not isinstance(packet.accepted, CandidateContextView)
                or packet.accepted is not frame.candidate or not isinstance(packet.source, CompositeObservation)):
            raise ValueError('matching accepted frame and original-only identity packet required')
        view, source = packet.accepted, packet.source
        index, sid, art = view.output_index, view.source_id, view.drawing_id
        if (type(index) is not int or not 0 <= index <= 120
                or type(sid) is not int or sid != index*24//60 or source.source_id != sid
                or source.time != sid/24 or frame.source_time != source.time
                or type(art) is not str or art not in self.drawings or art != source.drawing_id
                or source.known_opaque.any() or source.known_transparent.any()
                or type(packet.source_fingerprint) is not str
                or observation_fingerprint(source) != packet.source_fingerprint
                or frame.source_changed is not (index == 0 or sid != (index-1)*24//60)
                or frame.coincident_original is not (index % 5 == 0)):
            raise ValueError('authenticated original, artwork and exact source/output clock required')
        shape = source.image.shape[:2]
        if (any(not _image(value, shape) for value in (image, view.image, view.background,
                source.image, source.background, frame.original_rgb, frame.oracle, frame.baseline_rgb))
                or any(not _mask(value, shape) for value in (supported, view.supported,
                    view.unoccluded, source.unoccluded, frame.baseline_supported))
                or not _error(error, shape) or not _error(frame.accepted_error, shape)
                or applied is not None and not _mask(applied, shape)
                or not _same(frame.original_rgb, source.image)):
            raise ValueError('matching finite float32 images/errors and boolean masks required')
        position = _position(view.position)
        matrix = source.local_to_screen
        if (matrix.shape != (3, 3) or not np.isfinite(matrix).all()
                or not np.array_equal(matrix[:, :2], np.array([[1, 0], [0, 1], [0, 0]]))
                or matrix[2, 2] != 1):
            raise ValueError('source transform must be an exact integer translation')
        held_position = _position(matrix[:2, 2])
        anchor = index % 5 == 0
        if anchor and (position != held_position or not _same(view.background, source.background)
                or not _same(view.unoccluded, source.unoccluded) or not _same(view.image, source.image)):
            raise ValueError('coincident original context and accepted RGB must match source exactly')

        totals = {name: Counter() for name in ('baseline_comparison', 'reference_comparison')}
        n = int(np.prod(shape))
        mask_hash = hashlib.sha256(np.dtype(bool).str.encode()+str(shape).encode())
        expected_hash = hashlib.sha256(np.dtype(np.float32).str.encode()+str((*shape, 3)).encode())
        error_hash = hashlib.sha256(np.dtype(np.float32).str.encode()+str(shape).encode())
        applied_count = changed_count = nonzero_count = bad_count = 0
        applied_maximum = current_maximum = None
        for start in range(0, n, self.chunk_pixels):
            flat = np.arange(start, min(n, start+self.chunk_pixels), dtype=np.int64)
            y, x = np.divmod(flat, shape[1])
            accepted = view.image[y, x]
            rgb, known = image[y, x], supported[y, x]
            if not _same(known, view.supported[y, x]):
                raise ValueError('accepted V26 support changed')
            if anchor:
                selected = np.zeros(flat.shape, bool)
                expected_rgb = source.image[y, x]
                if not _same(rgb, source.image[y, x]):
                    raise ValueError('original-anchor RGB is not a bit-exact copy')
            else:
                drawing, exterior = self.drawings[art], self.outside_known[art]
                query, qknown = _project(drawing, position, view.background, y, x, exterior)
                held, hknown = _project(drawing, held_position, source.background, y, x, exterior)
                selected = known & qknown & hknown & view.unoccluded[y, x] & source.unoccluded[y, x]
                expected_rgb = accepted.copy()
                if selected.any():
                    residual = np.subtract(source.image[y, x][selected].astype(np.float64),
                        held[selected].astype(np.float64), dtype=np.float64)
                    expected = np.clip(np.add(query[selected].astype(np.float64), residual,
                        dtype=np.float64), 0, 255).astype(np.float32)
                    if not _same(rgb[selected], expected):
                        raise ValueError('independent original GLS replacement arithmetic differs')
                    expected_rgb[selected] = expected
            mask_hash.update(selected.tobytes())
            expected_hash.update(expected_rgb.tobytes())
            if applied is not None and not _same(applied[y, x], selected):
                raise ValueError('complete replacement mask differs')
            if not _same(rgb[~selected], accepted[~selected]):
                raise ValueError('RGB outside the complete replacement mask changed')
            actual_error = np.abs(rgb-frame.oracle[y, x]).max(axis=-1)
            error_hash.update(actual_error.tobytes())
            reference_error = np.abs(accepted-frame.oracle[y, x]).max(axis=-1)
            if not _same(error[y, x], actual_error) or not _same(frame.accepted_error[y, x], reference_error):
                raise ValueError('saved or accepted error map differs from raw referee RGB')
            baseline_error = np.abs(frame.baseline_rgb[y, x]-frame.oracle[y, x]).max(axis=-1)
            for name, old_error, old_known in (
                    ('baseline_comparison', baseline_error, frame.baseline_supported[y, x]),
                    ('reference_comparison', reference_error, view.supported[y, x])):
                totals[name].update(pair_counts(actual_error[None], old_error[None], known[None], old_known[None]))
            applied_count += int(selected.sum())
            changed_count += int(np.any(rgb.view(np.uint32) != accepted.view(np.uint32), axis=-1).sum())
            nonzero_count += int((selected & (actual_error != 0)).sum())
            bad_count += int((selected & (actual_error > REGRESSION_POLICY['error_threshold'])).sum())
            if selected.any():
                value = float(actual_error[selected].max())
                applied_maximum = value if applied_maximum is None else max(value, applied_maximum)
            if known.any():
                value = float(actual_error[known].max())
                current_maximum = value if current_maximum is None else max(value, current_maximum)

        row = dict(output_index=index, source_id=sid, drawing_id=art, query_translation=list(position),
            current_sha256=array_sha(image), support_sha256=array_sha(supported),
            accepted_sha256=array_sha(view.image), accepted_support_sha256=array_sha(view.supported),
            baseline_sha256=array_sha(frame.baseline_rgb), baseline_support_sha256=array_sha(frame.baseline_supported),
            current_max=current_maximum, coincident_original=anchor, applied_pixels=applied_count,
            changed_pixels=changed_count, applied_nonzero=nonzero_count, applied_bad=bad_count,
            applied_max_error=applied_maximum, applied_mask_sha256=mask_hash.hexdigest(),
            **{name: dict(counts) for name, counts in totals.items()})
        return dict(frame=row, proof=dict(schema='original_gls_independent_frame_math_v1',
            output_index=index, source_id=sid, drawing_id=art, selected_pixels_verified=applied_count,
            expected_image_sha256=expected_hash.hexdigest(), actual_image_sha256=row['current_sha256'],
            expected_support_sha256=row['accepted_support_sha256'], actual_support_sha256=row['support_sha256'],
            expected_error_sha256=error_hash.hexdigest(), actual_error_sha256=array_sha(error),
            expected_applied_mask_sha256=mask_hash.hexdigest(),
            screen_pixels_verified=n, full_selection_verified=True, selected_arithmetic_verified=True,
            accepted_support_exact=True, nonselected_rgb_exact=True, error_maps_verified=True,
            original_anchor_exact=anchor, anchor_arithmetic_used=False,
            applied_mask_supplied=applied is not None, target_or_error_used_for_selection=False,
            original_stage_provenance_verified_here=False, full_sequence_verified_here=False))
