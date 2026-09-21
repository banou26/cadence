"""Exploratory spatial transparency prior from original exact-null evidence.

Source equality does not prove transparency on a constant background. Connected
component propagation is an explicit shape assumption and can erase camouflaged
opaque artwork. This helper proposes unsupported canonical texels only; it does
not modify coefficients, promote renderer support, or process grain as clean.
"""
from dataclasses import dataclass
import hashlib
import json
from types import MappingProxyType

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .contextual_composite import _same_pixels, _slices, observation_fingerprint
from .inverse_drawing import CompositeObservation, _readonly


DEFAULT_MINIMUM_VIEWS = 2
DEFAULT_MAXIMUM_PIXELS = 4_194_304
DEFAULT_MAXIMUM_SOURCES = 128


def _integer(value, name, minimum):
    if type(value) is not int or value < minimum:
        raise ValueError(name+' must be an integer >= '+str(minimum))
    return value


def _array_sha(value):
    value = np.ascontiguousarray(value)
    digest = hashlib.sha256()
    digest.update(value.dtype.str.encode('ascii'))
    digest.update(str(value.shape).encode('ascii'))
    digest.update(value.tobytes())
    return digest.hexdigest()


@dataclass(frozen=True)
class CleanNullComponentResult:
    """Immutable evidence with an explicitly prior-dependent proposal mask."""

    _arrays: object
    _report_json: str

    @property
    def proposal(self):
        return self._arrays['proposal']

    @property
    def report(self):
        return json.loads(self._report_json)

    def to_arrays(self):
        return dict(self._arrays)


def _exterior_contacts(observation, shape, local_null):
    """Jointly observed canonical-border/exterior contacts, not image borders."""
    h, w = shape
    sh, sw = observation.image.shape[:2]
    dx, dy = np.rint(observation.local_to_screen[:2, 2]).astype(np.int64)
    contact = np.zeros(shape, bool)
    borders = ((np.arange(h), np.zeros(h, np.int64), -1, 0),
               (np.arange(h), np.full(h, w-1, np.int64), 1, 0),
               (np.zeros(w, np.int64), np.arange(w), 0, -1),
               (np.full(w, h-1, np.int64), np.arange(w), 0, 1))
    for y, x, ox, oy in borders:
        sx, sy = x+dx+ox, y+dy+oy
        found = (sx >= 0) & (sy >= 0) & (sx < sw) & (sy < sh) & local_null[y, x]
        indices = np.flatnonzero(found)
        if not len(indices):
            continue
        xx, yy = sx[indices], sy[indices]
        good = observation.unoccluded[yy, xx] & _same_pixels(
            observation.image[yy, xx], observation.background[yy, xx])
        contact[y[indices[good]], x[indices[good]]] = True
    return contact


def fit_clean_null_components(observations, shape, *, existing_supported,
                              existing_alpha, existing_premultiplied,
                              outside_known=False, zero_noise_confirmed=False,
                              zero_noise_provenance=None,
                              minimum_views=DEFAULT_MINIMUM_VIEWS,
                              maximum_pixels=DEFAULT_MAXIMUM_PIXELS,
                              maximum_sources=DEFAULT_MAXIMUM_SOURCES):
    """Collect one artwork's originals and propose seeded null components.

    Nodes require at least ``minimum_views`` visible originals, with bit-exact
    float32 I==B in every visible observation. Four-neighbor edges require that
    many jointly visible exact-null originals. A numerical change in observed
    background seeds the ideal unchanged-art physical model at alpha=P=0;
    signed-zero differences are not excitation. An independently declared
    transparent exterior seeds only through actually visible exact-null border
    contacts, also repeated in distinct originals. Image boundaries are not an
    exterior measurement.

    Supported nonzero alpha/P are barriers, even when their source color happens
    to match the background. Existing supported coefficients are never changed.
    All propagation to other nodes is a spatial shape prior, not a consequence
    of their pointwise equations. Missing source coverage never becomes a node.
    """
    minimum_views = _integer(minimum_views, 'minimum_views', 2)
    maximum_pixels = _integer(maximum_pixels, 'maximum_pixels', 1)
    maximum_sources = _integer(maximum_sources, 'maximum_sources', 2)
    shape = tuple(shape)
    if (len(shape) != 2 or any(type(n) is not int or n < 1 for n in shape)
            or shape[0]*shape[1] > maximum_pixels
            or shape[0]*shape[1] > np.iinfo(np.int32).max
            or minimum_views > maximum_sources):
        raise ValueError('bounded positive canonical shape and view settings required')
    if type(outside_known) is not bool or type(zero_noise_confirmed) is not bool:
        raise ValueError('independent boolean clean and exterior declarations required')
    if (zero_noise_provenance is not None
            and (not isinstance(zero_noise_provenance, str) or not zero_noise_provenance.strip())):
        raise ValueError('clean provenance must be a nonempty string or None')
    if zero_noise_confirmed and zero_noise_provenance is None:
        raise ValueError('independent clean confirmation requires provenance')
    supported, alpha, premultiplied = map(np.asarray,
        (existing_supported, existing_alpha, existing_premultiplied))
    if (supported.shape != shape or supported.dtype != bool
            or alpha.shape != shape or alpha.dtype != np.float32
            or premultiplied.shape != (*shape, 3) or premultiplied.dtype != np.float32
            or not np.isfinite(alpha).all() or not np.isfinite(premultiplied).all()
            or np.any((alpha < 0) | (alpha > 1))
            or np.any((premultiplied < 0) | (premultiplied > 255))):
        raise ValueError('finite float32 canonical P/alpha and boolean support required')
    input_hashes = {name: _array_sha(value) for name, value in (
        ('supported', supported), ('alpha', alpha), ('premultiplied', premultiplied))}
    transparent = supported & (alpha == 0) & np.all(premultiplied == 0, axis=-1)
    protected_barrier = supported & ~transparent
    h, w = shape
    count, null_count, exterior_count = (np.zeros(shape, np.int64) for _ in range(3))
    horizontal = np.zeros((h, max(0, w-1)), np.int64)
    vertical = np.zeros((max(0, h-1), w), np.int64)
    first_source = np.full(shape, -1, np.int64)
    first_background = np.zeros((*shape, 3), np.float32)
    varied = np.zeros(shape, bool)
    source_ids, fingerprints, times = [], [], []
    identity, screen_shape = None, None
    for raw in observations:
        if len(source_ids) >= maximum_sources:
            raise ValueError('source count exceeds bounded complete collection; no subsampling')
        try:
            obs = raw if isinstance(raw, CompositeObservation) else CompositeObservation(**vars(raw))
        except (TypeError, AttributeError) as error:
            raise ValueError('original CompositeObservation-compatible object required') from error
        if (obs.source_id > np.iinfo(np.int64).max
                or (identity is not None and obs.drawing_id != identity)
                or (source_ids and (obs.source_id <= source_ids[-1] or obs.time <= times[-1]))
                or (screen_shape is not None and obs.image.shape[:2] != screen_shape)
                or obs.known_opaque.any() or obs.known_transparent.any()):
            raise ValueError('one artwork, distinct chronological unlabelled originals required')
        matrix = obs.local_to_screen
        if (not np.array_equal(matrix[:2, :2], np.eye(2))
                or not np.array_equal(matrix[2], [0, 0, 1])
                or not np.array_equal(matrix[:2, 2], np.rint(matrix[:2, 2]))):
            raise ValueError('whole-pixel source translations required')
        identity, screen_shape = obs.drawing_id, obs.image.shape[:2]
        source_ids.append(int(obs.source_id))
        times.append(float(obs.time))
        fingerprints.append(observation_fingerprint(obs))
        if not zero_noise_confirmed:
            continue
        local_null = np.zeros(shape, bool)
        selection = _slices(matrix, shape, screen_shape)
        if selection is not None:
            local, screen = selection
            visible = obs.unoccluded[screen]
            background = obs.background[screen]
            fresh = visible & (count[local] == 0)
            varied[local] |= visible & ~fresh & np.any(background != first_background[local], axis=-1)
            first_background[local][fresh] = background[fresh]
            first_source[local][fresh] = obs.source_id
            count[local] += visible
            local_null[local] = visible & _same_pixels(obs.image[screen], background)
            null_count += local_null
            horizontal += local_null[:, :-1] & local_null[:, 1:]
            vertical += local_null[:-1] & local_null[1:]
            if outside_known:
                exterior_count += _exterior_contacts(obs, shape, local_null)
    if not source_ids:
        raise ValueError('at least one original source required')
    eligible = ((count >= minimum_views) & (null_count == count) & ~protected_barrier
                & zero_noise_confirmed)
    seed_excitation = eligible & varied
    seed_exterior = eligible & (exterior_count >= minimum_views) & outside_known
    horizontal_used = (horizontal >= minimum_views) & eligible[:, :-1] & eligible[:, 1:]
    vertical_used = (vertical >= minimum_views) & eligible[:-1] & eligible[1:]
    node = np.full(shape, -1, np.int32)
    node[eligible] = np.arange(int(eligible.sum()), dtype=np.int32)
    component = np.full(shape, -1, np.int32)
    if eligible.any():
        first = np.concatenate((node[:, :-1][horizontal_used], node[:-1][vertical_used]))
        second = np.concatenate((node[:, 1:][horizontal_used], node[1:][vertical_used]))
        graph = coo_matrix((np.ones(len(first), bool), (first, second)),
                           shape=(int(eligible.sum()), int(eligible.sum()))).tocsr()
        number, labels = connected_components(graph, directed=False, return_labels=True)
        component[eligible] = labels
        seeded = np.zeros(number, bool)
        seeded[component[seed_excitation | seed_exterior]] = True
        proposal = np.zeros(shape, bool)
        proposal[eligible] = seeded[labels] & ~supported[eligible]
    else:
        number, seeded = 0, np.zeros(0, bool)
        proposal = np.zeros(shape, bool)
    arrays = dict(proposal=proposal, existing_supported=supported,
        existing_transparent=transparent, protected_nontransparent=protected_barrier,
        observation_count=count, exact_null_count=null_count, first_source=first_source,
        first_background=first_background, background_varied=varied,
        exterior_joint_count=exterior_count, horizontal_joint_count=horizontal,
        vertical_joint_count=vertical, eligible=eligible, seed_excitation=seed_excitation,
        seed_exterior=seed_exterior, horizontal_used=horizontal_used,
        vertical_used=vertical_used, component_id=component)
    if any(_array_sha(value) != input_hashes[name] for name, value in (
            ('supported', supported), ('alpha', alpha), ('premultiplied', premultiplied))):
        raise ValueError('existing canonical inputs changed during collection')
    report = dict(schema='clean_exact_null_component_prior_v1', drawing_id=identity,
        shape=list(shape), screen_shape=list(screen_shape), source_ids=source_ids,
        source_times=times, source_fingerprints=fingerprints, minimum_views=minimum_views,
        maximum_pixels=maximum_pixels, maximum_sources=maximum_sources,
        zero_noise_confirmed=zero_noise_confirmed, zero_noise_provenance=zero_noise_provenance,
        outside_known=outside_known, input_array_sha256=input_hashes,
        observed_pixels=int((count > 0).sum()),
        observed_exact_null_pixels=int(((count > 0) & (null_count == count)).sum()),
        eligible_pixels=int(eligible.sum()), component_count=int(number),
        seeded_component_count=int(seeded.sum()), proposal_pixels=int(proposal.sum()),
        direct_excitation_proposals=int((proposal & seed_excitation).sum()),
        direct_exterior_contact_proposals=int((proposal & seed_exterior).sum()),
        propagated_shape_prior_proposals=int((proposal & ~seed_excitation & ~seed_exterior).sum()),
        protected_nontransparent_exact_null_pixels=int((protected_barrier & (count > 0)
            & (null_count == count)).sum()),
        positive_horizontal_edges=int(horizontal_used.sum()),
        positive_vertical_edges=int(vertical_used.sum()),
        retained_evidence_bytes=sum(value.nbytes for value in arrays.values()),
        existing_supported_proposed=bool((proposal & supported).any()),
        coefficient_arrays_modified=False, renderer_support_modified=False,
        query_or_target_artwork_access=False, grain_enabled=False,
        method='undirected four-neighbor source-evidence components with transparent seeds',
        semantics='explicit spatial shape assumption, NOT inferred or proven transparency',
        camouflage_false_promotion_possible=True,
        pointwise_identifiability_or_pixel_perfect_guarantee=False,
        limitations=[
            'Clean confirmation, artwork identity, geometry, background, visibility and exterior are independent supplied contracts.',
            'Chronological input checks do not establish a complete scene roster; a future driver must bind every expected original ID and fingerprint.',
            'Background excitation identifies zero alpha only under the ideal unchanged-art physical model; stored equality is not a native roundoff certificate.',
            'A camouflaged opaque region can satisfy every null observation and join a seeded transparent component.',
            'Propagated transparency is a shape prior; repeat counts and connectivity do not prove it.',
            'Unobserved nodes, unseeded components, supported nontransparent nodes and noisy inputs are not proposed.',
            'No candidate coefficients or output support are produced; a separate prospective native trial is required.'])
    immutable = MappingProxyType({name: _readonly(value) for name, value in arrays.items()})
    return CleanNullComponentResult(immutable, json.dumps(report, sort_keys=True, allow_nan=False))
