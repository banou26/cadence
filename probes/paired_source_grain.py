"""Fold-restricted source-null grain and geometry-matched two-path controls.

Three guarded spatial bands separate nuisance calibration, validation and null
controls. This is a supplied-null/stationarity diagnostic, not extracted grain,
independent-sample confidence, or a renderer. Covered residuals are never read.
"""
from dataclasses import asdict
import hashlib

import numpy as np

from cadence.screen_grain_conditioning import ScreenGrainConfig, conditional_operator


REASONS = {0: 'not_required', 1: 'validated_conditional_prediction',
    2: 'insufficient_other_null_views', 3: 'calibration_unavailable',
    4: 'conditional_validation_rejected', 5: 'confirmed_zero_noise'}
CONTROL_CANDIDATE_CAP = 512
CONTROL_OUTPUT_CAP = 16


def _readonly(value):
    value = np.asarray(value)
    value.setflags(write=False)
    return value


def _hash_array(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def _sample(mask, maximum):
    index = np.flatnonzero(mask)
    if len(index) > maximum:
        index = index[np.linspace(0, len(index)-1, maximum, dtype=np.int64)]
    return index


class PairedSourceGrain:
    """Learn one source-only band calibration and condition exact H-restricted folds.

    ``residuals`` is T,H,W,3 original ``image-background`` in source code units;
    only positions certified by uint64 ``known_bits`` may be read. The caller
    owns source/hash binding and supplied outside-canvas null certification.
    ``translations`` is chronological T,2 integer registration. Its dominant
    displacement span chooses perpendicular bands, with x winning ties.

    A confirmed clean bypass requires nonempty provenance and checks every
    certified-null value is zero. Predictions remain finite zero plus explicit
    unavailability masks when noisy calibration, donors or validation fail.
    """

    def __init__(self, residuals, known_bits, *, source_ids, translations, precision,
                 config=None, zero_noise_confirmed=False, zero_noise_provenance=None):
        self.config = ScreenGrainConfig() if config is None else config
        values, bits = np.asarray(residuals), np.asarray(known_bits)
        ids, shifts, w = map(np.asarray, (source_ids, translations, precision))
        if (not isinstance(self.config, ScreenGrainConfig) or values.ndim != 4
                or values.shape[-1] != 3 or values.dtype.kind not in 'fiu'
                or not 1 <= len(values) <= self.config.maximum_sources
                or values.nbytes > self.config.maximum_residual_bytes
                or bits.shape != values.shape[1:3] or bits.dtype != np.uint64
                or ids.shape != (len(values),) or ids.dtype.kind not in 'iu'
                or (ids < 0).any() or (len(ids) > 1 and not (ids[1:] > ids[:-1]).all())
                or shifts.shape != (len(values), 2) or shifts.dtype.kind not in 'fiu'
                or not np.isfinite(shifts).all() or not np.array_equal(shifts, np.rint(shifts))
                or w.shape != (3, 3) or w.dtype.kind not in 'fiu' or not np.isfinite(w).all()
                or not np.allclose(w, w.T, atol=1e-12, rtol=1e-12)
                or np.linalg.eigvalsh(w).min() <= 0 or type(zero_noise_confirmed) is not bool):
            raise ValueError('bounded real source residuals, uint64 null bits, integer geometry and SPD precision required')
        if (bits >> np.uint64(len(values))).any():
            raise ValueError('null bitmask contains an unknown source time')
        if zero_noise_confirmed and (not isinstance(zero_noise_provenance, str) or not zero_noise_provenance.strip()):
            raise ValueError('confirmed clean conditioning requires explicit source provenance')
        self._values, self.known_bits = values, _readonly(bits.copy())
        self.source_ids = tuple(map(int, ids))
        self._source_index = {sid: index for index, sid in enumerate(self.source_ids)}
        self.translations = _readonly(shifts.astype(np.int64, copy=True))
        self.precision = _readonly(w.astype(np.float64, copy=True))
        self.shape, self.count = bits.shape, len(values)
        self._operators = {}
        spans = np.ptp(self.translations, axis=0)
        dominant = 0 if spans[0] >= spans[1] else 1
        self.band_axis = 1-dominant
        length = self.shape[1-self.band_axis]
        cuts = [0, length//3, 2*length//3, length]
        coordinate = (np.arange(self.shape[1])[None, :] if self.band_axis == 0
            else np.arange(self.shape[0])[:, None])
        self.band_masks, bands = {}, {}
        guard = self.config.block_guard
        for index, name in enumerate(('training', 'validation', 'controls')):
            low, high = cuts[index]+guard, cuts[index+1]-guard
            self.band_masks[name] = _readonly(np.broadcast_to((coordinate >= low) & (coordinate < high), self.shape).copy())
            bands[name] = dict(low_inclusive=low, high_exclusive=high)
        complete = bits == np.uint64((1 << self.count)-1)
        training = _sample(complete & self.band_masks['training'], self.config.maximum_training_paths)
        validation = _sample(complete & self.band_masks['validation'], self.config.maximum_validation_paths)
        self.training_indices = _readonly(training)
        self.validation_indices = _readonly(validation)
        self.training_xy = _readonly(np.column_stack((training % self.shape[1], training//self.shape[1])))
        self.validation_xy = _readonly(np.column_stack((validation % self.shape[1], validation//self.shape[1])))
        self.mean = _readonly(np.zeros(3*self.count))
        self.covariance = _readonly(np.zeros((3*self.count, 3*self.count)))
        self._validation = np.empty((3*self.count, 0))
        self.available, self.clean = False, zero_noise_confirmed
        self.calibration_report = dict(schema='paired_source_three_band_grain_v1', config=asdict(self.config),
            source_ids=list(self.source_ids), screen_shape=list(self.shape), translation_span_xy=spans.tolist(),
            dominant_translation_axis='x' if dominant == 0 else 'y',
            band_axis='x' if self.band_axis == 0 else 'y', bands=bands,
            training_paths=len(training), validation_paths=len(validation),
            training_indices_sha256=_hash_array(training), validation_indices_sha256=_hash_array(validation),
            training_xy_sha256=_hash_array(self.training_xy), validation_xy_sha256=_hash_array(self.validation_xy),
            known_bits_sha256=_hash_array(bits), precision=self.precision.tolist(),
            fixed_precision_supplied_not_refit=True, held_times_may_enter_independent_null_calibration=True,
            original_residuals_changed=False, covered_residuals_read=False,
            spatial_disjointness='three contiguous thirds, guards on both sides of each band',
            transport_stationarity_assumption=True, independent_sample_count=None,
            zero_noise_confirmed=zero_noise_confirmed, zero_noise_provenance=zero_noise_provenance)
        if self.clean:
            seen = 0
            for t in range(self.count):
                y, x = np.nonzero((bits & np.uint64(1 << t)) != 0)
                if len(x):
                    noise = self._read_null(np.full(len(x), t, np.int64), np.column_stack((x, y)))
                    if np.any(noise != 0):
                        raise ValueError('confirmed clean source contains nonzero certified-null residual')
                    seen += len(x)
            self.available = seen > 0
            self.calibration_report.update(status='confirmed_zero_noise' if seen else 'no_certified_null_clean_evidence',
                certified_null_values_checked=seen, covariance_fitted=False)
        elif len(training) < self.config.minimum_training_paths:
            self.calibration_report.update(status='insufficient_training_paths', covariance_fitted=False)
        elif len(validation) < self.config.minimum_validation_paths:
            self.calibration_report.update(status='insufficient_validation_paths', covariance_fitted=False)
        else:
            train = self._complete_values(self.training_xy)
            self._validation = self._complete_values(self.validation_xy)
            center = train.mean(axis=1)
            centered = train-center[:, None]
            self.mean = _readonly(center)
            self.covariance = _readonly(centered@centered.T/train.shape[1])
            self.available = True
            self.calibration_report.update(status='calibrated', covariance_fitted=True,
                mean_sha256=_hash_array(self.mean), covariance_sha256=_hash_array(self.covariance))

    def _read_null(self, times, xy):
        times, xy = np.asarray(times), np.asarray(xy)
        if (times.dtype.kind not in 'iu' or xy.dtype.kind not in 'iu'
                or xy.shape != (*times.shape, 2) or (times < 0).any() or (times >= self.count).any()
                or (xy[..., 0] < 0).any() or (xy[..., 0] >= self.shape[1]).any()
                or (xy[..., 1] < 0).any() or (xy[..., 1] >= self.shape[0]).any()):
            raise ValueError('in-bounds source indices and integer screen coordinates required')
        known = self.known_bits[xy[..., 1], xy[..., 0]]
        if ((known & (np.uint64(1) << times.astype(np.uint64))) == 0).any():
            raise ValueError('covered or uncertified residual cannot be read as grain')
        value = self._values[times, xy[..., 1], xy[..., 0]].astype(np.float64)
        if not np.isfinite(value).all():
            raise ValueError('certified-null residual must be finite')
        return value

    def _complete_values(self, xy):
        times = np.broadcast_to(np.arange(self.count)[:, None], (self.count, len(xy)))
        locations = np.broadcast_to(xy[None], (self.count, len(xy), 2))
        return self._read_null(times, locations).transpose(0, 2, 1).reshape(3*self.count, len(xy))

    def _paths(self, screen_xy, visible, held_source_ids):
        xy, required = np.asarray(screen_xy), np.asarray(visible)
        if (xy.shape != (2, self.count, 2) or xy.dtype.kind not in 'iu'
                or required.shape != (2, self.count) or required.dtype != bool):
            raise ValueError('two integer T,2 screen trajectories and boolean visibility required')
        if ((xy[..., 0][required] < 0).any() or (xy[..., 0][required] >= self.shape[1]).any()
                or (xy[..., 1][required] < 0).any() or (xy[..., 1][required] >= self.shape[0]).any()):
            raise ValueError('every required trajectory observation must be on screen')
        held = tuple(held_source_ids)
        if (any(not isinstance(sid, (int, np.integer)) or isinstance(sid, (bool, np.bool_))
                or sid not in self._source_index for sid in held)
                or len(set(held)) != len(held)):
            raise ValueError('distinct known held source IDs required')
        held_bits = sum(1 << self._source_index[sid] for sid in held)
        return xy.astype(np.int64, copy=False), required, held_bits

    def _operator(self, bits, query):
        key = int(bits), int(query)
        if key in self._operators:
            return self._operators[key]
        observed_times = np.asarray([t for t in range(self.count) if int(bits) & (1 << t)], np.int64)
        row = dict(query_source_id=self.source_ids[query], donor_source_ids=[self.source_ids[t] for t in observed_times],
            available=False, reason=3 if not self.available else 2)
        result = dict(report=row, observed_times=observed_times, operator=None, linear=None)
        if self.available and len(observed_times) >= self.config.minimum_other_views:
            if query in observed_times:
                raise ValueError('recipient time cannot be a nuisance donor')
            observed = (3*observed_times[:, None]+np.arange(3)).ravel()
            target = 3*query+np.arange(3)
            operator, covariance = conditional_operator(self.covariance, observed, target, self.config.ridge_sigma)
            predicted = self.mean[target, None]+operator@(self._validation[observed]-self.mean[observed, None])
            residual = (self._validation[target]-predicted).T
            raw = self._validation[target].T
            energy = float(np.einsum('ni,ij,nj->', residual, self.precision, residual)/len(raw))
            raw_energy = float(np.einsum('ni,ij,nj->', raw, self.precision, raw)/len(raw))
            accepted = raw_energy > 0 and energy <= (1-self.config.minimum_validation_gain)*raw_energy
            linear = np.zeros((3, 3*self.count))
            linear[:, target] = np.eye(3)
            linear[:, observed] -= operator
            row.update(available=bool(accepted), reason=1 if accepted else 4,
                raw_validation_energy=raw_energy, residual_validation_energy=energy,
                modeled_residual_energy=max(0., float(np.trace(self.precision@covariance))),
                validation_paths=self._validation.shape[1])
            result.update(operator=operator, observed=observed, query=target, linear=linear)
        self._operators[key] = result
        return result

    def _at(self, xy, query, donor_bits):
        model = self._operator(donor_bits, query)
        if not model['report']['available']:
            return np.zeros(3), model
        times = model['observed_times']
        values = self._read_null(times, np.broadcast_to(xy, (len(times), 2))).reshape(-1)
        mean = self.mean[model['query']]+model['operator']@(values-self.mean[model['observed']])
        return mean, model

    def predict_paths(self, screen_xy, visible, *, held_source_ids):
        """Predict two trajectories using only certified-null donors outside H.

        Source-ID exclusion applies to training and evaluation predictions alike.
        This method does not know which RGB will later train artwork coefficients.
        Finite zero values are placeholders unless ``available`` is true.
        """
        held_source_ids = tuple(held_source_ids)
        xy, required, held_bits = self._paths(screen_xy, visible, held_source_ids)
        mean = np.zeros((2, self.count, 3))
        available = np.zeros((2, self.count), bool)
        donor_bits = np.zeros((2, self.count), np.uint64)
        reasons = np.zeros((2, self.count), np.int8)
        reports = {}
        for path, t in zip(*np.nonzero(required)):
            if self.clean and self.available:
                available[path, t], reasons[path, t] = True, 5
                continue
            x, y = xy[path, t]
            bits = int(self.known_bits[y, x]) & ~held_bits & ~(1 << t)
            donor_bits[path, t] = bits
            mean[path, t], model = self._at(xy[path, t], t, bits)
            reasons[path, t] = model['report']['reason']
            available[path, t] = model['report']['available']
            reports[f'{bits}:{t}'] = model['report'].copy()
        return dict(mean=mean, available=available, donor_bits=donor_bits, reasons=reasons,
            reasons_map=REASONS.copy(), operator_reports=reports, screen_xy=xy.copy(), visible=required.copy(),
            held_source_ids=sorted(map(int, held_source_ids)), all_required_available=bool(available[required].all()),
            calibration_status=self.calibration_report['status'], covered_residual_used=False)

    def _validate_packet(self, packet):
        xy, required, held_bits = self._paths(packet['screen_xy'], packet['visible'], packet['held_source_ids'])
        bits, available = np.asarray(packet['donor_bits']), np.asarray(packet['available'])
        if (bits.shape != required.shape or bits.dtype != np.uint64
                or available.shape != required.shape or available.dtype != bool):
            raise ValueError('original donor masks and availability required')
        expected_bits = np.zeros(required.shape, np.uint64)
        expected_available = np.zeros(required.shape, bool)
        for path, t in zip(*np.nonzero(required)):
            if self.clean and self.available:
                expected_available[path, t] = True
            else:
                x, y = xy[path, t]
                donors = int(self.known_bits[y, x]) & ~held_bits & ~(1 << t)
                expected_bits[path, t] = donors
                expected_available[path, t] = self._operator(donors, t)['report']['available']
        if not np.array_equal(bits, expected_bits) or not np.array_equal(available, expected_available):
            raise ValueError('packet donor masks or availability do not match the original restricted fold')
        return xy, required, held_bits

    def paired_innovation_model(self, packet, *, first, second):
        """Return the modeled SAME-screen innovation difference covariance.

        Cross-time terms come from the difference of full linear residual
        operators. Cross-spatial covariance is not modeled by this calibration.
        """
        self._validate_packet(packet)
        a, b = tuple(first), tuple(second)
        for endpoint in (a, b):
            if (len(endpoint) != 2 or any(not isinstance(index, (int, np.integer))
                    or isinstance(index, (bool, np.bool_)) for index in endpoint)
                    or endpoint[0] not in (0, 1) or not 0 <= endpoint[1] < self.count):
                raise ValueError('path/source-index endpoint required')
        if not packet['available'][a] or not packet['available'][b]:
            return dict(available=False, reason='endpoint_nuisance_unavailable')
        if not np.array_equal(packet['screen_xy'][a], packet['screen_xy'][b]):
            return dict(available=False, reason='cross_spatial_covariance_not_modeled')
        if self.clean:
            covariance = np.zeros((3, 3))
        else:
            first_model = self._operator(int(packet['donor_bits'][a]), a[1])
            second_model = self._operator(int(packet['donor_bits'][b]), b[1])
            linear = first_model['linear']-second_model['linear']
            covariance = linear@self.covariance@linear.T
            covariance = (covariance+covariance.T)/2
        return dict(available=True, covariance=covariance,
            weighted_energy=max(0., float(np.trace(self.precision@covariance))),
            scope='modeled joint time/BGR residual difference, not sum of marginals or realized grain')

    def matched_controls(self, screen_xy, visible, *, held_source_ids, packet=None):
        """Find bounded whole-footprint null translations and restrict their donors.

        Only geometry/null certification selects offsets. Extra null observations
        at control pixels cannot augment the recipient donor sets. Returned null
        innovations retain both trajectories jointly; they contain no background
        design. A caller testing fit gains must retain the ORIGINAL B design.
        """
        held_source_ids = tuple(held_source_ids)
        xy, required, held_bits = self._paths(screen_xy, visible, held_source_ids)
        if packet is None:
            packet = self.predict_paths(xy, required, held_source_ids=held_source_ids)
        if (not np.array_equal(packet['screen_xy'], xy) or not np.array_equal(packet['visible'], required)
                or packet['held_source_ids'] != sorted(map(int, held_source_ids))):
            raise ValueError('matched controls require the exact original fold packet')
        self._validate_packet(packet)
        positions = xy[required]
        status, offsets, searched, total = 'no_required_observations', np.empty((0, 2), np.int64), 0, 0
        if len(positions):
            low, high = -positions.min(axis=0), np.asarray([self.shape[1]-1, self.shape[0]-1])-positions.max(axis=0)
            band = self.calibration_report['bands']['controls']
            low[self.band_axis] = max(low[self.band_axis], band['low_inclusive']-positions[:, self.band_axis].min())
            high[self.band_axis] = min(high[self.band_axis], band['high_exclusive']-1-positions[:, self.band_axis].max())
            if (high < low).any():
                status = 'required_footprint_does_not_fit_control_band'
            else:
                extent = high-low+1
                total = int(extent.prod())
                sample = np.arange(total) if total <= CONTROL_CANDIDATE_CAP else np.linspace(0, total-1, CONTROL_CANDIDATE_CAP, dtype=np.int64)
                candidates = np.column_stack((sample % extent[0]+low[0], sample//extent[0]+low[1]))
                searched = len(candidates)
                eligible = np.ones(searched, bool)
                constraints = {}
                for path, t in zip(*np.nonzero(required)):
                    point = tuple(xy[path, t])
                    needed = int(packet['donor_bits'][path, t]) | (1 << t)
                    constraints[point] = constraints.get(point, 0) | needed
                for point, needed in sorted(constraints.items()):
                    target = candidates+point
                    bits = self.known_bits[target[:, 1], target[:, 0]]
                    eligible &= (bits & np.uint64(needed)) == np.uint64(needed)
                    if not eligible.any():
                        break
                selected = np.flatnonzero(eligible)
                if len(selected) > CONTROL_OUTPUT_CAP:
                    selected = selected[np.linspace(0, len(selected)-1, CONTROL_OUTPUT_CAP, dtype=np.int64)]
                offsets = candidates[selected]
                status = 'matched_null_controls' if len(offsets) else 'no_match_among_bounded_candidates'
        shape = (len(offsets), 2, self.count, 3)
        values, mean = np.zeros(shape), np.zeros(shape)
        available = np.zeros(shape[:-1], bool)
        for index, offset in enumerate(offsets):
            for path, t in zip(*np.nonzero(required)):
                point = xy[path, t]+offset
                values[index, path, t] = self._read_null(np.asarray(t), point)
                if self.clean and self.available:
                    available[index, path, t] = True
                else:
                    mean[index, path, t], model = self._at(point, t, int(packet['donor_bits'][path, t]))
                    available[index, path, t] = model['report']['available']
        innovation = values-mean
        return dict(status=status, offsets_xy=offsets, null_values=values, mean=mean,
            innovation=innovation, available=available, visible=required.copy(),
            donor_bits=packet['donor_bits'].copy(), held_source_ids=packet['held_source_ids'],
            geometry_candidate_count=total, candidates_tested=searched,
            candidate_cap=CONTROL_CANDIDATE_CAP, control_cap=CONTROL_OUTPUT_CAP,
            matched_controls=len(offsets), complete_corrected_controls=int(available[:, required].all(axis=1).sum()),
            original_background_design_required=True, shifted_backgrounds_not_used=True,
            transport_stationarity_assumption=True, independent_sample_count=None,
            empty_search_scope='no match in bounded geometry-selected candidates, not proof of global absence')
