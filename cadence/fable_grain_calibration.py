"""Calibrate a source-only context-mean estimator against exterior anchors.

This is the corrected successor to `fable_grain_admission`, which is frozen
with its claims withdrawn. The protocol it implements is
`work/fable/GRAIN_CALIBRATION_PROTOCOL.md`, fixed by hash before any run.

What it produces is a HEURISTIC threshold for a native trial to test. It is not
admission, not a bound and not a guarantee. Nothing here converts a measured
RMS into a failure probability. A Chebyshev requirement is reported to show the
size of the gap, but it too is conditional: it would need a bound on the TRUE
second moment, and an empirical RMS is not one, so no distribution-free
certificate is available or claimed by either route.

Four things the previous version got wrong, and how each is answered:

- A calibration factor taken from the same realized values it then verified
  made the check unfailable. There is no such factor here, and no selected
  quantity appears in its own verification.
- A control was credited with the paired mode's anchor set. Every mode's
  statistics now come from that mode's own matched certified anchors.
- Exactly cancelling control modes carry `primary_target_validation` evidence
  that was discarded. It is retained.
- A legitimate `insufficient_certified_anchors_in_bounded_search` result
  aborted the read. It is retained as an explicit ineligibility class with its
  occurrence mass.

Public surface:
- stream_groups(path): the top-level `scores` array, one element at a time,
  with strict separators and a validated document suffix.
- Document(path, collect=...): the same walk, also capturing named
  top-level keys, so a recount and the producer's own declaration of it
  come from one read rather than two or from trusting one of them.
- summarize_group(group): one group's occurrences and its three modes, each
  keeping its own anchors, plus exact modes' primary-target evidence.
- coincident_prediction(record, mode): a diagnostic class where a control's
  prediction coincides with the paired one, or both sides are unavailable.
  It is not a finding of structural stencil identity and excludes nothing.
- split_selection(records): the value-independent selection/held-out split.
- headroom_threshold(records, grid, headroom): the largest grid threshold that
  keeps the required headroom below the gate on the groups given to it.
- realized_tail(records, threshold, mode): what a threshold actually admits.
- GroupColumns and its column_* functions: the same behaviour over flat
  arrays, for whole-pack runs where a dict per group would not fit.
- prediction_matches_training_moment(record): arithmetic agreement between a
  recorded prediction and its recorded training moment, which is not a proof
  of out-of-sample computation.
"""
import array
from collections import Counter
import json
import math


GATE = 4.
BUFFER = 1 << 20
MODES = ('paired', 'fixed_screen', 'wrong_held_offset')
SCORED = 'empirically_scored'
EXACT = 'exact_algebraic_cancellation'
INSUFFICIENT = 'insufficient_certified_anchors_in_bounded_search'
STATUSES = (SCORED, EXACT, INSUFFICIENT)


def chebyshev_sigma(occurrences, budget, *, channels=3):
    """The distribution-free RMS a union bound would actually require.

    Chebyshev needs `channels*occurrences*sigma**2/GATE**2 <= budget`, where
    sigma bounds the TRUE second moment. An empirical RMS is not such a bound,
    so comparing this figure against measured predictions is itself
    conditional and delivers no distribution-free certificate. It is reported
    so the size of the gap is visible: at the pack's populations it lands four
    orders of magnitude below any predicted RMS present, which is why this
    module offers a heuristic and not a bound.
    """
    for name, value in (('occurrences', occurrences), ('budget', budget), ('channels', channels)):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(name+' must be a finite number')
    if occurrences <= 0 or budget <= 0 or channels <= 0:
        raise ValueError('occurrences, budget and channels must be positive')
    return math.sqrt(GATE*GATE*budget/(channels*occurrences))


WHITESPACE = ' \t\n\r'
DELIMITERS = WHITESPACE+',:]}'


def _refuse_constant(token):
    raise ValueError('JSON does not define '+token)


class _Reader:
    """Strict incremental reader over one JSON document.

    Two things here are less obvious than they look. `NaN`, `Infinity` and
    `-Infinity` are Python extensions that `json` accepts by default, and a
    NaN reaching a threshold comparison silently admits everything, so they are
    refused anywhere in the document. And a value may end exactly at a read
    boundary: `raw_decode` will happily return `123` from a buffer whose next
    block begins `456`, so a decoded value that touches the end of the buffer
    is re-decoded after a refill rather than accepted.
    """

    def __init__(self, path):
        self.path = path
        self.stream = open(path, encoding='utf-8')
        self.buffer = ''
        self.done = False
        self.decoder = json.JSONDecoder(parse_constant=_refuse_constant)

    def close(self):
        self.stream.close()

    def fill(self):
        block = self.stream.read(BUFFER)
        if block:
            self.buffer += block
            return True
        self.done = True
        return False

    def _skip(self):
        """Drop JSON whitespace only; other blank characters are not legal."""
        index = 0
        while index < len(self.buffer) and self.buffer[index] in WHITESPACE:
            index += 1
        self.buffer = self.buffer[index:]

    def peek(self):
        """Next non-whitespace character, or '' at end of document."""
        while True:
            self._skip()
            if self.buffer:
                return self.buffer[0]
            if not self.fill():
                return ''

    def take(self, character):
        if self.peek() != character:
            raise ValueError('expected '+repr(character)+' in '+str(self.path))
        self.buffer = self.buffer[1:]

    def value(self):
        """Decode one complete JSON value, refilling until it parses."""
        while True:
            self._skip()
            if self.buffer:
                try:
                    value, end = self.decoder.raw_decode(self.buffer)
                except ValueError:
                    if self.done:
                        raise ValueError('truncated or malformed value in '+str(self.path))
                else:
                    # `raw_decode` returns the longest value the BUFFER holds,
                    # which for `12345.` is 12345 with a '.' still to come. So
                    # a value is only accepted once a real delimiter follows
                    # it, or the document has ended; anything else means the
                    # token is still being read and the buffer must grow.
                    ending = end >= len(self.buffer)
                    if not ending and self.buffer[end] in DELIMITERS:
                        self.buffer = self.buffer[end:]
                        return value
                    if self.done:
                        if ending:
                            self.buffer = self.buffer[end:]
                            return value
                        raise ValueError('value not delimited in '+str(self.path))
            elif self.done:
                raise ValueError('truncated value in '+str(self.path))
            if not self.fill() and not self.buffer:
                raise ValueError('truncated value in '+str(self.path))


def stream_groups(path):
    """Yield the elements of the document's TOP-LEVEL `scores` array.

    A text search for the key would match one nested in metadata, and a
    forgiving element loop accepts `[{},,{}]` and `[{}{}]` as two elements
    each. Both were real defects in the first version, so this walks the
    document: an object at the top, `scores` matched as a key at that level
    only, one separator exactly between elements, and a complete, well-formed
    remainder after the array closes.
    """
    reader = _Reader(path)
    try:
        reader.take('{')
        seen, yielded = set(), False
        if reader.peek() == '}':
            raise ValueError('no top-level scores array in '+str(path))
        while True:
            key = reader.value()
            if not isinstance(key, str):
                raise ValueError('non-string key in '+str(path))
            if key in seen:
                raise ValueError('duplicate top-level key '+repr(key)+' in '+str(path))
            seen.add(key)
            reader.take(':')
            if key == 'scores':
                reader.take('[')
                yielded = True
                if reader.peek() == ']':
                    reader.take(']')
                else:
                    while True:
                        yield reader.value()
                        character = reader.peek()
                        if character == ']':
                            reader.take(']')
                            break
                        reader.take(',')
                        if reader.peek() in '],':
                            raise ValueError('empty scores element in '+str(path))
            else:
                reader.value()
            character = reader.peek()
            if character == '}':
                reader.take('}')
                break
            reader.take(',')
        if reader.peek() != '':
            raise ValueError('trailing content after the document in '+str(path))
        if not yielded:
            raise ValueError('no top-level scores array in '+str(path))
    finally:
        reader.close()


def _finite(value, name):
    """A real, finite, non-negative magnitude. Booleans are not magnitudes."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(name+' must be a JSON number')
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ValueError(name+' must be finite and non-negative')
    return value


def _count(value, name):
    """An exact non-negative integer, with no lossy or boolean coercion."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(name+' must be an exact integer')
    if value < 0:
        raise ValueError(name+' must be non-negative')
    return value


class Document:
    """One pass over a validation report, yielding scores and keeping keys.

    A caller that needs both the score rows and the producer's own `totals`
    would otherwise walk a gigabyte twice, or trust one of them unchecked.
    Requested top-level keys are captured as the same walk passes them, so the
    recount and the declaration come from a single read of a single file.

    `collected` is only complete once `scores()` has been exhausted, because a
    key alphabetically after `scores` has not been reached before then.
    """

    def __init__(self, path, *, collect=()):
        self.path = path
        self.wanted = frozenset(collect)
        self.collected = {}
        self.finished = False

    def scores(self):
        reader = _Reader(self.path)
        try:
            reader.take('{')
            seen, yielded = set(), False
            if reader.peek() == '}':
                raise ValueError('no top-level scores array in '+str(self.path))
            while True:
                key = reader.value()
                if not isinstance(key, str):
                    raise ValueError('non-string key in '+str(self.path))
                if key in seen:
                    raise ValueError('duplicate top-level key '+repr(key)+' in '+str(self.path))
                seen.add(key)
                reader.take(':')
                if key == 'scores':
                    reader.take('[')
                    yielded = True
                    if reader.peek() == ']':
                        reader.take(']')
                    else:
                        while True:
                            yield reader.value()
                            character = reader.peek()
                            if character == ']':
                                reader.take(']')
                                break
                            reader.take(',')
                            if reader.peek() in '],':
                                raise ValueError('empty scores element in '+str(self.path))
                else:
                    value = reader.value()
                    if key in self.wanted:
                        self.collected[key] = value
                character = reader.peek()
                if character == '}':
                    reader.take('}')
                    break
                reader.take(',')
            if reader.peek() != '':
                raise ValueError('trailing content after the document in '+str(self.path))
            if not yielded:
                raise ValueError('no top-level scores array in '+str(self.path))
            missing = self.wanted-set(self.collected)
            if missing:
                raise ValueError('document lacks top-level keys '+repr(sorted(missing)))
            self.finished = True
        finally:
            reader.close()


def _channels(value, name, path='mode'):
    if not isinstance(value, list):
        raise ValueError(path+' '+name+' must be a list')
    values = [_finite(item, path+' '+name) for item in value]
    if len(values) != 3:
        raise ValueError(path+' '+name+' must carry three channels')
    return values


def _mode(entry):
    """One mode, keeping its OWN anchors rather than borrowing the paired set."""
    status = entry.get('status')
    if status == INSUFFICIENT:
        # A legitimate v3 outcome: the bounded anchor search did not find
        # enough certified positions. It carries occurrence mass and must be
        # reported as ineligible, never dropped and never called exact.
        return dict(status=INSUFFICIENT, training=_count(entry.get('training', 0), 'training'),
            validation=_count(entry.get('validation', 0), 'validation'))
    if status == EXACT:
        # An empty stencil: the mean contrast cancels algebraically, so the
        # prediction is exactly zero. A control in this state still carries
        # primary-target evidence about the true contrast at its anchors.
        target = entry.get('primary_target_validation')
        result = dict(status=EXACT, predicted_channels=[0., 0., 0.], predicted=0.)
        if target:
            realized = _channels(target['validation_rmse'], 'validation_rmse')
            samples = _count(target['samples'], 'samples')
            bad = _count(target['bad_over_four'], 'bad_over_four')
            if bad > samples:
                raise ValueError('bad_over_four exceeds samples')
            result.update(has_primary_target=True, samples=samples, bad=bad,
                maximum=_finite(target['maximum_absolute_error'], 'maximum_absolute_error'),
                realized_channels=realized, realized=max(realized))
        else:
            result.update(has_primary_target=False, samples=0, bad=0, maximum=0.,
                realized_channels=[0., 0., 0.], realized=0.)
        return result
    if status != SCORED:
        raise ValueError('unknown score status '+repr(status))
    predicted = _channels(entry['predicted_rmse'], 'predicted_rmse')
    realized = _channels(entry['validation_rmse'], 'validation_rmse')
    training = entry.get('training_model') or {}
    samples = _count(entry['samples'], 'samples')
    bad = _count(entry['bad_over_four'], 'bad_over_four')
    if bad > samples:
        raise ValueError('bad_over_four exceeds samples')
    return dict(status=SCORED, predicted=max(predicted), realized=max(realized),
        predicted_channels=predicted, realized_channels=realized, samples=samples, bad=bad,
        training_samples=_count(entry['training_samples'], 'training_samples'),
        maximum=_finite(entry['maximum_absolute_error'], 'maximum_absolute_error'),
        training_second_moment=[_finite(value, 'second_moment')
            for value in training.get('second_moment', ())])


def summarize_group(group):
    """One group's occurrences and all three modes, nothing discarded."""
    modes = group['modes']
    missing = [name for name in MODES if name not in modes]
    if missing:
        raise ValueError('group '+str(group.get('group'))+' is missing modes '+repr(missing))
    return dict(group=_count(group['group'], 'group'),
        occurrences=_count(group['occurrences'], 'occurrences'),
        modes={name: _mode(modes[name]) for name in MODES})


def prediction_matches_training_moment(record, *, tolerance=1e-9):
    """Every scored prediction equals the root of its own training moment.

    This is an ARITHMETIC CONSISTENCY check between two recorded fields. It
    does not prove that the prediction was computed without the held-out
    anchors, only that it agrees with the training moment the producer stored
    beside it, and it says nothing at all about a threshold chosen later.
    """
    for entry in record['modes'].values():
        if entry['status'] != SCORED:
            continue
        moment = entry['training_second_moment']
        if len(moment) != 3:
            return False
        for predicted, value in zip(entry['predicted_channels'], moment):
            if abs(predicted-math.sqrt(value)) > tolerance*max(1., predicted):
                return False
    return True


def coincident_prediction(record, mode):
    """Diagnostic class where a control looks like the paired model, or is absent.

    This is NOT a finding of structural stencil identity, and nothing is
    excluded from a separation statistic on the strength of it. Distinct
    stencils can carry exactly the same covariance, so equal predicted
    channels prove nothing about the terms; two `insufficient` sides are
    unavailable rather than identical; and an observed zero contrast is not a
    structural zero. Establishing real equivalence needs matching normalized
    stencil terms from authenticated geometry, which this module does not read.

    Returns the class name, or None when the control's prediction differs.
    """
    paired, other = record['modes']['paired'], record['modes'][mode]
    if paired['status'] == INSUFFICIENT and other['status'] == INSUFFICIENT:
        return 'both_unavailable'
    if paired['status'] == EXACT and other['status'] == EXACT:
        return 'both_observed_exact'
    if paired['status'] != other['status']:
        return None
    if paired['status'] == SCORED and paired['predicted_channels'] == other['predicted_channels']:
        return 'equal_predicted_channels'
    return None


def split_selection(records):
    """Selection and held-out halves, by a rule that reads no measured value.

    Group index parity within the case. The protocol fixes this in advance so
    the split cannot be chosen after seeing which half behaves better.
    """
    selection = [record for record in records if record['group'] % 2 == 0]
    held_out = [record for record in records if record['group'] % 2 == 1]
    return selection, held_out


def realized_tail(records, threshold, *, by='paired', report=None):
    """What `by` admits at a threshold, measured on `report`'s own anchors.

    `report` defaults to `by`, which is the correction: a control is measured
    where it was scored, never on the paired mode's larger anchor set.
    """
    threshold = _finite(threshold, 'threshold')
    report = by if report is None else report
    groups = occurrences = samples = bad = 0
    maximum = realized = 0.
    for record in records:
        chooser, measured = record['modes'][by], record['modes'][report]
        if chooser['status'] == INSUFFICIENT or measured['status'] == INSUFFICIENT:
            continue
        if chooser['predicted'] > threshold:
            continue
        groups += 1
        occurrences += record['occurrences']
        samples += measured['samples']
        bad += measured['bad']
        maximum = max(maximum, measured['maximum'])
        realized = max(realized, measured['realized'])
    return dict(groups=groups, occurrences=occurrences, samples=samples, bad=bad,
        maximum=maximum, worst_realized_rmse=realized, headroom=GATE-maximum)


def headroom_threshold(records, grid, headroom):
    """Largest grid threshold keeping `headroom` codes below the gate.

    Selection only. The value it returns is reported on the other half of the
    split, and it is not revised afterwards whatever that half shows.
    """
    headroom = _finite(headroom, 'headroom')
    eligible = []
    for threshold in grid:
        threshold = _finite(threshold, 'threshold')
        tail = realized_tail(records, threshold)
        if not tail['groups'] or tail['bad']:
            continue
        if tail['maximum'] > GATE-headroom:
            continue
        eligible.append((threshold, tail))
    if not eligible:
        return None
    # The grid is not required to be sorted, so take the largest eligible
    # threshold rather than whichever happened to come last.
    threshold, tail = max(eligible, key=lambda item: item[0])
    return dict(threshold=threshold, required_headroom=headroom, selection=tail,
        eligible_thresholds=len(eligible))


def ineligible(records):
    """Occurrence mass v3 declared ineligible, kept rather than dropped."""
    result = {mode: dict(groups=0, occurrences=0) for mode in MODES}
    for record in records:
        for mode in MODES:
            if record['modes'][mode]['status'] == INSUFFICIENT:
                result[mode]['groups'] += 1
                result[mode]['occurrences'] += record['occurrences']
    return result


def separation(records, mode):
    """How far a control's prediction sits from the truth it is judged against.

    A ratio needs a positive prediction, so zero-prediction groups cannot enter
    the ratio statistic. They are the sharpest cases there are, though: a
    control predicting zero against a matched target that actually carries
    error is maximally wrong. They are therefore counted and massed in their
    own classes rather than dropped, and the ratio subset is reported as a
    subset rather than as the whole accounting.
    """
    ratios, weights = [], []
    scored_groups = scored_occurrences = 0
    classes, zero = Counter(), dict(zero_prediction_zero_target=dict(groups=0, occurrences=0),
        zero_prediction_nonzero_target=dict(groups=0, occurrences=0, bad=0, maximum=0.))
    for record in records:
        label = coincident_prediction(record, mode)
        if label:
            classes[label] += 1
        entry = record['modes'][mode]
        if entry['status'] != SCORED:
            continue
        scored_groups += 1
        scored_occurrences += record['occurrences']
        if entry['predicted'] <= 0:
            nonzero = entry['realized'] > 0 or entry['maximum'] > 0 or entry['bad'] > 0
            into = zero['zero_prediction_nonzero_target' if nonzero else 'zero_prediction_zero_target']
            into['groups'] += 1
            into['occurrences'] += record['occurrences']
            if nonzero:
                into['bad'] += entry['bad']
                into['maximum'] = max(into['maximum'], entry['maximum'])
            continue
        ratios.append(entry['realized']/entry['predicted'])
        weights.append(record['occurrences'])
    # `groups` and `occurrences` cover every scored group, including the
    # zero-prediction ones a ratio cannot express; the ratio statistics below
    # are explicitly a subset of that accounting, never a replacement for it.
    result = dict(groups=scored_groups, occurrences=scored_occurrences,
        ratio_groups=len(ratios), coincident_classes=dict(classes), **zero)
    if not ratios:
        return result
    total = sum(weights)
    result.update(ratio_occurrences=total, worst=max(ratios), best=min(ratios),
        mean=sum(ratio*weight for ratio, weight in zip(ratios, weights))/total)
    return result


def totals(records):
    """Group and occurrence mass by status, for every mode."""
    result = dict(groups=len(records), occurrences=sum(record['occurrences'] for record in records))
    for mode in MODES:
        into = {status: dict(groups=0, occurrences=0) for status in STATUSES}
        exact_target = dict(groups=0, samples=0, bad=0)
        for record in records:
            entry = record['modes'][mode]
            into[entry['status']]['groups'] += 1
            into[entry['status']]['occurrences'] += record['occurrences']
            if entry['status'] == EXACT and entry['has_primary_target']:
                exact_target['groups'] += 1
                exact_target['samples'] += entry['samples']
                exact_target['bad'] += entry['bad']
        into['exact_primary_target'] = exact_target
        result[mode] = into
    return result


STATUS_CODES = {SCORED: 0, EXACT: 1, INSUFFICIENT: 2}
CODE_STATUS = {value: key for key, value in STATUS_CODES.items()}


class GroupColumns:
    """The same per-group numbers in flat arrays instead of one dict each.

    Measured on the real pack, dict records cost about 2.4 KiB per group and
    740 MB over 299,192 of them, which is not a reasonable footprint beside
    the runs this has to share a machine with. The dict functions above stay
    the reference implementation and the column functions below are checked
    against them for exact agreement, so there is one behaviour and two
    representations rather than two behaviours.
    """

    # Counts are exact integers and the primary-target flag is stored, not
    # inferred. Storing a count as a double rounds at 2**53+1, and inferring
    # the flag from a positive sample count loses an exact record whose
    # primary target has zero samples. Neither is reachable from valid V3
    # evidence, but an equivalence claim that holds only for valid input is a
    # claim about the input, so the representation carries the domain instead.
    REAL = ('predicted', 'realized', 'maximum')
    EXACT = ('samples', 'bad', 'status', 'has_primary_target')
    FIELDS = REAL+EXACT

    def __init__(self):
        self.group = array.array('q')
        self.occurrences = array.array('q')
        self.columns = {mode: dict(
            **{field: array.array('d') for field in self.REAL},
            **{field: array.array('q') for field in self.EXACT}) for mode in MODES}

    def __len__(self):
        return len(self.group)

    def add(self, record):
        self.group.append(record['group'])
        self.occurrences.append(record['occurrences'])
        for mode in MODES:
            entry, column = record['modes'][mode], self.columns[mode]
            column['status'].append(int(STATUS_CODES[entry['status']]))
            column['has_primary_target'].append(int(bool(entry.get('has_primary_target', False))))
            for field in self.REAL:
                column[field].append(float(entry.get(field, 0.)))
            for field in ('samples', 'bad'):
                value = entry.get(field, 0)
                if isinstance(value, bool) or not isinstance(value, int):
                    raise ValueError(field+' must be an exact integer to be stored')
                column[field].append(value)

    def extend(self, other):
        self.group.extend(other.group)
        self.occurrences.extend(other.occurrences)
        for mode in MODES:
            for field in self.FIELDS:
                self.columns[mode][field].extend(other.columns[mode][field])

    def parity(self, remainder):
        """Indices whose group number has the given parity, the fixed split."""
        return [index for index in range(len(self.group)) if self.group[index] % 2 == remainder]


def column_tail(store, threshold, *, by='paired', report=None, indices=None):
    """`realized_tail` over a GroupColumns, with the same semantics."""
    threshold = _finite(threshold, 'threshold')
    report = by if report is None else report
    chooser, measured = store.columns[by], store.columns[report]
    groups = occurrences = samples = bad = 0
    maximum = realized = 0.
    for index in (range(len(store)) if indices is None else indices):
        if (chooser['status'][index] == STATUS_CODES[INSUFFICIENT]
                or measured['status'][index] == STATUS_CODES[INSUFFICIENT]):
            continue
        if chooser['predicted'][index] > threshold:
            continue
        groups += 1
        occurrences += store.occurrences[index]
        samples += int(measured['samples'][index])
        bad += int(measured['bad'][index])
        maximum = max(maximum, measured['maximum'][index])
        realized = max(realized, measured['realized'][index])
    return dict(groups=groups, occurrences=occurrences, samples=samples, bad=bad,
        maximum=maximum, worst_realized_rmse=realized, headroom=GATE-maximum)


def column_headroom_threshold(store, grid, headroom, *, indices=None):
    """`headroom_threshold` over a GroupColumns, with the same semantics."""
    headroom = _finite(headroom, 'headroom')
    eligible = []
    for threshold in grid:
        threshold = _finite(threshold, 'threshold')
        tail = column_tail(store, threshold, indices=indices)
        if not tail['groups'] or tail['bad'] or tail['maximum'] > GATE-headroom:
            continue
        eligible.append((threshold, tail))
    if not eligible:
        return None
    threshold, tail = max(eligible, key=lambda item: item[0])
    return dict(threshold=threshold, required_headroom=headroom, selection=tail,
        eligible_thresholds=len(eligible))


def column_totals(store):
    """Group and occurrence mass by status, for every mode."""
    result = dict(groups=len(store), occurrences=sum(store.occurrences))
    for mode in MODES:
        column = store.columns[mode]
        into = {status: dict(groups=0, occurrences=0) for status in STATUSES}
        exact_target = dict(groups=0, samples=0, bad=0)
        for index in range(len(store)):
            status = CODE_STATUS[column['status'][index]]
            into[status]['groups'] += 1
            into[status]['occurrences'] += store.occurrences[index]
            if status == EXACT and column['has_primary_target'][index]:
                exact_target['groups'] += 1
                exact_target['samples'] += int(column['samples'][index])
                exact_target['bad'] += int(column['bad'][index])
        into['exact_primary_target'] = exact_target
        result[mode] = into
    return result
