"""Fix an admission threshold on the moving-context mean estimator.

The moving-context validation run scores, per context group and per model, a
paired contrast at certified held-out exterior anchors. Each scored group
carries what its training covariance PREDICTED the contrast RMS would be and
what the held-out anchors actually REALIZED. This module turns those two
numbers into a decision.

The rule is a Gaussian union bound, applied before any output is scored: a
group is admitted only when its predicted RMS is small enough that, over every
admitted occurrence and all three channels, the chance of any single one
exceeding the auditor's 4-code gate stays under a stated total budget. The
predicted RMS is inflated first by a calibration factor measured on the wrong
side of the same data, so a model that underpredicts its own spread cannot buy
admission with its optimism.

Nothing here reads target artwork, error maps or fitted coefficients, and
nothing here renders. It reads one completed validation report per case.

Public surface:
- stream_groups(path): iterate a validation report's `scores` array without
  holding the file in memory. Refuses a truncated or malformed array.
- summarize_group(group): the compact per-mode record the sweep consumes.
- union_bound_sigma(tests, budget): the largest RMS whose Gaussian two-sided
  tail past 4 codes, over `tests` independent chances, stays under `budget`.
- rule_of_three(samples, confidence): the measured alternative to that tail,
  for use where the held-out set outnumbers the population being admitted.
- calibration(records, mode): realized over predicted RMS for one model, which
  must be near one for the true lag set and far above one for a wrong one.
- sweep(records, thresholds): admitted groups, occurrences and realized tails
  at each candidate threshold, for every model.
- GroupStore: the same numbers held in flat arrays, with store_calibration,
  store_totals, store_sweep and admitted_tail over it, for whole-pack runs
  where one dict per group would not fit beside the other jobs.
"""
import array
import json
import math


GATE = 4.0
BUFFER = 1 << 20
MODES = ('paired', 'fixed_screen', 'wrong_held_offset')
EXACT = 'exact_algebraic_cancellation'
SCORED = 'empirically_scored'


def stream_groups(path):
    """Yield each object of a validation report's `scores` array in order.

    The reports reach a gigabyte, so the array is decoded one element at a
    time against a sliding buffer. A truncated array raises rather than
    ending quietly, because a short read here would silently shrink every
    count the sweep reports.
    """
    decoder = json.JSONDecoder()
    with open(path, encoding='utf-8') as stream:
        buffer, done = '', False

        def refill():
            nonlocal buffer, done
            block = stream.read(BUFFER)
            if block:
                buffer += block
            else:
                done = True
            return block

        while '"scores"' not in buffer:
            if not refill():
                raise ValueError('no scores array in '+str(path))
        start = buffer.index('"scores"')+len('"scores"')
        while ':' not in buffer[start:]:
            if not refill():
                raise ValueError('truncated before the scores array in '+str(path))
        start = buffer.index(':', start)+1
        while True:
            head = buffer[start:].lstrip()
            if head:
                break
            if not refill():
                raise ValueError('truncated before the scores array in '+str(path))
        if not buffer[start:].lstrip().startswith('['):
            raise ValueError('scores is not an array in '+str(path))
        buffer = buffer[buffer.index('[', start)+1:]
        while True:
            buffer = buffer.lstrip()
            while not buffer:
                if not refill():
                    raise ValueError('unterminated scores array in '+str(path))
                buffer = buffer.lstrip()
            if buffer[0] == ']':
                return
            if buffer[0] == ',':
                buffer = buffer[1:]
                continue
            while True:
                try:
                    value, end = decoder.raw_decode(buffer)
                except ValueError:
                    if done:
                        raise ValueError('unterminated scores array in '+str(path))
                    refill()
                    continue
                break
            buffer = buffer[end:]
            yield value


def _mode(entry):
    status = entry['status']
    if status == EXACT:
        return dict(status=EXACT)
    if status != SCORED:
        raise ValueError('unknown score status '+repr(status))
    predicted = [float(value) for value in entry['predicted_rmse']]
    realized = [float(value) for value in entry['validation_rmse']]
    training = entry.get('training_model') or {}
    return dict(status=SCORED, predicted=max(predicted), realized=max(realized),
        predicted_channels=predicted, realized_channels=realized,
        samples=int(entry['samples']), training_samples=int(entry['training_samples']),
        maximum=float(entry['maximum_absolute_error']), bad=int(entry['bad_over_four']),
        training_second_moment=[float(value) for value in training.get('second_moment', ())],
        training_model_samples=int(training.get('samples', 0)))


def prediction_is_training_only(record, *, tolerance=1e-9):
    """Whether each model's predicted RMS is its TRAINING second moment.

    The admission rule is only out of sample if the number it reads was fixed
    before the held-out anchors were touched. That holds exactly when the
    predicted RMS per channel is the root of the training second moment, so
    this recomputes it rather than trusting the field's name.
    """
    for entry in record['modes'].values():
        if entry['status'] != SCORED:
            continue
        moment = entry['training_second_moment']
        if len(moment) != len(entry['predicted_channels']):
            return False
        for predicted, value in zip(entry['predicted_channels'], moment):
            if abs(predicted-math.sqrt(value)) > tolerance*max(1., predicted):
                return False
    return True


def summarize_group(group):
    """One group's occurrence count and its three models, compactly."""
    modes = group['modes']
    missing = [name for name in MODES if name not in modes]
    if missing:
        raise ValueError('group '+str(group.get('group'))+' is missing modes '+repr(missing))
    return dict(group=int(group['group']), occurrences=int(group['occurrences']),
        modes={name: _mode(modes[name]) for name in MODES})


def union_bound_sigma(tests, budget):
    """Largest RMS whose total two-sided tail past the gate stays in budget.

    `tests` counts every chance of a failure, so occurrences times channels.
    Solves erfc(GATE/(sigma*sqrt2)) * tests = budget for sigma by bisection;
    the tail is monotone in sigma, so the bracket is safe.
    """
    if tests <= 0:
        raise ValueError('tests must be positive')
    if not 0 < budget < tests:
        raise ValueError('budget must lie in (0, tests)')

    def tail(sigma):
        return math.erfc(GATE/(sigma*math.sqrt(2.)))*tests

    low, high = 1e-6, GATE
    if tail(low) > budget:
        return 0.
    for _ in range(200):
        middle = (low+high)/2.
        if tail(middle) > budget:
            high = middle
        else:
            low = middle
    return low


def rule_of_three(samples, confidence=.95):
    """Upper bound on an event rate after seeing the event zero times.

    With no exceedance in `samples` held-out draws, the one-sided bound at
    `confidence` is -ln(1-confidence)/samples, the rule of three at 95 per
    cent. This is the honest alternative to a Gaussian tail wherever the
    validation set is itself larger than the population being admitted.
    """
    if samples <= 0:
        raise ValueError('samples must be positive')
    if not 0 < confidence < 1:
        raise ValueError('confidence must lie in (0, 1)')
    return -math.log(1.-confidence)/samples


def calibration(records, mode):
    """Realized over predicted RMS for one model, across scored groups.

    A model that describes the contrast it was fitted for lands near one. A
    model at the wrong lag set predicts a spread it does not have, so its
    ratio runs high, and that separation is the evidence the admission rule
    rests on.
    """
    ratios, weights = [], []
    for record in records:
        entry = record['modes'][mode]
        if entry['status'] != SCORED or entry['predicted'] <= 0:
            continue
        ratios.append(entry['realized']/entry['predicted'])
        weights.append(record['occurrences'])
    if not ratios:
        return dict(groups=0)
    order = sorted(range(len(ratios)), key=lambda index: ratios[index])
    total = sum(weights)
    running, quantiles = 0, {}
    for fraction in (.5, .99, 1.):
        target = fraction*total
        for index in order:
            running += weights[index]
            if running >= target:
                quantiles[fraction] = ratios[index]
                break
        running = 0
    return dict(groups=len(ratios), occurrences=total, worst=max(ratios),
        median=quantiles.get(.5), p99=quantiles.get(.99),
        mean=sum(ratio*weight for ratio, weight in zip(ratios, weights))/total)


def sweep(records, thresholds):
    """Admitted counts and realized tails at each candidate threshold.

    Admission always reads the paired model's predicted RMS; the control
    models are reported over the same admitted groups so a threshold that
    looks safe on the true lag set can be checked against what the wrong ones
    would have claimed there.
    """
    rows = []
    for threshold in thresholds:
        row = dict(threshold=threshold, groups=0, occurrences=0)
        for mode in MODES:
            row[mode] = dict(samples=0, bad=0, maximum=0., worst_ratio=0., worst_predicted=0.)
        for record in records:
            entry = record['modes']['paired']
            if entry['status'] != SCORED or entry['predicted'] > threshold:
                continue
            row['groups'] += 1
            row['occurrences'] += record['occurrences']
            for mode in MODES:
                other = record['modes'][mode]
                if other['status'] != SCORED:
                    continue
                into = row[mode]
                into['samples'] += other['samples']
                into['bad'] += other['bad']
                into['maximum'] = max(into['maximum'], other['maximum'])
                into['worst_predicted'] = max(into['worst_predicted'], other['predicted'])
                if other['predicted'] > 0:
                    into['worst_ratio'] = max(into['worst_ratio'], other['realized']/other['predicted'])
        rows.append(row)
    return rows


def totals(records):
    """Whole-case counts, split by whether a group needed an empirical score."""
    result = dict(groups=0, occurrences=0)
    for mode in MODES:
        result[mode] = dict(exact_groups=0, exact_occurrences=0, scored_groups=0,
            scored_occurrences=0, samples=0, bad=0, maximum=0.)
    for record in records:
        result['groups'] += 1
        result['occurrences'] += record['occurrences']
        for mode in MODES:
            entry, into = record['modes'][mode], result[mode]
            if entry['status'] == EXACT:
                into['exact_groups'] += 1
                into['exact_occurrences'] += record['occurrences']
                continue
            into['scored_groups'] += 1
            into['scored_occurrences'] += record['occurrences']
            into['samples'] += entry['samples']
            into['bad'] += entry['bad']
            into['maximum'] = max(into['maximum'], entry['maximum'])
    return result


class GroupStore:
    """Every scored group's numbers, in flat arrays rather than objects.

    A case report holds up to two hundred thousand groups and the pack holds
    six of them, so retaining a dict per group costs hundreds of megabytes
    beside the jobs this has to share a machine with. Each field is one
    `array.array`, which keeps the whole pack near fifty.
    """

    FIELDS = ('predicted', 'realized', 'samples', 'bad', 'maximum', 'scored')

    def __init__(self):
        self.occurrences = array.array('q')
        self.columns = {mode: {field: array.array('d') for field in self.FIELDS} for mode in MODES}

    def __len__(self):
        return len(self.occurrences)

    def add(self, record):
        self.occurrences.append(record['occurrences'])
        for mode in MODES:
            entry, column = record['modes'][mode], self.columns[mode]
            scored = entry['status'] == SCORED
            column['scored'].append(1. if scored else 0.)
            for field in ('predicted', 'realized', 'samples', 'bad', 'maximum'):
                column[field].append(float(entry[field]) if scored else 0.)

    def extend(self, other):
        self.occurrences.extend(other.occurrences)
        for mode in MODES:
            for field in self.FIELDS:
                self.columns[mode][field].extend(other.columns[mode][field])

    def rows(self, mode):
        """Zip of (occurrences, predicted, realized, samples, bad, maximum) for scored groups."""
        column = self.columns[mode]
        return ((self.occurrences[index], column['predicted'][index], column['realized'][index],
            column['samples'][index], column['bad'][index], column['maximum'][index])
            for index in range(len(self.occurrences)) if column['scored'][index])

    def scored(self, mode, index):
        return self.columns[mode]['scored'][index] != 0.


def store_calibration(store, mode):
    """Realized over predicted RMS for one model, across scored groups."""
    ratios, weights = [], []
    for occurrences, predicted, realized, _samples, _bad, _maximum in store.rows(mode):
        if predicted <= 0:
            continue
        ratios.append(realized/predicted)
        weights.append(occurrences)
    if not ratios:
        return dict(groups=0)
    order = sorted(range(len(ratios)), key=lambda index: ratios[index])
    total = sum(weights)
    quantiles = {}
    for fraction in (.5, .99):
        target, running = fraction*total, 0
        for index in order:
            running += weights[index]
            if running >= target:
                quantiles[fraction] = ratios[index]
                break
    return dict(groups=len(ratios), occurrences=total, worst=max(ratios),
        median=quantiles.get(.5), p99=quantiles.get(.99),
        mean=sum(ratio*weight for ratio, weight in zip(ratios, weights))/total)


def store_totals(store):
    """Whole-case counts, split by whether a group needed an empirical score."""
    result = dict(groups=len(store), occurrences=sum(store.occurrences))
    for mode in MODES:
        column = store.columns[mode]
        into = dict(exact_groups=0, exact_occurrences=0, scored_groups=0, scored_occurrences=0,
            samples=0, bad=0, maximum=0.)
        for index, occurrences in enumerate(store.occurrences):
            if column['scored'][index] == 0.:
                into['exact_groups'] += 1
                into['exact_occurrences'] += occurrences
                continue
            into['scored_groups'] += 1
            into['scored_occurrences'] += occurrences
            into['samples'] += int(column['samples'][index])
            into['bad'] += int(column['bad'][index])
            into['maximum'] = max(into['maximum'], column['maximum'][index])
        result[mode] = into
    return result


def admitted_tail(store, threshold, *, by='paired', report='paired'):
    """Realized tail of `report` over the groups `by` admits at a threshold.

    Passing a control model as `by` answers the question the whole rule rests
    on: what would have been rendered had the wrong lag set chosen the groups.
    """
    chooser, measured = store.columns[by], store.columns[report]
    groups = occurrences = samples = bad = 0
    maximum = realized = 0.
    for index, count in enumerate(store.occurrences):
        if chooser['scored'][index] == 0. or chooser['predicted'][index] > threshold:
            continue
        if measured['scored'][index] == 0.:
            continue
        groups += 1
        occurrences += count
        samples += int(measured['samples'][index])
        bad += int(measured['bad'][index])
        maximum = max(maximum, measured['maximum'][index])
        realized = max(realized, measured['realized'][index])
    return dict(groups=groups, occurrences=occurrences, samples=samples, bad=bad,
        maximum=maximum, worst_realized_rmse=realized)


def store_sweep(store, thresholds):
    """Admitted counts and realized tails at each candidate threshold."""
    rows = []
    for threshold in thresholds:
        row = dict(threshold=threshold)
        admitted = admitted_tail(store, threshold)
        row.update(groups=admitted['groups'], occurrences=admitted['occurrences'])
        for mode in MODES:
            row[mode] = admitted_tail(store, threshold, by='paired', report=mode)
        rows.append(row)
    return rows
