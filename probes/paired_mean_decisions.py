"""Freeze per-output grain decisions from authenticated source calibration rows."""
from collections import Counter
from copy import deepcopy
import math

from cadence.fable_grain_calibration import EXACT, INSUFFICIENT, SCORED


def freeze_decisions(population, records, *, threshold, clean_confirmed):
    """Select empirical groups only, without any native image or error input.

    The outer loader must pin the completed calibration and supply its chosen
    threshold and normalized score rows, not retune a value after native output.
    Full source/background/operator and pixel membership is a separate join.
    Original identities are already handled by V26, not re-admitted here.
    """
    # A streaming score producer must not be able to reassign its own keys by
    # temporarily mutating the caller's population while yielding rows.
    population = deepcopy(population)
    if (type(clean_confirmed) is not bool or type(threshold) not in (int, float)
            or not math.isfinite(threshold) or not 0 < threshold < 4
            or population['status'] != 'all_patterns_and_anchor_geometry_frozen'
            or [row['output_index'] for row in population['frames']] != list(range(121))):
        raise ValueError('fixed finite threshold, clean contract and complete source population required')
    groups = population['groups']
    decisions, frame_counts = {i: set() for i in range(121)}, {i: Counter() for i in range(121)}
    classes, statuses, seen, count = Counter(), Counter(), set(), 0
    for index, record in enumerate(records):
        if index >= len(groups) or type(record['group']) is not int or record['group'] != index:
            raise ValueError('complete ordered score-to-population group binding required')
        row = groups[index]
        output = row['output_index']
        mass = row['occurrences']
        if (type(output) is not int or not 0 <= output < 121
                or type(mass) is not int or mass < 1
                or type(record['occurrences']) is not int or record['occurrences'] != mass
                or type(row['source_id']) is not int or row['source_id'] != output*24//60
                or row['drawing_id'] not in ('a', 'b')
                or len(row['bits']) != 2 or len(row['exterior']) != 2
                or any(type(value) is not int or not 0 <= value < (1 << 49) for value in row['bits'])
                or any(type(value) is not bool for value in row['exterior'])
                or any((bits != 0 if exterior else bits == 0)
                    for bits, exterior in zip(row['bits'], row['exterior'], strict=True))
                or any(len(row[name]) != 2 or any(type(value) is not int for value in row[name])
                    for name in ('query', 'held'))):
            raise ValueError('exact frame, artwork, mass and source-bit context key required')
        key = (*row['bits'], *row['exterior'])
        if (output, key) in seen:
            raise ValueError('duplicate per-frame population context key')
        seen.add((output, key))
        mode = record['modes']['paired']
        status = mode['status']
        if status not in (SCORED, EXACT, INSUFFICIENT):
            raise ValueError('recognized paired source-calibration status required')
        statuses[status] += mass
        if status == SCORED:
            channels = mode['predicted_channels']
            if (len(channels) != 3 or any(type(value) not in (int, float)
                    or not math.isfinite(value) or value < 0 for value in channels)
                    or type(mode['predicted']) not in (int, float)
                    or mode['predicted'] != max(channels)):
                raise ValueError('finite training RMS channels and matching maximum required')
        if clean_confirmed:
            reason = 'clean_unchanged'
        elif output % 5 == 0:
            reason = 'original_unchanged'
        elif status == EXACT:
            reason = 'identity_handled_by_v26'
        elif status == INSUFFICIENT:
            reason = 'insufficient_source_anchors'
        elif mode['predicted'] > threshold:
            reason = 'above_frozen_threshold'
        else:
            reason = 'selected_empirical_group'
            decisions[output].add(key)
        classes[reason] += mass
        frame_counts[output][reason] += mass
        count += 1
    if count != len(groups) or sum(classes.values()) != population['totals']['eligible']:
        raise ValueError('all source groups and their complete occurrence mass required')
    return {index: frozenset(keys) for index, keys in decisions.items()}, dict(
        threshold=float(threshold), clean_confirmed=clean_confirmed, source_groups=count,
        source_population_occurrences=sum(classes.values()),
        source_status_occurrences=dict(statuses), decision_occurrences=dict(classes),
        frames=[dict(output_index=index, admitted_groups=len(decisions[index]),
            decision_occurrences=dict(frame_counts[index])) for index in range(121)],
        selection_uses_native_error=False, pixel_membership_join_required=True,
        nonempirical_identities_left_to_v26=True)
