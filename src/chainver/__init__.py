"""Adaptive verdict table for chain checks.

The verification table is intentionally *bounded*: a single pooled
probability table over ``bins`` value buckets plus a fixed 9-byte header.
The serialized size is therefore ``9 + bins`` bytes, capped at 160 for
*any* number of samples.  That keeps cold-start loading cheap, keeps the
table cache-friendly, and makes the hot scoring path a pair of table
lookups plus an integer compare.

Modelling notes
---------------
``samples`` are draws of ``x`` (feature values in [0, 1]) and ``y`` (the
verdict).  All features are scored with the same monotone calibration
map: each value falls into a bucket and the bucket carries a calibrated
probability ``p(y=1 | bucket)``.  Bucket counts are pooled across
features, which is what keeps the table small on wide feature vectors and
lets a sparse bucket borrow statistics from every feature instead of only
its own.  Adjacent buckets are smoothed with the pool-adjacent-violators
algorithm so the table is monotone even when a bucket saw few samples;
the direction (increasing or decreasing) is chosen on the training data,
so a feature whose low end is the suspicious one is handled without
changing the layout.  The decision threshold maximises F1 on the training
scores, then snaps to the serialized grid so ``serialize`` ->
``deserialize`` is score-identical to the in-memory model.
"""

from __future__ import annotations

import math
import struct

_MAGIC = b"S19Z"
_MIN_BINS = 8
# Hard payload ceiling: 9-byte header + one byte per bucket must fit in
# 160 bytes, so the table can never exceed 151 buckets.
_MAX_BINS = 151
_DEFAULT_BINS = 96
_CUT_SCALE = 256.0
_CUT_LIMIT = 32767
_FLAG_DESCENDING = 0x01
_HEADER_SIZE = 9

# Probability floor/ceiling used when converting a bucket ratio to a
# log-odds contribution.  Keeps ``logit`` finite for saturated buckets.
_RATE_FLOOR = 0.004
_RATE_CEIL = 0.996


def _bucket(value, bins):
    """Map a feature value to a bucket index, clamping out-of-range input."""
    try:
        index = int(float(value) * bins)
    except (TypeError, ValueError, OverflowError):
        raise ValueError("feature value is not a finite number")
    if index < 0:
        return 0
    if index >= bins:
        return bins - 1
    return index


def _logit(rate):
    if rate < _RATE_FLOOR:
        rate = _RATE_FLOOR
    elif rate > _RATE_CEIL:
        rate = _RATE_CEIL
    return math.log(rate / (1.0 - rate))


def _select_bins(count, dim):
    """Pick a bucket count that is small enough to stay sparse-safe."""
    # Aim for roughly a dozen pooled observations per bucket; never shrink
    # below _MIN_BINS, never grow past _MAX_BINS (the payload ceiling).
    target = (count * dim) // 12
    if target < _MIN_BINS:
        return _MIN_BINS
    if target > _DEFAULT_BINS:
        return _DEFAULT_BINS
    return target


def _pooled_counts(samples, bins):
    """Accumulate per-bucket positive/negative counts pooled over features."""
    dim = len(samples[0]["x"])
    positives = [0] * bins
    negatives = [0] * bins
    for item in samples:
        features = item["x"]
        if len(features) != dim:
            raise ValueError("sample dimension mismatch")
        label = 1 if int(item["y"]) else 0
        target = positives if label else negatives
        for value in features:
            target[_bucket(value, bins)] += 1
    return positives, negatives, dim


def _monotone_rates(positives, negatives, bins, alpha=1.0, ascending=True):
    """Return monotone bucket probabilities with Laplace smoothing.

    Uses pool-adjacent-violators on the smoothed positive/negative counts.
    Merging adjacent blocks whenever the left rate violates the right rate
    yields the least-violating isotonic estimate; sparse buckets end up
    sharing their statistics with neighbours, which is exactly the
    regularisation we want on small sample counts.  ``ascending=False``
    fits a non-increasing map, covering features whose low end is the
    suspicious one.
    """
    # blocks: [start_bucket, end_bucket, positive_mass, negative_mass]
    blocks = []
    for index in range(bins):
        blocks.append([index, index,
                       positives[index] + alpha,
                       negatives[index] + alpha])
    cursor = 0
    while cursor < len(blocks) - 1:
        left = blocks[cursor]
        right = blocks[cursor + 1]
        # ascending: merge when left rate > right rate
        # descending: merge when left rate < right rate
        if ascending:
            violation = left[2] * right[3] > right[2] * left[3]
        else:
            violation = left[2] * right[3] < right[2] * left[3]
        if violation:
            left[1] = right[1]
            left[2] += right[2]
            left[3] += right[3]
            del blocks[cursor + 1]
            if cursor > 0:
                cursor -= 1
        else:
            cursor += 1

    rates = [0.0] * bins
    for start, end, positive_mass, negative_mass in blocks:
        rate = positive_mass / (positive_mass + negative_mass)
        for index in range(start, end + 1):
            rates[index] = rate
    return rates


def _quantize_rates(rates, ascending=True, levels=255):
    """Quantize monotone rates onto ``1..levels-1`` without breaking monotonicity."""
    table = []
    previous = None
    for rate in rates:
        value = int(round(levels * rate))
        if value < 1:
            value = 1
        elif value > levels - 1:
            value = levels - 1
        # Rounding can introduce tiny violations; enforce the direction.
        if previous is not None:
            if ascending:
                value = max(value, previous)
            else:
                value = min(value, previous)
        previous = value
        table.append(value)
    return table


def _score_from_table(table, bins, dim, features, logits):
    total = 0.0
    for value in features:
        total += logits[_bucket(value, bins)]
    return total / dim


def _f1(scores, labels, cut):
    tp = fp = 0
    positives = 0
    for score, label in zip(scores, labels):
        if label:
            positives += 1
        if score >= cut:
            if label:
                tp += 1
            else:
                fp += 1
    if tp == 0:
        return 0.0
    return 2.0 * tp / (2.0 * tp + fp + (positives - tp))


def _accuracy(scores, labels, cut):
    correct = 0
    for score, label in zip(scores, labels):
        predicted = score >= cut
        if predicted == bool(label):
            correct += 1
    return correct / float(len(scores)) if scores else 0.0


def _best_cut(scores, labels):
    """F1-optimal threshold over the observed score lattice.

    Candidates are each distinct score (a decision of ``>= score``) plus a
    threshold just below the smallest and just above the largest score, so
    "always accept" and "always reject" are both reachable.  Within a flat
    F1 plateau the threshold with the best training accuracy wins; remaining
    ties fall in the middle of the plateau, away from the edge where a tiny
    distribution shift would flip a large slice of traffic.
    """
    distinct = sorted(set(scores))
    if not distinct:
        return 0.0
    low = distinct[0] - 1.0
    high = distinct[-1] + 1.0
    candidates = [low] + distinct + [high]
    best_key = None
    best_cuts = []
    for cut in candidates:
        f1 = _f1(scores, labels, cut)
        accuracy = _accuracy(scores, labels, cut)
        key = (round(f1, 12), round(accuracy, 12))
        if best_key is None or key > best_key:
            best_key = key
            best_cuts = [cut]
        elif key == best_key:
            best_cuts.append(cut)
    return best_cuts[len(best_cuts) // 2]


def _snap_cut(cut):
    """Snap the threshold onto the serialized grid, keeping the better side."""
    raw = cut * _CUT_SCALE
    low = math.floor(raw)
    high = math.ceil(raw)
    candidates = {int(low), int(high)}
    candidates = sorted(
        value for value in candidates
        if -_CUT_LIMIT <= value <= _CUT_LIMIT
    )
    return candidates


def _fit_direction(samples, dim, bins):
    """Fit both monotone directions and keep whichever fits the data better."""
    positives, negatives, _ = _pooled_counts(samples, bins)
    labels = [1 if int(item["y"]) else 0 for item in samples]
    features = [[float(value) for value in item["x"]] for item in samples]
    best = None
    for ascending in (True, False):
        rates = _monotone_rates(positives, negatives, bins, ascending=ascending)
        table = _quantize_rates(rates, ascending=ascending)
        logits = [_logit(value / 255.0) for value in table]
        scores = [
            _score_from_table(table, bins, dim, row, logits) for row in features
        ]
        cut = _best_cut(scores, labels)
        grid = _snap_cut(cut)
        if grid:
            # Pick the grid point that preserves the most fit-data F1.
            best_grid = max(
                grid,
                key=lambda raw: (_f1(scores, labels, raw / _CUT_SCALE), -raw),
            )
            cut = best_grid / _CUT_SCALE
        quality = _f1(scores, labels, cut)
        candidate = {
            "table": table, "dim": dim, "bins": bins, "cut": cut,
            "descending": not ascending, "logits": logits,
        }
        if best is None or quality > best[0] + 1e-12:
            best = (quality, candidate)
    return best[1]


def fit(samples):
    """Fit a compact verdict model from labelled samples."""
    if not samples:
        raise ValueError("samples are required")
    dim = len(samples[0]["x"])
    if dim == 0:
        raise ValueError("samples must carry at least one feature")
    for item in samples:
        if len(item["x"]) != dim:
            raise ValueError("sample dimension mismatch")
    bins = _select_bins(len(samples), dim)
    return _fit_direction(samples, dim, bins)


def score(model, queries):
    """Return a 0/1 verdict for each query feature row."""
    table = model["table"]
    dim = model["dim"]
    bins = model["bins"]
    cut = model["cut"]
    logits = model.get("logits")
    if logits is None:
        logits = [_logit(value / 255.0) for value in table]
        model["logits"] = logits
    out = []
    for query in queries:
        if len(query) != dim:
            raise ValueError("query dimension mismatch")
        total = 0.0
        for value in query:
            total += logits[_bucket(value, bins)]
        out.append(1 if total / dim >= cut else 0)
    return out


def serialize(model):
    """Pack the model into ``9 + bins`` bytes (header plus one byte per bin)."""
    table = model["table"]
    dim = model["dim"]
    bins = model["bins"]
    if dim < 1 or dim > 255:
        raise ValueError("dim out of range")
    if bins < _MIN_BINS or bins > 255:
        raise ValueError("bins out of range")
    raw_cut = int(round(model["cut"] * _CUT_SCALE))
    if raw_cut < -_CUT_LIMIT or raw_cut > _CUT_LIMIT:
        raise ValueError("cut out of range")
    flags = _FLAG_DESCENDING if model.get("descending") else 0
    header = _MAGIC + struct.pack("<BBhB", dim, bins, raw_cut, flags)
    if len(table) != bins:
        raise ValueError("table shape mismatch")
    body = bytes(0 if value < 0 else (255 if value > 255 else value)
                 for value in table)
    return header + body


def deserialize(data):
    """Inverse of :func:`serialize`; rejects malformed payloads."""
    if len(data) < _HEADER_SIZE or data[:4] != _MAGIC:
        raise ValueError("bad payload header")
    dim, bins, raw_cut, flags = struct.unpack("<BBhB", data[4:9])
    if dim == 0 or bins < _MIN_BINS or bins > 255:
        raise ValueError("bad payload shape")
    if flags & ~_FLAG_DESCENDING:
        raise ValueError("bad payload flags")
    if len(data) != _HEADER_SIZE + bins:
        raise ValueError("bad payload length")
    table = list(data[_HEADER_SIZE:_HEADER_SIZE + bins])
    return {"table": table, "dim": dim, "bins": bins,
            "cut": raw_cut / _CUT_SCALE,
            "descending": bool(flags & _FLAG_DESCENDING)}
