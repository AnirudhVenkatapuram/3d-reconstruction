"""Draft arithmetic helpers only: no analysis release or paper decision.

These helpers operate on already computed, frozen simultaneous intervals.
They cannot authenticate inputs or decide an overall scientific claim.
"""
from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class IntervalEstimate:
    mean: float
    lower: float
    upper: float

    def __post_init__(self):
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not isfinite(v)
               for v in (self.mean, self.lower, self.upper)):
            raise ValueError('mean and interval endpoints must be finite numbers')
        if self.lower > self.mean or self.mean > self.upper:
            raise ValueError('interval must contain its estimate in endpoint order')


def _margin(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value) or value <= 0:
        raise ValueError('predeclared practical margin must be finite and positive')
    return float(value)


def directional_support(result, direction, margin=0.005):
    """Check zero exclusion and estimate reaching margin in fixed direction."""
    margin = _margin(margin)
    if not isinstance(result, IntervalEstimate):
        raise TypeError('result must be IntervalEstimate')
    if direction == 'negative':
        return result.upper < 0 and result.mean <= -margin
    if direction == 'positive':
        return result.lower > 0 and result.mean >= margin
    raise ValueError('direction must be prespecified as negative or positive')


def bounded_equivalence(result, margin=0.005):
    """Support bounded absence only if the whole interval is within bounds."""
    margin = _margin(margin)
    if not isinstance(result, IntervalEstimate):
        raise TypeError('result must be IntervalEstimate')
    return -margin < result.lower and result.upper < margin


def sign_reversal_supported(off, aligned, off_direction, aligned_direction, margin=0.005):
    """Check both effects separately; this does not establish an interaction."""
    if {off_direction, aligned_direction} != {'negative', 'positive'}:
        raise ValueError('reversal directions must be prespecified and opposite')
    return (directional_support(off, off_direction, margin) and
            directional_support(aligned, aligned_direction, margin))
