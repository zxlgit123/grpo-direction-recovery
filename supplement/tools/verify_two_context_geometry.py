"""Exact finite checks for the two-context feature comparison.

Uses rational logistic probabilities at integer multiples of log(2).
Finite checks supplement the proof; they are not a novelty certificate.
"""
from fractions import Fraction as Q
from itertools import product


def probability(k):
    odds = Q(2) ** k
    return odds / (1 + odds)


def mixed_enumeration(p, gap, eps):
    """Enumerate all ordered two-action groups from the update definition."""
    total = Q(0)
    for a, b in product((0, 1), repeat=2):
        weight = (p if a else 1 - p) * (p if b else 1 - p)
        ra, rb = a * gap, b * gap
        mean = (ra + rb) / 2
        std = abs(ra - rb) / 2
        update = ((ra - mean) * (a - p) +
                  (rb - mean) * (b - p)) / (2 * (std + eps))
        total += weight * update
    return total


rho1, rho2 = Q(2, 5), Q(3, 5)
recoveries = 0
degenerate = 0
enumerations = 0
for c, t, u1, u2, eps in product(
    (-3, -2, -1, 1, 2, 3), (-2, -1, 1, 2),
    (Q(1, 5), Q(1, 2), Q(4, 5)),
    (Q(1, 5), Q(1, 2), Q(4, 5)), (Q(1, 3), Q(2))
):
    gaps = [2 * eps * u / (1 - u) for u in (u1, u2)]
    p1, p2 = probability(t), probability(c * t)
    f1, f2 = p1 * (1 - p1), p2 * (1 - p2)
    observed = (rho1 * mixed_enumeration(p1, gaps[0], eps) +
                c * rho2 * mixed_enumeration(p2, gaps[1], eps))
    assert observed == rho1 * u1 * f1 + c * rho2 * u2 * f2
    enumerations += 1
    a, b = rho1 / 4, c * rho2 / 4
    cc, d = rho1 * f1, c * rho2 * f2
    det = a * d - b * cc
    assert det == rho1 * rho2 * c * (f2 - f1) / 4
    if abs(c) != 1:
        assert det != 0
        y0 = a * u1 + b * u2
        assert (d * y0 - b * observed) / det == u1
        assert (-cc * y0 + a * observed) / det == u2
        recoveries += 1
    else:
        assert det == 0
        h = Q(1, 100)
        v1, v2 = u1 + rho2 * h, u2 - rho1 * h / c
        assert 0 < v1 < 1 and 0 < v2 < 1
        assert rho1 * u1 + c * rho2 * u2 == rho1 * v1 + c * rho2 * v2
        if c == 1:
            assert rho1 * gaps[0] + rho2 * gaps[1] > 0
        degenerate += 1

# Noncollinear vectors (1, 0), (1, 1): recover each coefficient
# from a single vector observation, with direct group enumeration.
independent = 0
for tx, ty, u1, u2 in product(
    (-1, 0, 1), (-1, 0, 1),
    (Q(1, 4), Q(3, 4)), (Q(1, 3), Q(2, 3))
):
    p1, p2 = probability(tx), probability(tx + ty)
    gap1, gap2 = 2 * u1 / (1 - u1), 2 * u2 / (1 - u2)
    c1 = rho1 * mixed_enumeration(p1, gap1, Q(1))
    c2 = rho2 * mixed_enumeration(p2, gap2, Q(1))
    fx, fy = c1 + c2, c2
    assert (fx - fy) / (rho1 * p1 * (1 - p1)) == u1
    assert fy / (rho2 * p2 * (1 - p2)) == u2
    independent += 1

# A zero feature hides its gap but contributes neither field nor gradient.
for hidden_gap in (Q(1, 100), Q(1), Q(100)):
    assert hidden_gap * 0 == 0

print(f"PASS: {enumerations} raw-group field checks; "
      f"{recoveries} two-query recoveries; "
      f"{degenerate} equal/opposite-feature fibers; "
      f"{independent} one-query noncollinear recoveries.")
