"""Exact finite checks for the opposing-context field classification.

Run with Python's standard library. These checks supplement, not replace,
the proof and test only the stated unrestricted-positive-gap model.
"""
from fractions import Fraction as F


def sign(x):
    return (x > 0) - (x < 0)


count = 0
fibers = set()
for k in (F(i, 4) for i in range(1, 13)):
    for i in range(1, 20):
        for j in range(1, 20):
            u, t = F(i, 20), F(j, 20)
            lam = u - k * t
            h = u / (1 - u) - k * t / (1 - t)
            n = lam + (k - 1) * (lam * t + k * t * t)
            assert h == n / ((1 - u) * (1 - t))
            if k == 1:
                assert sign(h) == sign(lam)
            elif lam <= min(0, 1 - k):
                assert h < 0
            elif lam >= max(0, 1 - k):
                assert h > 0
            fibers.add((k, lam))
            count += 1

ambiguous = 0
for k, lam in fibers:
    if k == 1:
        continue
    lower, upper = max(F(0), -lam / k), min(F(1), (1 - lam) / k)

    def numerator(t):
        return lam + (k - 1) * (lam * t + k * t * t)

    assert numerator(lower) == lam
    end = ((lam + k - 1) / k if lam >= 1 - k
           else k * (lam + k - 1))
    assert numerator(upper) == end
    if min(0, 1 - k) < lam < max(0, 1 - k):
        # Approach both endpoints through actual legal positive-gap rewards.
        for power in range(2, 100):
            step = (upper - lower) / (2 ** power)
            left, right = lower + step, upper - step
            if numerator(left) * numerator(right) < 0:
                break
        else:
            raise AssertionError("No opposite-sign legal witnesses found")
        ambiguous += 1

# Both thresholds are included, and a zero field need not mean a zero target.
for k in (F(1, 2), F(3, 2), F(3)):
    for lam in (F(0), 1 - k):
        low, high = max(F(0), -lam / k), min(F(1), (1 - lam) / k)
        t = (low + high) / 2
        u = lam + k * t
        h = u / (1 - u) - k * t / (1 - t)
        expected = -1 if lam <= min(0, 1 - k) else 1
        assert sign(h) == expected
        if lam == 0:
            assert sign(h) == sign(k - 1)
assert F(3, 4) / (1 - F(3, 4)) - F(3, 2) == F(3, 2)
print(f"PASS: {count} exact identities; {len(fibers)} fibers; "
      f"{ambiguous} ambiguous fibers with legal opposing witnesses; "
      "threshold and zero-field checks.")
