"""Exact checks of a two-point loss bound. No external data or packages."""
from fractions import Fraction as Q
from itertools import product


def moments(gaps, p, eps):
    """Enumerate contexts and ordered actions using the centered score update."""
    mean = second = gradient = Q(0)
    for rho, sign, prob, gap in zip((Q(2, 5), Q(3, 5)), (1, -1), (p, 1-p), gaps):
        for i, j in product((0, 1), repeat=2):
            mass = rho * prob**(i+j) * (1-prob)**(2-i-j)
            r, s = i*gap, j*gap
            center = (r+s)/2
            sd = abs(r-s)/2
            scores = (sign*(i-prob), sign*(j-prob))
            z = ((r-center)*scores[0] + (s-center)*scores[1]) / (2*(sd+eps))
            mean += mass*z
            second += mass*z*z
            gradient += mass*(r*scores[0] + s*scores[1])/2
    return mean, second, gradient


def reward(gaps, p):
    return (2*gaps[0]*p + 3*gaps[1]*(1-p))/5


def check(eps):
    minus = (Q(1, 4), Q(1, 4))
    plus = ((1+10*eps)/(1+16*eps), Q(1, 2))
    assert all(0 < gap <= 1 for gap in minus + plus)
    a = reward(minus, 0) - reward(minus, 1)
    b = reward(plus, 1) - reward(plus, 0)
    assert a == Q(1, 20) and b == (1-8*eps)/(10*(1+16*eps)) > 0
    target = (1-8*eps)/30
    equalizer = b/(a+b)
    for p in (Q(1, 1000), Q(1, 5), Q(1, 2), Q(9, 10), Q(999, 1000), equalizer):
        f = p*(1-p)
        fm, sm, gm = moments(minus, p, eps)
        fp, sp, gp = moments(plus, p, eps)
        assert fm == fp == -f/(5*(1+8*eps))
        assert gm == -a*f < 0 < gp == b*f
        assert sm != sp
        losses = reward(minus, 0)-reward(minus, p), reward(plus, 1)-reward(plus, p)
        assert max(losses) >= target
        if p == equalizer:
            assert losses == (target, target)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O so that checks are enabled.")
    offsets = [Q(i, 1000) for i in range(1, 125)] + [Q(1, 10**12), Q(1, 8)-Q(1, 10**12)]
    for eps in offsets:
        check(eps)
    for eps in (Q(1, 8), Q(1, 4)):
        plus = ((1+10*eps)/(1+16*eps), Q(1, 2))
        slope = reward(plus, 1)-reward(plus, 0)
        assert (slope == 0 if eps == Q(1, 8) else slope < 0)
    print(f"Bounded risk: {len(offsets)} offsets, 6 policy evaluations each, 2 boundary checks passed.")
