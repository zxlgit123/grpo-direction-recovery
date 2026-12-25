"""Exact finite checks for two moments of an opposing-feature group update."""
from fractions import Fraction as Q
from itertools import product
from math import isqrt


def enumerate_group(p, rho, eps, gaps):
    # Project on b via <b,Z>/||b||^2. Directly enumerate both ordered draws.
    mean = second = absolute = gradient = Q(0)
    for mass, prob, sign, gap in zip((rho, 1-rho), (p, 1-p), (1, -1), gaps):
        for i, j in product((0, 1), repeat=2):
            weight = mass * prob**(i+j) * (1-prob)**(2-i-j)
            r, s = 3+i*gap, 3+j*gap
            avg = (r+s)/2
            z = sign*((r-avg)*(i-prob)+(s-avg)*(j-prob))/(abs(r-s)+2*eps)
            mean += weight*z
            second += weight*z*z
            absolute += weight*abs(z)
            gradient += weight*sign*r*(i-prob)
    return mean, second, absolute, gradient


def feasible(lam, m, k):
    lo, hi = max(Q(0), -lam/k), min(Q(1), (1-lam)/k)
    def value(t):
        return (lam+k*t)**2 + k*t*t
    return lo < hi and value(lo) < m < value(hi)


def recover(lam, m, k, eps):
    assert feasible(lam, m, k)
    square = ((1+k)*m-lam*lam)/k
    total = Q(isqrt(square.numerator), isqrt(square.denominator))
    assert total**2 == square
    u, v = (lam+k*total)/(1+k), (total-lam)/(1+k)
    assert 0 < u < 1 and 0 < v < 1
    return (2*eps*u/(1-u), 2*eps*v/(1-v)), lam+(k-1)*u*v


def check(p, rho, eps, gaps):
    mean, second, absolute, gradient = enumerate_group(p, rho, eps, gaps)
    scale, k = rho*p*(1-p), (1-rho)/rho
    lam, m = mean/scale, 2*second/scale
    pair, numerator = recover(lam, m, k, eps)
    assert pair == gaps
    assert (gradient > 0)-(gradient < 0) == (numerator > 0)-(numerator < 0)
    assert (absolute+mean)/(2*scale) == gaps[0]/(gaps[0]+2*eps)
    assert (absolute-mean)/(2*k*scale) == gaps[1]/(gaps[1]+2*eps)
    for t in (max(Q(0), -lam/k), min(Q(1), (1-lam)/k)):
        assert not feasible(lam, (lam+k*t)**2+k*t*t, k)
    return mean, second, gradient


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O.")
    small = Q(1, 10**12)
    ps = (small, Q(1, 5), Q(1, 2), 1-small)
    weights = (Q(1, 5), Q(2, 5), Q(1, 2), Q(4, 5))
    gaps = (small, Q(1, 4), Q(1), Q(10**6))
    count = 0
    for p, rho, eps, x, y in product(ps, weights, (small, Q(1, 8), Q(1)), gaps, gaps):
        check(p, rho, eps, (x, y))
        count += 1
    for p in ps:
        for eps in (small, Q(1, 16), Q(1, 8)-small):
            left = check(p, Q(2, 5), eps, (Q(1, 4), Q(1, 4)))
            right = check(p, Q(2, 5), eps, ((1+10*eps)/(1+16*eps), Q(1, 2)))
            assert left[0] == right[0] and left[1] < right[1] and left[2] < 0 < right[2]
            if p == Q(1, 2):
                v, w = 1/(1+8*eps), 1/(1+4*eps)
                assert right[1]-left[1] == Q(3, 80)*(w-v)*(5*w+3*v)
                assert left[2] == -Q(1, 80)
                if eps == Q(1, 16):
                    assert left[:2] == (-Q(1, 30), Q(1, 18))
                    assert right == (-Q(1, 30), Q(77, 900), Q(1, 160))
        for rho, pair, direction in ((Q(2, 5), (6, 2), 1), (Q(3, 5), (2, 6), -1),
                                     (Q(1, 2), (2, 2), 0)):
            mean, _, g = check(p, rho, Q(1), tuple(map(Q, pair)))
            assert mean == 0 and (g > 0)-(g < 0) == direction
    for rho, gaps, sign in ((Q(2, 5), (3, 1), 1), (Q(3, 5), (1, 3), -1)):
        observed = check(Q(1, 2), rho, Q(1, 2), tuple(map(Q, gaps)))
        assert observed == (0, Q(3, 64), sign*Q(3, 20))
    assert not feasible(Q(0), Q(0), Q(1))
    assert not feasible(Q(1), Q(1), Q(1))
    assert not feasible(Q(-1), Q(1), Q(1))
    assert not feasible(Q(0), Q(3), Q(1))
    print(f"PASS: {count} grid cases, 12 bounded pairs, 12 zero fields, open boundaries.")
