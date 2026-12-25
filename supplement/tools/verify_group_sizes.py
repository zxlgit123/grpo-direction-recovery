"""Finite checks of the group-size analysis. Python standard library only."""
from itertools import product
from math import comb, sqrt, isclose


def close(x, y):
    assert isclose(x, y, rel_tol=2e-10, abs_tol=2e-13), (x, y)


def enumerate_actions(g, p, gap, offset, root):
    mean = second = absolute = 0.
    for acts in product((0, 1), repeat=g):
        k = sum(acts)
        prob = p**k * (1-p)**(g-k)
        r = [gap*i for i in acts]
        avg = sum(r)/g
        var = sum((v-avg)**2 for v in r)/g
        denom = sqrt(var+offset) if root else sqrt(var)+offset
        z = sum((v-avg)*(i-p) for v, i in zip(r, acts))/(g*denom)
        mean += prob*z
        second += prob*z*z
        absolute += prob*abs(z)
    return mean, second, absolute


def level(g, k):
    return sqrt(k*(g-k))/g


def check_counts():
    count = 0
    for g, p, x, e, root in product(range(2, 9), (.03, .2, .5, .91),
                                   (.125, 1., 7.), (.001, .25), (False, True)):
        mean, second, absolute = enumerate_actions(g, p, x, e, root)
        expected = 0.
        for k in range(1, g):
            t = level(g, k)
            den = sqrt((x*t)**2+e) if root else t*x+e
            expected += comb(g, k)*p**k*(1-p)**(g-k)*t*t*x/den
        close(mean, expected)
        if g <= 3:
            t = level(g, 1)
            u = x/sqrt(x*x+e/t**2) if root else x/(x+e/t)
            mass = g*p*(1-p)
            close(mean, mass*t*u)
            close(absolute, mass*t*u)
            close(second, mass*(t*u)**2)
            inverse = u*sqrt(e)/t/sqrt(1-u*u) if root else u*e/t/(1-u)
            close(inverse, x)
        count += 1
    return count


def check_opposition():
    # Match the first two levels; test the third independently when present.
    for g in range(4, 17):
        t = level(g, 1)
        d = level(g, 2)/t-1
        u, v, kappa = 7/8, 3/4, 1.5
        shift = -(u-v)*(2+d*(u+v))/(kappa-1+d*(kappa*u-v))
        def gaps(a, b):
            return a/(1-a)/t, b/(1-b)/t
        x, y = gaps(u, v)
        a, b = gaps(u+kappa*shift, v+shift)
        assert a > 0 and b > 0 and x-kappa*y > 0 > a-kappa*b
        for j in range(1, g//2+1):
            s = level(g, j)
            diff = x/(1+s*x)-kappa*y/(1+s*y)-a/(1+s*a)+kappa*b/(1+s*b)
            if j <= 2:
                close(diff, 0)
            else:
                assert abs(diff) > 1e-9
        if g <= 8:
            for p in (.07, .25, .5, .8):
                def field(l, r):
                    return (enumerate_actions(g, p, l, 1, False)[0]
                            - kappa*enumerate_actions(g, 1-p, r, 1, False)[0])
                if g <= 5:
                    close(field(x, y), field(a, b))
                else:
                    assert abs(field(x, y)-field(a, b)) > 1e-9


def check_two_level_fibers():
    for g, r in product((4, 5), (1.01, 1.5, 2., 10., 100.)):
        d = level(g, 2)/level(g, 1)-1
        delta = .01*min(r-1, 1/r)
        u, v = 1-delta, 1-delta**2
        a, b = 1+d*u, 1+d*v
        s = (b*b-a*a)/(d*(r*b-a))
        x, y = u-s, v-r*s
        assert 0 < y < x < 1 and r*u/(1-u) < v/(1-v)
        close(r*u-v, r*x-y)
        close(r*u/a-v/b, r*x/(1+d*x)-y/(1+d*y))
        lam, h = r*u-v, r*u/a-v/b
        # Clear denominators with v = r*u - lam and recover the other root.
        def poly(z):
            w = r*z-lam
            return r*z*(1+d*w)-w*(1+d*z)-h*(1+d*z)*(1+d*w)
        leading = (poly(1)+poly(-1))/2-poly(0)
        close(poly(0)/(leading*u), x)


def check_three_sample_transfer():
    for eps, p in product((.001, .05, .11), (.1, .5, .87)):
        e = 3*eps/(2*sqrt(2))
        x = (1+10*e)/(1+16*e)
        def field(g, a, b, offset):
            return (.4*enumerate_actions(g, p, a, offset, False)[0]
                    - .6*enumerate_actions(g, 1-p, b, offset, False)[0])
        close(field(3, x, .5, eps), sqrt(2)*field(2, x, .5, e))
        close(field(3, x, .5, eps), field(3, .25, .25, eps))
        a, b = .05, .4*x-.3
        close(a*b/(a+b), (1-6*sqrt(2)*eps)/30)


def check_thresholds():
    for k in (.4, 1., 1.5):
        for root in (False, True):
            def amp(z):
                return z/sqrt(1+z*z) if root else z/(1+z)
            for y in (.1, 1., 10.):
                lam = amp(k*y)-k*amp(y)
                if k == 1:
                    close(lam, 0)
                    continue
                assert min(0, 1-k) < lam < max(0, 1-k)
                for x in (.5*k*y, 2*k*y):
                    # Move on the same fiber by changing its second amplitude.
                    w = (amp(x)-lam)/k
                    if 0 < w < 1:
                        other = w/sqrt(1-w*w) if root else w/(1-w)
                        assert (x-k*other)*(x-k*y)*(k-1) > 0


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O.")
    count = check_counts()
    check_opposition()
    check_two_level_fibers()
    check_three_sample_transfer()
    check_thresholds()
    print(f"PASS: {count} ordered-action configurations, G=4..16 level tests and threshold checks.")
