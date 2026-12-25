"""Deterministic checks for finite-precision bounds, not sampling trials."""
from fractions import Fraction as F
from itertools import product
from math import comb, prod, sqrt, isclose, exp

if not __debug__:
    raise RuntimeError("Assertions required")


def moments():
    grid = [F(1, 1000), F(1, 3), F(3, 5), F(999, 1000)]
    count = 0
    for k in (F(1, 20), F(2, 3), F(1), F(3, 2), F(20)):
        for u, v, x, y in product(grid, repeat=4):
            a = abs(u-x-k*(v-y))
            c = abs(u*u-x*x+k*(v*v-y*y))
            d = abs(u-x+k*(v-y))
            L = max(F(1), 1/k)
            err = abs(u-x-k*(v-y)+(k-1)*(u*v-x*y))
            assert err <= a+abs(k-1)*L*(a+c/2)
            assert err <= a+abs(k-1)*(max(1,k)*a+(1+k)*d)/(2*k)
            count += 1
    print("Exact moment pairs:", count)


def inverse(M):
    n = len(M)
    A = [row[:] + [float(i == j) for j in range(n)] for i, row in enumerate(M)]
    for i in range(n):
        j = max(range(i, n), key=lambda j: abs(A[j][i]))
        A[i], A[j] = A[j], A[i]
        assert abs(A[i][i]) > 1e-14
        A[i] = [x/A[i][i] for x in A[i]]
        for j in range(n):
            if j != i:
                A[j] = [x-A[j][i]*y for x,y in zip(A[j], A[i])]
    return [row[n:] for row in A]


def mul(M, v):
    return [sum(x*y for x,y in zip(row, v)) for row in M]


def fields():
    for g in range(6, 13):
        n = g//2
        ps = [.1,.25,.5] if n == 3 else [(i+1)/(2*n) for i in range(n)]
        t = [sqrt(j*(g-j))/g for j in range(1,n+1)]
        def mass(p,j):
            return comb(g,j)*p**j*(1-p)**(g-j)
        M = [[s*s*(mass(p,j)+(mass(p,g-j) if 2*j<g else 0))
              for j,s in enumerate(t,1)] for p in ps]
        inv = inverse(M)
        C = sum(abs(prod(h/(h-s) for h in t[:3] if h != s))*(1+s)**4*
                sum(map(abs,row)) for s,row in zip(t[:3],inv))
        if g == 6:
            assert isclose(C,93679.1664,rel_tol=1e-8)
            print("G=6 constant:", C)
        def field(p,x,y):
            return sum(mass(p,j)*(s := sqrt(j*(g-j))/g)**2*
                       (.4*x/(1+s*x)-.6*y/(1+s*y)) for j in range(1,g))
        true = [field(p,.9,.2) for p in ps]
        fit = [field(p,.90000001,.2) for p in ps]
        for s,h in zip(t,mul(inv,true)):
            assert isclose(h,.36/(1+.9*s)-.12/(1+.2*s),abs_tol=1e-8)
        obs = [x+(-1)**i*1e-7 for i,x in enumerate(true)]
        eta = max(abs(x-y) for x,y in zip(obs,fit))
        assert .4e-8 <= C*(eta+1e-7)
        if g == 6:
            assert C*(eta+1e-7) < .24
        for T,p in product((1,100,10000),ps):
            assert 0 < field(p,3*T,T)-field(p,.75*T,T) <= .4/T
    print("Full count vs paired interpolation and saturation: G=6..12")


def conditioning():
    def f(x):
        return exp(-x)/(1+exp(-x))**2
    for sign in (-1,1):
        last = 1
        for gap in (.1,.01,.001,.0001):
            c = sign*(1+gap)
            D = [[.4*f(t),.6*c*f(c*t)] for t in (0,1)]
            a,b = D[0]
            h,j = D[1]
            tr = a*a+b*b+h*h+j*j
            det = a*j-b*h
            sigma = abs(det)/sqrt((tr+sqrt(tr*tr-4*det*det))/2)
            assert 0 < sigma < last
            last = sigma
            du,dv = mul(inverse(D),[1e-9,-1e-9])
            err = sqrt(2)*1e-9/sigma
            assert sqrt(du*du+dv*dv) <= err
            for u,delta in ((.3,du),(.98,dv)):
                v = u+delta
                assert 0 < v < .99
                assert abs(2*u/(1-u)-2*v/(1-v)) <= 2*err/.01**2
    print("Near-collinear inverse bounds: both signs")


if __name__ == "__main__":
    moments()
    conditioning()
    fields()
    print("PASS: stability checks")
