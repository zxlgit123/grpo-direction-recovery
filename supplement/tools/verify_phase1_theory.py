"""Finite-instance checks for the phase-one mathematical repair; not a proof oracle."""
import itertools
import json
import math
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
rng = random.Random(20260928)
checks = []


def record(name, count, error=0.0):
    checks.append(dict(name=name, cases=count, max_absolute_error=error, passed=True))


def close(a, b, tol=2e-10):
    error = max((abs(x-y) for x, y in zip(a, b)), default=0.0)
    assert error < tol, (a, b, error)
    return error


def group_expectation(prob, reward, score, size, mode, scale=1.0):
    out = [0.0] * len(score[0])
    for sample in itertools.product(range(len(prob)), repeat=size):
        weight = math.prod(prob[a] for a in sample)
        rs = [reward[a] for a in sample]
        mean = sum(rs)/size
        sd = math.sqrt(sum((r-mean)**2 for r in rs)/size)
        if mode == 'standardized' and sd < 1e-13:
            continue
        denominator = sd if mode == 'standardized' else scale
        for k in range(len(out)):
            out[k] += weight*sum((reward[a]-mean)*score[a][k]
                                 for a in sample)/(size*denominator)
    return out


def c_group(size, p):
    return sum(math.comb(size,k)*p**k*(1-p)**(size-k)
               * math.sqrt(k*(size-k))/size for k in range(1,size))


maxerr = 0.0
count = 0
for size in range(2,9):
    for theta in [-4,-1,0,0.7,3]:
        p = 1/(1+math.exp(-theta))
        rho, gaps = [0.4,0.6], [10.0,1.0]
        total = 0.0
        for s, sign in enumerate([1,-1]):
            q = p if sign == 1 else 1-p
            score = [[-sign*q], [sign*(1-q)]]
            val = group_expectation([1-q,q], [0,gaps[s]], score,size,'standardized')[0]
            total += rho[s]*val
        expected = (rho[0]-rho[1])*c_group(size,p)
        maxerr = max(maxerr,close([total],[expected]))
        truegrad = p*(1-p)*(rho[0]*gaps[0]-rho[1]*gaps[1])
        assert total*truegrad < 0
        assert c_group(size,p) > 0
        maxerr = max(maxerr,close([c_group(size,p)],[c_group(size,1-p)]))
        count += 1
record('enumerate_core_grpo_all_group_sizes_2_to_8',count,maxerr)

maxerr = 0.0
count = 0
for _ in range(20):
    w = [rng.uniform(.2,1) for _ in range(3)]
    prob = [x/sum(w) for x in w]
    features = [[rng.uniform(-2,2) for _ in range(2)] for _ in range(3)]
    avg = [sum(prob[a]*features[a][k] for a in range(3)) for k in range(2)]
    score = [[features[a][k]-avg[k] for k in range(2)] for a in range(3)]
    reward = [rng.uniform(-3,5) for _ in range(3)]
    grad = [sum(prob[a]*reward[a]*score[a][k] for a in range(3)) for k in range(2)]
    alpha,beta,scale = rng.uniform(.1,4),rng.uniform(-2,2),rng.uniform(.2,3)
    transformed = [alpha*r+beta for r in reward]
    for size in range(2,6):
        cal = group_expectation(prob,reward,score,size,'centered',scale)
        maxerr = max(maxerr,close(cal,[(1-1/size)*x/scale for x in grad]))
        base = group_expectation(prob,reward,score,size,'standardized')
        trans = group_expectation(prob,transformed,score,size,'standardized')
        maxerr = max(maxerr,close(base,trans))
        zero = group_expectation(prob,[2,2,2],score,size,'standardized')
        maxerr = max(maxerr,close(zero,[0,0]))
        count += 1
record('enumerate_calibration_affine_invariance_and_zero_variance',count,maxerr)

# All these hidden rewards have the same within-context normalized feedback.
# At theta=0, rho=1/3, b=(12e1,12e2,-12e2), gradient=(a1,a2-a3).
count = 0
for n in [2,10,100,10000]:
    for sign in [-1,1]:
        x,y = 1/n,sign*math.sqrt(1-1/n**2)
        a = [x,1+max(y,0),1+max(-y,0)]
        g = [a[0],a[1]-a[2]]
        close(g,[x,y])
        assert g[0]>0
        for gap in a:
            close([(gap-gap/2)/(gap/2),(0-gap/2)/(gap/2)],[1,-1])
        count += 1
record('realizable_open_hemisphere_boundary_sequence',count)

# The sphere-constrained value need not be zero when zero is in the hull.
assert max(min(v,-v) for v in [-1,1]) == -1
triangle = [(1,0),(-.5,math.sqrt(3)/2),(-.5,-math.sqrt(3)/2)]
value = max(min(math.cos(t)*x+math.sin(t)*y for x,y in triangle)
            for t in (2*math.pi*i/7200 for i in range(7200)))
close([value],[-.5])
record('negative_minimax_values_1d_antipodes_and_2d_triangle',2)

# Two orthogonal hidden directions: no exact common ray, positive common margin.
close([min(1/math.sqrt(2),1/math.sqrt(2))],[1/math.sqrt(2)])
# Common scaling changes magnitude, never reverses the gradient.
for _ in range(100):
    g=[rng.uniform(-4,4),rng.uniform(-4,4)]
    a=rng.uniform(.01,10)
    assert sum(x*a*x for x in g)>0
record('positive_controls_common_ascent_and_global_scaling',101)

report = dict(seed=20260928, scope='finite numerical checks, not universal proofs',
              checks=checks, total_cases=sum(c['cases'] for c in checks))
path = ROOT/'results'/'phase1_theory_checks.json'
path.parent.mkdir(parents=True, exist_ok=True)
path.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps(report,ensure_ascii=False,indent=2))
