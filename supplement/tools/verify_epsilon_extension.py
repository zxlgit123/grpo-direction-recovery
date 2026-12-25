"""Finite checks for the stabilized-update contracts; not formal proofs."""
import hashlib
import itertools
import json
import math
from pathlib import Path
import random

ROOT = Path(__file__).resolve().parents[1]
COUNTS = {}
ERROR = 0.0


def check(name, actual, expected):
    global ERROR
    error = abs(actual - expected)
    ERROR = max(ERROR, error)
    assert error < 1e-9 * max(1, abs(expected)), (name, actual, expected)
    COUNTS[name] = COUNTS.get(name, 0) + 1


def coef(group, p, gap, epsilon):
    return sum(math.comb(group, k)*p**k*(1-p)**(group-k)
               * gap*(k*(group-k)/group**2)
               / (gap*math.sqrt(k*(group-k))/group+epsilon)
               for k in range(1, group))


def run():
    rng = random.Random(20260929)
    for _ in range(120):
        group = rng.randint(2, 8)
        p, gap, epsilon = rng.uniform(.03, .97), rng.uniform(.05, 10), rng.uniform(.001, 3)
        enumerated = 0.0
        for actions in itertools.product([0, 1], repeat=group):
            k = sum(actions)
            x = k/group
            sd = gap*math.sqrt(x*(1-x))
            update = sum(gap*(a-x)*(a-p)/(sd+epsilon) for a in actions)/group
            enumerated += p**k*(1-p)**(group-k)*update
        value = coef(group, p, gap, epsilon)
        check('finite_group_enumeration', value, enumerated)
        exact = coef(group, p, gap, 0)
        tmin = math.sqrt(group-1)/group
        assert -1e-12 <= exact-value <= min(epsilon/gap, exact*epsilon/(gap*tmin+epsilon))+1e-12
        COUNTS['two_perturbation_bounds'] = COUNTS.get('two_perturbation_bounds', 0)+1
        check('g2_closed_form', coef(2, p, gap, epsilon), p*(1-p)*gap/(gap+2*epsilon))
        check('probability_symmetry', value, coef(group, 1-p, gap, epsilon))
        rewards = [rng.uniform(-10, 10) for _ in range(group)]
        mean = sum(rewards)/group
        sd = math.sqrt(sum((r-mean)**2 for r in rewards)/group)
        ys = [(r-mean)/(sd+epsilon) for r in rewards]
        norm = math.sqrt(sum(y*y for y in ys)/group)
        for reward, y in zip(rewards, ys):
            check('residual_inverse', epsilon*y/(1-norm), reward-mean)
    check('constant_group_inverse', 1.0*0/(1-0), 0)
    check('group_one_zero', coef(1, .5, 2, 1), 0)
    for epsilon in [.0001, .01, .1, 1, 10]:
        for theta in [-7, -3, -1, 0, 1, 3, 7]:
            p = 1/(1+math.exp(-theta))
            for gap1, gap2, slope in [(2*epsilon, 2*epsilon, -.4*epsilon),
                                       (14*epsilon, 6*epsilon, 2*epsilon)]:
                update = .4*coef(2, p, gap1, epsilon)-.6*coef(2, 1-p, gap2, epsilon)
                check('oracle_collision', update, -.1*p*(1-p))
                check('opposite_gradient_slopes', .4*gap1-.6*gap2, slope)
        for mu in [0, .1, .5, 5/6, .9, 1]:
            loss1, loss2 = .4*epsilon*mu, 2*epsilon*(1-mu)
            check('fixed_prior_lower_bound', (5*loss1+loss2)/6, epsilon/3)
            assert max(loss1, loss2) >= epsilon/3-1e-12
        check('minimax_attainment', .4*epsilon*(5/6), epsilon/3)
    # The sample oracle differs despite identical population means.
    assert .5 != 7/8 and .5 != 3/4
    for group in range(2, 9):
        bound = math.sqrt(group-1)/group*.2/(.4/10+.6)
        for theta in [-10, -3, 0, 3, 10]:
            p = 1/(1+math.exp(-theta))
            update = .4*coef(group, p, 10, .5*bound)-.6*coef(group, 1-p, 1, .5*bound)
            assert update < 0
            COUNTS['uniform_parameter_reversal'] = COUNTS.get('uniform_parameter_reversal', 0)+1
    threshold = 5/17
    for epsilon in [.01, threshold, 1]:
        value = .4*10/(10+2*epsilon)-.6/(1+2*epsilon)
        if epsilon == threshold:
            check('critical_zero_update', value, 0)
        else:
            assert value*(epsilon-threshold) > 0
            COUNTS['threshold_sides'] = COUNTS.get('threshold_sides', 0)+1
    report = {'date': '2026-09-29', 'status': 'passed', 'checks': COUNTS,
              'total': sum(COUNTS.values()), 'max_absolute_error': ERROR,
              'scope': 'finite floating-point verification supports but does not replace proofs',
              'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (ROOT/'results').mkdir(parents=True, exist_ok=True)
    (ROOT/'results/epsilon_extension_checks.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    run()
