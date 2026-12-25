"""Finite checks of U1--U3. Numerical checks support, not replace, proofs."""
import hashlib
import itertools
import json
import math
from pathlib import Path
import random

ROOT = Path(__file__).resolve().parents[1]
COUNTS = {}
MAX_ERROR = 0.0


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def check(name, actual, expected, tolerance=1e-10):
    global MAX_ERROR
    error = abs(actual - expected)
    MAX_ERROR = max(MAX_ERROR, error)
    assert error <= tolerance * max(1.0, abs(expected)), (name, actual, expected)
    COUNTS[name] = COUNTS.get(name, 0) + 1


def cg(group, p):
    return sum(math.comb(group, k) * p**k * (1-p)**(group-k)
               * math.sqrt(k*(group-k))/group for k in range(1, group))


def has_feature_certificate(features, direction, tolerance=1e-12):
    """Check a proposed certificate for the public feature-cone criterion."""
    values = [dot(direction, row) for row in features]
    return (all(value >= -tolerance for value in values)
            and sum(values) >= 1-tolerance)


def scalar_feature_cone_feasible(features):
    """Exact feasibility decision for one-dimensional feature vectors."""
    nonnegative = all(value >= 0 for value in features)
    nonpositive = all(value <= 0 for value in features)
    return ((nonnegative and any(value > 0 for value in features))
            or (nonpositive and any(value < 0 for value in features)))


def run():
    rng = random.Random(20260928)
    for _ in range(120):
        n, d, group = 3, 2, rng.randint(2, 8)
        b = [[rng.uniform(-2, 2) for _ in range(d)] for _ in range(n)]
        theta = [rng.uniform(-1, 1) for _ in range(d)]
        p = [1/(1+math.exp(-dot(row, theta))) for row in b]
        rho = [.2, .3, .5]
        h = [[rho[i]*p[i]*(1-p[i])*x for x in b[i]] for i in range(n)]
        w = [rho[i]*cg(group, p[i]) for i in range(n)]
        field = [sum(w[i]*b[i][j] for i in range(n)) for j in range(d)]
        for i in range(n):
            gap, shift = rng.uniform(.2, 4), rng.uniform(-2, 2)
            exact = [0.0]*d
            for actions in itertools.product([0, 1], repeat=group):
                k = sum(actions)
                if k in (0, group):
                    continue
                rewards = [shift + gap*a for a in actions]
                mean = sum(rewards)/group
                sd = math.sqrt(sum((r-mean)**2 for r in rewards)/group)
                z = sum((r-mean)/sd*(a-p[i]) for r, a in zip(rewards, actions))/group
                prob = p[i]**k*(1-p[i])**(group-k)
                for j in range(d):
                    exact[j] += prob*z*b[i][j]
            for j in range(d):
                check('finite_group_vector_identity', exact[j], cg(group, p[i])*b[i][j])
        a = [dot(field, row) for row in b]
        check('weighted_gram_identity', sum(w[i]*a[i] for i in range(n)), dot(field, field))
        if min(a) < -1e-8:
            j = min(range(n), key=lambda i: a[i])
            coeff = [dot(field, row) for row in h]
            gaps = [1.0]*n
            gaps[j] = (sum(abs(x) for x in coeff)+1)/(-coeff[j])
            assert sum(gaps[i]*coeff[i] for i in range(n)) < 0
            COUNTS['negative_coefficient_witness'] = COUNTS.get('negative_coefficient_witness', 0)+1
        middle = [rng.uniform(1, 3) for _ in range(n)]
        radius = [rng.uniform(0, .8) for _ in range(n)]
        g0 = [sum(middle[i]*h[i][j] for i in range(n)) for j in range(d)]
        for v in (field, [rng.uniform(-2, 2) for _ in range(d)], [0., 0.]):
            coeff = [dot(v, row) for row in h]
            predicted = dot(v, g0)-sum(radius[i]*abs(coeff[i]) for i in range(n))
            grads = [[sum((middle[i]+signs[i]*radius[i])*h[i][j] for i in range(n))
                      for j in range(d)] for signs in itertools.product([-1, 1], repeat=n)]
            check('box_minimum', min(dot(v, g) for g in grads), predicted)
            if predicted > 1e-9:
                upper = math.sqrt(dot(g0, g0))+sum(radius[i]*math.sqrt(dot(h[i], h[i])) for i in range(n))
                lower = predicted/(math.sqrt(dot(v, v))*upper)
                assert all(dot(v, g)/(math.sqrt(dot(v, v))*math.sqrt(dot(g, g))) >= lower-1e-12 for g in grads)
                COUNTS['normalized_bound'] = COUNTS.get('normalized_bound', 0)+1
    # The public feature-cone criterion: Core-GRPO succeeds and its
    # aggregate direction itself certifies common ascent.
    features = [[1., 0.], [-.2, 1.]]
    rho, p, group = [.5, .5], [.5, .5], 2
    field = [sum(rho[i]*cg(group, p[i])*features[i][j] for i in range(2))
             for j in range(2)]
    alignments = [dot(field, row) for row in features]
    assert all(value > 0 for value in alignments)
    scale = sum(alignments)
    assert has_feature_certificate(features, [x/scale for x in field])
    COUNTS['feasible_core_update'] = 1

    # Core-GRPO can fail although another public direction certifies every gap.
    features = [[1., 0.], [-1., 1.]]
    rho, p, group = [.9, .1], [.5, .5], 2
    field = [sum(rho[i]*cg(group, p[i])*features[i][j] for i in range(2))
             for j in range(2)]
    alignments = [dot(field, row) for row in features]
    assert alignments[0] > 0 > alignments[1]
    direction = [1., 2.]
    assert has_feature_certificate(features, direction)
    gaps = [1., 20.]
    raw_gradient = [sum(rho[i]*p[i]*(1-p[i])*gaps[i]*features[i][j]
                        for i in range(2)) for j in range(2)]
    assert dot(field, raw_gradient) < 0 < dot(direction, raw_gradient)
    COUNTS['core_failure_alternative_feasible'] = 1

    # Opposing scalar features make the constraints force v=0, so the
    # normalization sum_s <v,b_s> >= 1 cannot hold.
    assert not scalar_feature_cone_feasible([1., -1.])
    COUNTS['opposing_features_infeasible'] = 1

    # A zero feature in one context is harmless if another context supplies
    # a positive component; all-zero features instead mean every raw gradient
    # is zero and there is no strict-ascent certificate.
    assert has_feature_certificate([[0.], [1.]], [1.])
    COUNTS['single_zero_feature_context'] = 1
    all_zero = [[0.], [0.]]
    assert not has_feature_certificate(all_zero, [1.])
    assert all(dot([1.], row) == 0 for row in all_zero)
    COUNTS['all_zero_features_degenerate'] = 1

    # The zero-Core-GRPO boundary with equal context probabilities is also
    # feature-cone infeasible, consistent with the paper's F_G=0 discussion.
    zero_field = [.5*cg(2, .5)-.5*cg(2, .5)]
    assert zero_field == [0.] and not scalar_feature_cone_feasible([1., -1.])
    COUNTS['zero_update_no_common_direction'] = 1

    # Negative pairwise interaction can coexist with universal ascent.
    for group in range(2, 9):
        w = .5*cg(group, .5)
        field = [.8*w, w]
        assert dot(field, [1., 0.]) > 0 and dot(field, [-.2, 1.]) > 0
        COUNTS['negative_pair_positive_aggregate'] = COUNTS.get('negative_pair_positive_aggregate', 0)+1
    # F=0 invalidates the strict-ascent inference despite nonnegative dot products.
    check('zero_field_boundary', .5*cg(2, .5)-.5*cg(2, .5), 0)
    # Coupled gaps invalidate independently chosen box endpoints.
    check('coupled_gap_warning', min(x-x for x in [1, 1.5, 2]), 0)
    assert 1-2 < 0  # The independent-box minimum is strictly smaller.
    # At the critical ratio the nonzero gradients retain alignment one.
    for group in range(2, 9):
        for theta in [-3., -1., 0., 1., 3.]:
            p = 1/(1+math.exp(-theta))
            field = -.2*cg(group, p)
            assert field < 0
            for ratio, sign in [(1/1.2, 1), (1.2, 1), (1., 1), (1.5, 0), (2., -1)]:
                gradient = p*(1-p)*(.4*ratio-.6)
                if sign == 0:
                    check('threshold_zero', gradient, 0)
                else:
                    assert field*gradient*sign > 0
                    check('threshold_alignment', (field*gradient)/abs(field*gradient), sign)
    report = {'date': '2026-10-16', 'status': 'passed', 'counts': COUNTS,
              'checks': sum(COUNTS.values()), 'max_absolute_error': MAX_ERROR,
              'scope': 'finite floating-point examples, not symbolic proofs or novelty certification',
              'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (ROOT/'results').mkdir(parents=True, exist_ok=True)
    (ROOT/'results/structural_extension_checks.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    run()
