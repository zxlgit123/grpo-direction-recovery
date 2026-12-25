
Supplementary checks

Reward Normalization and the Limits of Policy-Gradient Direction Recovery

Requires Python 3.10 or later; standard library only. No external data,
network access, model weights, or GPU is required.

Extract the archive to a writable directory. Run Python with assertions
enabled (no -O or -OO option and no PYTHONOPTIMIZE setting).
From the repository or archive root, run all checks with:
  python supplement/run_all.py

From another directory, pass the full path to run_all.py instead.
The runner stops at the first failure and returns a nonzero exit code.
Each reporting script creates results/ next to run_all.py as needed.
Repeating a check replaces its corresponding JSON report.

To run individual checks from the same root directory:
  python supplement/tools/verify_phase1_theory.py
  python supplement/tools/verify_structural_extension.py
  python supplement/tools/verify_epsilon_extension.py
  python supplement/tools/verify_field_direction.py
  python supplement/tools/verify_two_context_geometry.py
  python supplement/tools/verify_bounded_risk.py
  python supplement/tools/verify_moment_recovery.py
  python supplement/tools/verify_group_sizes.py
  python supplement/tools/verify_stability.py

The first three scripts write JSON reports in results/ and use fixed random
seeds where sampling is required. Their expected finite check counts are
226, 1613, and 1291 respectively.

The first script checks geometric and finite-group baseline examples.
The second checks shared-policy structural and reward-scale conditions,
including public common-direction feasibility and the Core-GRPO success,
update-failure, opposing-feature infeasibility, and zero-feature boundaries.
The third checks stabilized coefficients, inversion, and the aggregate collision.
The fourth prints exact rational checks without writing a report: 4332
identities, 1428 distinct fibers, opposing witnesses for 549 ambiguous fibers,
and threshold/zero-field cases. These counts describe different checks and
must not be added as if they were independent theorem verifications.
The fifth script checks the two-context feature comparison using exact rational
probabilities: 432 raw-group field checks, 288 two-query recoveries, 144
equal/opposite-feature fibers, and 36 noncollinear one-query recoveries.
These counts overlap; they are not counts of independent theorems.

The sixth script enumerates ordered action pairs for the bounded-reward
construction using exact fractions. It checks 126 offsets with six policy
evaluations each and tests the endpoint and one offset beyond it.

The seventh script reconstructs gaps from the first two raw moments
of an unlabeled group update in the opposing-feature model. It enumerates
action pairs with exact fractions, tests open feasibility boundaries,
and distinguishes equal means from equal second moments. The square-root
helper is only for exact rational test cases, not empirical estimation.

The eighth script enumerates ordered actions for groups of two to eight,
checks both stabilization conventions and the single-level moments,
and tests collisions and separation across distinct mixed-count levels.
It uses floating-point tolerances. The algebraic arguments establish
the exact statements.

The ninth script checks the two moment bounds with exact fractions,
near-collinear inverse estimates, paired count interpolation and
saturation examples with floating-point arithmetic.

Numerical checks supplement the mathematical proofs. They neither formally
verify universal theorems nor estimate failure rates in practical training.
