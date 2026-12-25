"""Run the complete set of supplementary checks in separate processes."""
from pathlib import Path
import subprocess
import sys


CHECKS = (
    "verify_phase1_theory.py",
    "verify_structural_extension.py",
    "verify_epsilon_extension.py",
    "verify_field_direction.py",
    "verify_two_context_geometry.py",
    "verify_bounded_risk.py",
    "verify_moment_recovery.py",
    "verify_group_sizes.py",
    "verify_stability.py",
)


def main():
    if not __debug__:
        sys.exit("Checks require assertions. Disable Python optimization.")
    tools = Path(__file__).resolve().parent / "tools"
    for script in CHECKS:
        print(f"Running {script}", flush=True)
        result = subprocess.run([sys.executable, str(tools / script)])
        if result.returncode:
            sys.exit(f"Failed: {script} (exit code {result.returncode})")
    print(f"PASS: all {len(CHECKS)} scripts completed.")


if __name__ == "__main__":
    main()
