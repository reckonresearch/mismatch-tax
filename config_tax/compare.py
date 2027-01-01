"""H3 verdicts from two run files (dominant-vendor reference card, then the test card).

H3a: reference card median CT (output throughput) lies in [REF_LO, REF_HI].
H3b: test card median CT exceeds the reference card's by at least GAP, judged on the
     paired difference of point medians with a bootstrap over repetitions and points.
"""
import random, statistics, sys
from analyze import load, tax

REF_LO, REF_HI, GAP, TEST_FLOOR = 0.00, 0.15, 0.05, 0.10


def main(ref_path, test_path, draws=10000, seed=0):
    ref, test = load(ref_path), load(test_path)
    _, m_ref, ci_ref = tax(ref, "output_throughput", resample_points=True)
    _, m_test, ci_test = tax(test, "output_throughput", resample_points=True)
    print(f"reference median CT {m_ref:.3f} {ci_ref}   test median CT {m_test:.3f} {ci_test}")
    print(f"H3a [{REF_LO}, {REF_HI}]: {'holds' if REF_LO <= m_ref <= REF_HI else 'FALSIFIED'}")
    tax(test, "output_throughput", draws=draws, seed=seed + 1, resample_points=True)
    a = tax.last_draws
    tax(ref, "output_throughput", draws=draws, seed=seed + 2, resample_points=True)
    b = tax.last_draws
    diffs = [x - y for x, y in zip(a, b)]  # independent bootstrap of each card
    lo = sorted(diffs)[int(0.025 * len(diffs))]
    print(f"H3b gap {m_test - m_ref:.3f}, lower 95% bound {lo:.3f}: "
          f"{'holds' if m_test - m_ref >= GAP else 'FALSIFIED'} (lower bound above 0: {lo > 0})")
    f01 = (m_test - m_ref < GAP) or (m_test < TEST_FLOOR)
    print(f"Compute 2030 falsifier 01: {'TRIGGERED' if f01 else 'not triggered'}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
