import pytest

from evals.core.stats import holm_adjust, sign_test, wilson_interval


def test_wilson_interval_matches_known_values():
    low, high = wilson_interval(18, 25)

    assert (round(low, 3), round(high, 3)) == (0.524, 0.857)


def test_wilson_interval_stays_inside_zero_and_one():
    assert wilson_interval(0, 5)[0] == 0.0
    assert wilson_interval(5, 5)[1] == 1.0
    assert wilson_interval(0, 0) == (0.0, 1.0)


def test_sign_test_two_sided():
    assert sign_test(18, 7) == pytest.approx(0.04329, abs=1e-5)
    assert sign_test(7, 18) == sign_test(18, 7)
    assert sign_test(5, 5) == 1.0
    assert sign_test(0, 0) == 1.0


def test_holm_adjust_known_example():
    # Sorted p 0.01, 0.02, 0.04 -> x3, x2, x1 = 0.03, 0.04, 0.04 (kept non-decreasing).
    assert holm_adjust([0.04, 0.01, 0.02]) == pytest.approx([0.04, 0.03, 0.04])


def test_holm_adjust_caps_at_one_and_handles_one_comparison():
    assert holm_adjust([0.6, 0.9]) == [1.0, 1.0]
    assert holm_adjust([0.03]) == [0.03]
    assert holm_adjust([]) == []
