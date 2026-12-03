import math

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from bondengine.elasticity import ElasticityError, ElasticityEstimate, estimate_elasticity


def synthetic(elasticity: float, n: int = 200, noise: float = 0.05, seed: int = 7):
    rng = np.random.default_rng(seed)
    prices = rng.uniform(98.0, 102.0, n)
    quantities = 5000.0 * (prices / 100.0) ** elasticity * np.exp(rng.normal(0.0, noise, n))
    return prices, quantities


class TestRecovery:
    def test_exact_on_noise_free_data(self):
        prices = np.linspace(97.0, 103.0, 25)
        quantities = 1234.0 * prices**-35.0
        est = estimate_elasticity(prices, quantities)
        assert est.elasticity == pytest.approx(-35.0, rel=1e-10)
        assert est.r_squared == pytest.approx(1.0, abs=1e-12)
        assert est.std_error == pytest.approx(0.0, abs=1e-8)

    def test_true_value_inside_confidence_interval(self):
        prices, quantities = synthetic(-40.0)
        lo, hi = estimate_elasticity(prices, quantities).ci95
        assert lo < -40.0 < hi

    def test_robust_fit_resists_adversarial_trades(self):
        prices, quantities = synthetic(-40.0)
        top = np.argsort(prices)[-8:]
        quantities[top] *= 50.0
        robust = estimate_elasticity(prices, quantities)
        naive = estimate_elasticity(prices, quantities, robust=False)
        assert abs(robust.elasticity + 40.0) < 1.5
        assert abs(naive.elasticity + 40.0) > 3 * abs(robust.elasticity + 40.0)
        assert robust.downweighted >= 8

    def test_deterministic(self):
        prices, quantities = synthetic(-25.0)
        assert estimate_elasticity(prices, quantities) == estimate_elasticity(prices, quantities)


class TestDemandCurve:
    def setup_method(self):
        self.est = estimate_elasticity(*synthetic(-40.0))

    def test_demand_falls_as_price_rises(self):
        assert self.est.demand(99.0) > self.est.demand(100.0) > self.est.demand(101.0)

    @given(st.floats(50.0, 150.0))
    def test_clearing_price_inverts_demand(self, price):
        assert self.est.clearing_price(self.est.demand(price)) == pytest.approx(price, rel=1e-10)

    def test_yield_sensitivity(self):
        assert self.est.yield_semi_elasticity(4.0) == pytest.approx(-self.est.elasticity * 4.0)
        assert self.est.demand_change_per_bp(4.0) > 0
        assert self.est.is_elastic

    def test_zero_elasticity_has_no_clearing_price(self):
        flat = ElasticityEstimate(0.0, 0.1, 0.0, 10, math.log(100.0), math.log(500.0), 0)
        assert flat.demand(90.0) == pytest.approx(500.0)
        with pytest.raises(ElasticityError, match="inelastic"):
            flat.clearing_price(600.0)

    @pytest.mark.parametrize("value", [0.0, -1.0, float("nan"), float("inf")])
    def test_rejects_bad_inputs(self, value):
        with pytest.raises(ElasticityError):
            self.est.demand(value)
        with pytest.raises(ElasticityError):
            self.est.clearing_price(value)


class TestValidation:
    @pytest.mark.parametrize(
        ("prices", "quantities", "message"),
        [
            ([100, 101], [10, 9], "at least 3"),
            ([100, 101, 102], [10, 9], "equal length"),
            ([100, 101, float("nan")], [10, 9, 8], "non-finite"),
            ([100, 0, 102], [10, 9, 8], "positive"),
            ([100, 101, 102], [10, -9, 8], "positive"),
            ([100, 100, 100], [10, 9, 8], "do not vary"),
        ],
    )
    def test_rejects(self, prices, quantities, message):
        with pytest.raises(ElasticityError, match=message):
            estimate_elasticity(prices, quantities)


class TestInvariants:
    @settings(deadline=None)
    @given(
        st.floats(-80.0, -0.5),
        st.integers(10, 80),
        st.integers(0, 2**32 - 1),
        st.floats(0.01, 100.0),
        st.booleans(),
    )
    def test_units_do_not_change_elasticity(self, elasticity, n, seed, scale, robust):
        prices, quantities = synthetic(elasticity, n=n, seed=seed)
        base = estimate_elasticity(prices, quantities, robust=robust).elasticity
        lots = estimate_elasticity(prices, quantities * scale, robust=robust).elasticity
        rupees = estimate_elasticity(prices * scale, quantities, robust=robust).elasticity
        assert lots == pytest.approx(base, rel=1e-8, abs=1e-8)
        assert rupees == pytest.approx(base, rel=1e-8, abs=1e-8)

    @settings(deadline=None)
    @given(st.integers(10, 80), st.integers(0, 2**32 - 1))
    def test_order_of_observations_does_not_matter(self, n, seed):
        prices, quantities = synthetic(-30.0, n=n, seed=seed)
        order = np.random.default_rng(seed + 1).permutation(n)
        a = estimate_elasticity(prices, quantities).elasticity
        b = estimate_elasticity(prices[order], quantities[order]).elasticity
        assert a == pytest.approx(b, rel=1e-9)