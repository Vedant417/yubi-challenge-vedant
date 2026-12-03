import pytest
from fastapi.testclient import TestClient

from bondengine.api import create_app
from bondengine.samples import generate_sample

BOND = {
    "issue_date": "2024-01-15",
    "maturity_date": "2029-01-15",
    "coupon_rate": 0.0725,
    "rating": "AAA",
}


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    root = tmp_path_factory.mktemp("api")
    generate_sample(root / "in", bonds=40, seed=4)
    return TestClient(create_app(root / "in", root / "out"))


class TestReadEndpoints:
    def test_index_serves_the_ui(self, client):
        response = client.get("/")
        assert response.status_code == 200
        assert "Price a bond" in response.text

    def test_health(self, client):
        body = client.get("/health").json()
        assert body["status"] == "ok"
        assert body["market_as_of"] == "2025-03-10"

    def test_summary(self, client):
        assert client.get("/summary").json()["bonds_loaded"] == 40

    def test_valuations_sorted_by_mispricing(self, client):
        rows = client.get("/valuations", params={"limit": 1000}).json()
        gaps = [abs(float(r["rich_cheap_bps"])) for r in rows]
        assert gaps == sorted(gaps, reverse=True)

    @pytest.mark.parametrize("signal", ["cheap", "RICH", " fair "])
    def test_valuations_filter(self, client, signal):
        rows = client.get("/valuations", params={"signal": signal, "limit": 1000}).json()
        assert all(r["signal"] == signal.strip().upper() for r in rows)

    @pytest.mark.parametrize("limit", [0, 5000])
    def test_limit_is_bounded(self, client, limit):
        assert client.get("/valuations", params={"limit": limit}).status_code == 422


class TestPricing:
    def test_par_on_coupon_date(self, client):
        request = {**BOND, "ytm": 0.0725, "settlement": "2024-07-15"}
        body = client.post("/price", json=request).json()
        assert body["pricing"]["clean_price"] == pytest.approx(100.0, rel=1e-12)

    def test_partial_answer_when_fair_value_unavailable(self, client):
        response = client.post("/price", json={**BOND, "ytm": 0.07, "settlement": "2024-07-15"})
        body = response.json()
        assert response.status_code == 200
        assert body["fair_value"] is None
        assert "precedes" in body["fair_value_error"]

    def test_default_settlement_uses_market_date(self, client):
        body = client.post("/price", json={**BOND, "ytm": 0.075}).json()
        assert body["pricing"]["settlement"] == "2025-03-11"
        assert body["fair_value"]["z_spread"] > 0
        assert body["cashflows"][-1]["principal"] == 100.0
        assert all(c["principal"] == 0.0 for c in body["cashflows"][:-1])

    def test_yield_and_price_round_trip(self, client):
        forward = client.post("/price", json={**BOND, "ytm": 0.0811}).json()["pricing"]
        back = client.post("/price", json={**BOND, "clean_price": forward["clean_price"]}).json()
        assert back["pricing"]["yield_to_maturity"] == pytest.approx(0.0811, abs=1e-10)

    def test_unrated_bond_has_no_fair_value(self, client):
        body = client.post("/price", json={**BOND, "rating": None, "ytm": 0.07}).json()
        assert body["fair_value"] is None
        assert body["fair_value_error"] is None


class TestRejections:
    @pytest.mark.parametrize(
        "extra",
        [{"ytm": 0.07, "clean_price": 99.0}, {}],
    )
    def test_exactly_one_of_yield_or_price(self, client, extra):
        response = client.post("/price", json={**BOND, **extra})
        assert response.status_code == 422
        assert "exactly one" in response.text

    @pytest.mark.parametrize(
        ("override", "fragment"),
        [
            ({"coupon_rate": 7.25}, "coupon_rate"),
            ({"calendar": "mars"}, "MARS"),
            ({"maturity_date": "2020-01-01"}, "maturity_date"),
            ({"day_count": "ACT/366"}, "ACT/366"),
        ],
    )
    def test_bad_term_sheets_return_422(self, client, override, fragment):
        response = client.post("/price", json={**BOND, **override, "ytm": 0.07})
        assert response.status_code == 422
        assert fragment in response.json()["detail"]

    def test_impossible_price_returns_422(self, client):
        response = client.post("/price", json={**BOND, "clean_price": 1e6})
        assert response.status_code == 422
        assert "outside" in response.json()["detail"]