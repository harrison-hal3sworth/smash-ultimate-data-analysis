# Contains Claude generated code

"""Glicko-2 implementation in src/05_build_models.py."""
import numpy as np
import pandas as pd
import pytest

from conftest import load_build

B = load_build()


def test_matches_glickmans_worked_example():
    """Glickman (2013), 'Example of the Glicko-2 system': 1500/200/0.06 beats a 1400/30,
    loses to 1550/100 and 1700/300, tau = 0.5 -> 1464.06 / 151.52 / 0.05999."""
    S = B.SCALE
    r = np.array([1500, 1400, 1550, 1700.0]); rd = np.array([200, 30, 100, 300.0])
    mu, phi, sigma = (r - 1500) / S, rd / S, np.full(4, 0.06)
    u, mu_new, phi_new, sig_new = B.rate_period(mu, phi, sigma, np.array([0, 0, 0]),
                                                np.array([1, 2, 3]), np.array([1.0, 0, 0]), tau=0.5)
    i = list(u).index(0)
    assert 1500 + S * mu_new[i] == pytest.approx(1464.06, abs=0.05)
    assert S * phi_new[i] == pytest.approx(151.52, abs=0.05)
    assert sig_new[i] == pytest.approx(0.05999, abs=1e-5)


def _sets(rows):
    """rows: (date, winner, loser) -> sets frame as step 05 expects."""
    df = pd.DataFrame(rows, columns=["date", "w", "l"])
    return pd.DataFrame({"set_id": range(len(df)), "event_id": range(len(df)),
                         "date": pd.to_datetime(df.date), "p1_id": df.w, "p2_id": df.l, "winner_id": df.w})


def test_winner_gains_and_loser_drops():
    rated, cur = B.glicko2(_sets([("2025-01-01", 1, 2)]))
    assert cur.loc[1, "rating"] > 1500 > cur.loc[2, "rating"]
    assert cur.loc[1, "rating"] - 1500 == pytest.approx(1500 - cur.loc[2, "rating"])


def test_first_set_uses_default_ratings_no_leakage():
    rated, _ = B.glicko2(_sets([("2025-01-01", 1, 2), ("2025-01-20", 1, 2)]))
    first = rated.iloc[0]
    assert (first.p1_r, first.p1_rd, first.p2_r) == (1500, 350, 1500)
    assert rated.iloc[1].p1_r > 1500                         # week-1 result shows up in week 3


def test_future_results_do_not_change_past_pre_event_ratings():
    base = [("2025-01-01", 1, 2), ("2025-01-08", 2, 3), ("2025-01-15", 3, 1)]
    flipped = base[:2] + [("2025-01-15", 1, 3)]               # only the LAST result changes
    a, _ = B.glicko2(_sets(base)); b, _ = B.glicko2(_sets(flipped))
    cols = ["p1_r", "p1_rd", "p2_r", "p2_rd"]
    early = a.date < pd.Timestamp("2025-01-15")
    pd.testing.assert_frame_equal(a.loc[early, cols].reset_index(drop=True),
                                  b.loc[b.date < pd.Timestamp("2025-01-15"), cols].reset_index(drop=True))


def test_same_week_sets_are_rated_together():
    rated, _ = B.glicko2(_sets([("2025-01-01", 1, 2), ("2025-01-02", 1, 3)]))
    assert (rated.p1_r == 1500).all()                         # neither set sees the other's result


def test_rd_shrinks_with_play_and_grows_when_idle():
    busy, cur_busy = B.glicko2(_sets([("2025-01-01", 1, 2), ("2025-01-08", 1, 3)]))
    idle, _ = B.glicko2(_sets([("2025-01-01", 1, 2), ("2025-06-01", 1, 3)]))
    assert cur_busy.loc[1, "rd"] < 350
    assert idle.iloc[1].p1_rd > busy.iloc[1].p1_rd             # 21 idle weeks -> less certain


def test_stronger_player_ends_higher_on_simulated_data():
    rng = np.random.default_rng(1)
    skill = {1: 2.0, 2: 1.0, 3: 0.0, 4: -1.0}
    rows, day = [], pd.Timestamp("2024-01-01")
    for i in range(1200):
        a, b = rng.choice(list(skill), 2, replace=False)
        p = 1 / (1 + np.exp(-(skill[a] - skill[b])))
        w, l = (a, b) if rng.random() < p else (b, a)
        rows.append((day + pd.Timedelta(days=i // 10), w, l))
    _, cur = B.glicko2(_sets(rows))
    assert list(cur.rating.sort_values(ascending=False).index) == [1, 2, 3, 4]


def test_expected_score_is_symmetric_and_discounted_by_uncertainty():
    p = B.expected(1700, 50, 1500, 50)
    assert p == pytest.approx(1 - B.expected(1500, 50, 1700, 50))
    assert 0.5 < B.expected(1700, 300, 1500, 300) < p          # high RD pulls toward 50%
    assert B.rating_gap(1700, 300, 1500, 300) < B.rating_gap(1700, 50, 1500, 50)



# ── newcomer starting rating ──

PRIOR = {"intercept": 1150.0, "per_doubling": 20.0, "early": 70.0}


def test_newcomer_rating_grows_with_event_size_and_ignores_tiny_fields():
    r = lambda n, e=0: float(B.newcomer_rating(PRIOR, n, e))
    assert r(32) == 1150 and r(16) == 1150 and r(64) == 1170 and r(1024) == 1250
    assert r(64, 1) == 1240


def test_glicko2_starts_newcomers_at_the_prior_for_their_first_event():
    s = _sets([("2025-01-01", 1, 2), ("2025-03-01", 1, 3)])
    s["num_entrants"] = [64, 256]
    rated, _ = B.glicko2(s, prior=PRIOR)
    # data starts 2025-01-01, so players 1 and 2 are "early" (first 6 months); player 3 appears in March, also early
    first = rated.iloc[0]
    assert first.p1_r == pytest.approx(1150 + 20 * 1 + 70) and first.p1_rd == pytest.approx(350)
    s2 = _sets([("2025-01-01", 1, 2), ("2025-09-01", 1, 3)])
    s2["num_entrants"] = [64, 256]
    rated2, _ = B.glicko2(s2, prior=PRIOR)
    assert rated2.iloc[1].p2_r == pytest.approx(1150 + 20 * 3)        # player 3: Sept, 256 entrants, not early


def test_glicko2_without_prior_is_unchanged():
    s = _sets([("2025-01-01", 1, 2)])
    rated, _ = B.glicko2(s)
    assert rated.iloc[0].p1_r == pytest.approx(1500) and rated.iloc[0].p2_r == pytest.approx(1500)


def test_fit_newcomer_prior_recovers_how_strong_newcomers_are():
    rng = np.random.default_rng(0)
    n = 20_000
    size = rng.integers(0, 6, n)                                       # log2(entrants / 32)
    true = 1200 + 25 * size                                            # newcomers' true strength
    opp_r = rng.normal(1700, 150, n)
    g = 1 / np.sqrt(1 + 3 * ((60 / B.SCALE) ** 2 + (350 / B.SCALE) ** 2) / np.pi ** 2)
    p_new = 1 / (1 + np.exp(-g * (true - opp_r) / B.SCALE))
    won = rng.random(n) < p_new
    rated = pd.DataFrame({"date": pd.Timestamp("2024-06-01") + pd.to_timedelta(rng.integers(0, 300, n), "D"),
                          "p1_id": np.arange(n) + 1000, "p2_id": rng.integers(1, 50, n),
                          "p1_prior_sets": 0, "p2_prior_sets": 50, "p1_r": 1500.0, "p1_rd": 350.0,
                          "p2_r": opp_r, "p2_rd": 60.0, "p1_won": won.astype(int)})
    rated.loc[0, "date"] = pd.Timestamp("2023-01-01")                 # data start well before: nobody is "early"
    first = pd.DataFrame({"date": rated.date.to_numpy(), "num_entrants": 32 * 2.0 ** size},
                         index=pd.Index(rated.p1_id, name="player_id"))
    pr = B.fit_newcomer_prior(rated, first, before="2030-01-01")
    assert pr["intercept"] == pytest.approx(1200, abs=25) and pr["per_doubling"] == pytest.approx(25, abs=8)
