# Contains Claude generated code

"""Cleaning judgment calls (clean.load_clean arguments) and the PCS helpers in src/pcs.py."""
import numpy as np
import pandas as pd
import pytest

import clean
import pcs


# ── cleaning judgment calls ──

def _raw():
    sets = pd.DataFrame({
        "event_id": [1, 1, 2, 2, 3],
        "set_id": [10, 11, 20, 21, 30],
        "status": ["complete"] * 5,
        "p1_id": [100, 101, 100, 101, 100], "p2_id": [200, 201, 200, 201, 200],
        "winner_id": [100, 201, 200, 101, 100],
        "has_games": [True, True, True, False, True], "has_chars": [True, True, True, False, True],
        "display_score": ["A 2 - B 1", "C 0 - D 2", "A 0 - B 2", "C 2 - D 0", "A 2 - B 0"],
        "date": ["2020-05-01", "2020-05-01", "2023-03-01", "2023-03-01", "2024-01-01"],
        "num_entrants": [40, 40, 100, 100, 70],
        "tournament_id": [7, 7, 8, 8, 9],
    })
    games = pd.DataFrame({
        "event_id": [1, 1, 1, 1, 1, 2, 2, 3, 3, 3],
        "set_id": [10, 10, 10, 11, 11, 20, 20, 30, 30, 30],
        "game_num": [1, 2, 3, 1, 2, 1, 2, 1, 2, 12],          # set 30 has an impossible game number
        "p1_id": [100] * 3 + [101] * 2 + [100] * 2 + [100] * 3, "p1_tag": ["A"] * 10,
        "p1_char": ["Steve"] * 10,
        "p2_id": [200] * 3 + [201] * 2 + [200] * 2 + [200] * 3, "p2_tag": ["B"] * 10,
        "p2_char": ["Fox"] * 10,
        "winner_id": [100, 200, 100, 201, 201, 200, 200, 100, 100, 100],
        "stage": [None] * 10, "round": ["W1"] * 10, "tournament_name": ["T"] * 10,
    })
    games = games.merge(sets[["set_id", "date", "num_entrants"]], on="set_id")
    return sets, games


def test_defaults_match_the_original_rules():
    d = clean.load_clean(data=_raw())
    assert set(d["games"].set_id) == {10, 11, 20}               # set 30 dropped whole (bad game number)


def test_min_entrants_and_since():
    assert set(clean.load_clean(data=_raw(), min_entrants=64)["games"].set_id) == {20}
    assert set(clean.load_clean(data=_raw(), since="2021-12-02")["games"].set_id) == {20}


def test_min_char_share_drops_events_that_rarely_report():
    # event 2 reports characters for 1 of its 2 sets (50%)
    assert 20 not in set(clean.load_clean(data=_raw(), min_char_share=0.8)["games"].set_id)
    assert 20 in set(clean.load_clean(data=_raw(), min_char_share=0.5)["games"].set_id)


def test_bad_game_numbers_drop_only_the_game():
    g = clean.load_clean(data=_raw(), bad_game_numbers="drop_game")["games"]
    assert sorted(g[g.set_id == 30].game_num) == [1, 2]
    with pytest.raises(ValueError):
        clean.load_clean(data=_raw(), bad_game_numbers="nonsense")


def test_complete_sets_only():
    sets, games = _raw()
    games = games[~((games.set_id == 10) & (games.game_num == 3))]      # set 10 now has 2 of its 3 games
    g = clean.load_clean(data=(sets, games), complete_sets_only=True)["games"]
    assert 10 not in set(g.set_id) and {11, 20} <= set(g.set_id)


def test_games_played_parses_the_score():
    s = pd.Series(["Goose 3 - Yozuli 2", "NU | Donny D 2 - BHOP | Sickfit 1", "Wo-Chien 1 - Rob 2",
                   "Team 3 - 0 | X 2 - Y 0", "DQ"])
    assert clean.games_played(s).tolist()[:4] == [5, 3, 3, 2] and np.isnan(clean.games_played(s).iloc[4])


def test_every_judgment_call_has_a_default_and_an_alternative():
    for name, (default, alt) in clean.JUDGMENT_CALLS.items():
        assert default != alt
        clean.load_clean(data=_raw(), **{name: alt})                   # every alternative runs


# ── PCS helpers ──

def test_echo_fighters_map_to_the_tier_list_entries():
    t = pcs.load_tier_list()
    assert len(t) == 82
    for c in ["Daisy", "Dark Samus", "Dark Pit", "Richter", "Simon Belmont", "Pyra & Mythra", "Rosalina", "Steve"]:
        assert pcs.to_tier(c) in t.index


def test_fit_strengths_recovers_known_strengths():
    rng = np.random.default_rng(0)
    n = 60_000
    chars = np.array(["A", "B", "C"])
    true = {"A": 0.3, "B": 0.0, "C": -0.3}
    c1, c2 = rng.choice(chars, n), rng.choice(chars, n)
    keep = c1 != c2
    d = pd.DataFrame({"c1": c1[keep], "c2": c2[keep], "rdiff": rng.normal(0, 1, keep.sum())})
    z = 0.8 * d.rdiff + d.c1.map(true) - d.c2.map(true)
    d["y"] = (rng.random(len(d)) < 1 / (1 + np.exp(-z))).astype(float)
    s, beta = pcs.fit_strengths(d, lam=1.0, return_beta=True)
    assert beta == pytest.approx(0.8, abs=0.05)
    assert s["A"] - s["C"] == pytest.approx(0.6, abs=0.06)
    assert list(s.sort_values().index) == ["C", "B", "A"]


def test_player_cap_weights():
    d = pd.DataFrame({"pa": [1] * 4 + [2], "c1": ["A"] * 5, "pb": [3] * 5, "c2": ["B"] * 5})
    w = pcs.player_cap_weights(d, cap=2)
    # player 1 on A has 4 games -> weight 0.5 each; player 3 on B has 5 games -> 0.4 each
    assert w[0] == pytest.approx(0.5 * 0.4) and w[4] == pytest.approx(1.0 * 0.4)


def test_event_bootstrap_resamples_whole_events():
    d = pd.DataFrame({"event_id": [1, 1, 1, 2, 3], "x": [1, 1, 1, 2, 3]})
    sizes = pcs.event_bootstrap(d, lambda b: b.groupby("event_id").size().to_dict(), n_boot=20, seed=1)
    for s in sizes:                                            # event 1 always comes with all 3 of its rows
        assert s.get(1, 3) % 3 == 0


def test_bh_matches_the_textbook_procedure():
    p = np.array([0.01, 0.04, 0.03, 0.20])
    q = pcs.bh(p)
    # sorted p 0.01, 0.03, 0.04, 0.20 -> p*n/rank 0.04, 0.06, 0.0533, 0.20 -> running min from the top
    assert q == pytest.approx([0.04, 0.16 / 3, 0.16 / 3, 0.20])
    assert (pcs.bh(np.array([0.5])) == 0.5).all()


def test_raw_win_rates():
    d = pd.DataFrame({"c1": ["A", "A", "B"], "c2": ["B", "C", "C"], "y": [1, 0, 1]})
    wr = pcs.raw_win_rates(d)
    assert wr["A"] == 0.5 and wr["B"] == 0.5 and wr["C"] == 0.5
