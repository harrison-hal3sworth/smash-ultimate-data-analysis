# Contains Claude generated code

"""Double-elimination bracket: layout, byes, placements, prediction and simulation."""
from collections import Counter

import numpy as np
import pytest

import bracket as br


def skill_matrix(n, spread=1.0):
    """P[i, j] for players whose strength falls with seed (seed 1 strongest)."""
    s = -spread * np.arange(n)
    P = 1 / (1 + np.exp(-(s[:, None] - s[None, :])))
    np.fill_diagonal(P, 0.5)
    return P


def test_bracket_order_is_the_standard_seeding():
    assert br.bracket_order(8) == [1, 8, 4, 5, 2, 7, 3, 6]
    order = br.bracket_order(16)
    assert sorted(order) == list(range(1, 17))
    assert all(a + b == 17 for a, b in zip(order[::2], order[1::2]))     # 1 v 16, 8 v 9, ...


@pytest.mark.parametrize("n", list(range(2, 71)))
def test_every_player_gets_a_valid_placement(n):
    b = br.build(n)
    res, place = br.predict(b, skill_matrix(n))
    assert (place >= 1).all() and (place <= n).all()
    c = Counter(place.tolist())
    assert c[1] == 1 and c[2] == 1
    # players sharing a placement p: exactly the players tied there, and the next placement skips them
    for p, k in c.items():
        assert all(c.get(q, 0) == 0 for q in range(p + 1, p + k))


@pytest.mark.parametrize("n", [2, 3, 5, 8, 13, 16, 24, 33, 64])
def test_favourites_win_when_skill_falls_with_seed(n):
    b = br.build(n)
    res, place = br.predict(b, skill_matrix(n, spread=2.0))
    assert place[0] == 1 and place[1] == 2
    assert res["GF2"] is None                                   # no bracket reset: the favourite won GF
    # nobody is ever eliminated before playing two real matches (double elimination)
    losses = Counter(r["loser"] for r in res.values() if r and not r["bye"])
    assert all(v <= 2 for v in losses.values())


def test_standard_placements_for_eight_players():
    b = br.build(8)
    _, place = br.predict(b, skill_matrix(8, spread=2.0))
    assert sorted(place.tolist()) == [1, 2, 3, 4, 5, 5, 7, 7]


def test_top_seeds_get_the_byes():
    b = br.build(6)
    res, _ = br.predict(b, skill_matrix(6))
    byes = [r["winner"] for r in res.values() if r and r["bye"] and b.matches]
    assert {0, 1} <= set(byes)                                  # seeds 1 and 2 skip winners round 1


def test_bracket_reset_is_played_when_the_losers_side_player_wins_the_grand_final():
    b = br.build(8)
    P = skill_matrix(8, spread=2.0)
    meetings = []

    def decide(i, j):                       # favourites win, except seed 2 beats seed 1 in their 2nd meeting
        if {i, j} == {0, 1}:
            meetings.append(1)
            if len(meetings) == 2:
                return 1, P[1, 0]
        return (i, P[i, j]) if P[i, j] >= 0.5 else (j, P[j, i])
    res, place = br._play(b, decide)
    assert res["GF"]["winner"] == 1 and res["GF2"] is not None   # seed 2 won GF from losers: reset
    assert res["GF2"]["winner"] == 0 and place[0] == 1 and place[1] == 2


def test_no_reset_when_the_winners_side_player_wins():
    b = br.build(8)
    res, _ = br.predict(b, skill_matrix(8, spread=2.0))
    assert res["GF"]["winner"] == 0 and res["GF2"] is None


def test_simulation_probabilities_are_consistent():
    n = 12
    b = br.build(n)
    odds = br.simulate(b, skill_matrix(n, spread=0.7), n_sims=800, seed=1)
    assert odds["win"].sum() == pytest.approx(1.0)
    assert odds["top8"].sum() == pytest.approx(8.0)
    assert odds["win"][0] == odds["win"].max()
    assert np.all(np.diff(odds["avg_place"][:6]) > -0.5)        # roughly increasing with seed


def test_coin_flip_field_is_roughly_fair():
    n = 8
    P = np.full((n, n), 0.5)
    odds = br.simulate(br.build(n), P, n_sims=4000, seed=2)
    assert odds["win"].max() < 0.18 and odds["win"].min() > 0.08


def test_svg_and_match_table_cover_every_real_match():
    n = 10
    b = br.build(n)
    res, _ = br.predict(b, skill_matrix(n))
    names = [f"P{i + 1}" for i in range(n)]
    rows = br.match_table(b, res, names)
    played = [m for m, r in res.items() if r and not r["bye"]]
    assert len(rows) == len(played) == 2 * n - 2               # double elimination, no reset
    svgs = [br.to_svg(b, res, names, part) for part in ("winners", "losers", "final")]
    assert all(s.startswith("<svg") for s in svgs)
    assert sum(s.count('class="bx"') for s in svgs) == len(played)
    assert "P1" in svgs[0] and "Grand final" in svgs[2]


def test_top8_view_and_highlight():
    n = 32
    b = br.build(n)
    res, _ = br.predict(b, skill_matrix(n))
    names = [f"P{i + 1}" for i in range(n)]
    full, top = br.to_svg(b, res, names, "winners"), br.to_svg(b, res, names, "winners", top8_only=True)
    assert top.count('class="bx"') == 3                         # winners semis x2 + winners final
    assert full.count('class="bx"') == 31
    hl = br.to_svg(b, res, names, "winners", highlight=0)
    assert hl.count('class="hl"') == 5                          # seed 1 plays every winners round
    assert br.to_svg(b, res, ["<b>"] * n, "winners").count("&lt;b&gt;") > 0   # tags are escaped


def test_page_and_size_helpers():
    b = br.build(6)
    res, _ = br.predict(b, skill_matrix(6))
    svg = br.to_svg(b, res, [f"P{i}" for i in range(6)], "winners")
    w, h = br.svg_size(svg)
    assert w > 0 and h > 0 and br.svg_size("") == (0, 0)
    doc = br.page([("Winners", svg), ("Losers", "")], "Test <event>")
    assert doc.startswith("<!DOCTYPE html>") and "Test &lt;event&gt;" in doc and "Losers" not in doc
    assert br.pct(0.999) == ">99%" and br.pct(0.001) == "<1%" and br.pct(0.62) == "62%"
