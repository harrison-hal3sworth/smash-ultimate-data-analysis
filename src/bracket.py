# Contains Claude generated code

"""
bracket.py  —  predicted double-elimination bracket from an auto-seeding.

    from bracket import build, predict, simulate, to_svg
    b = build(n_players)                 # standard start.gg-style layout, byes for top seeds
    res = predict(b, P)                  # most likely result of every match (P from seeder)
    odds = simulate(b, P, n_sims=2000)   # chance each player wins / makes top 8 / avg placement
    svg = to_svg(b, res, names, part="winners")

Players are referred to by their index in the seeding (0 = seed 1). P[i, j] is the chance
player i beats player j in a set, as returned by seeder.pairwise_set_probs (reordered to seeds).
"""

from dataclasses import dataclass, field
import html
import math

import numpy as np


# ── layout ─────────────────────────────────────────────────────────────

def bracket_order(size: int) -> list[int]:
    """Seed numbers (1-based) in bracket order for a power-of-two size: 1 v 8, 4 v 5, 2 v 7, 3 v 6 ..."""
    order = [1]
    while len(order) < size:
        n = 2 * len(order)
        order = [s for x in order for s in (x, n + 1 - x)]
    return order


@dataclass
class Match:
    id: str                      # "W1-3", "L2-1", "GF", "GF2"
    side: str                    # "W" winners, "L" losers, "GF" grand final
    round: int                   # 1-based within its side
    slot: int                    # 0-based position within its round
    sources: list                # two of: ("seed", i) | ("win", match_id) | ("lose", match_id)
    feeders: list = field(default_factory=list)   # same-side matches feeding it (for drawing lines)


@dataclass
class Bracket:
    n: int                       # players
    size: int                    # bracket size (power of two)
    matches: dict                # id -> Match, in play order
    w_rounds: int
    l_rounds: int


def round_name(side: str, rnd: int, b: Bracket) -> str:
    if side == "GF":
        return "Grand final"
    if side == "W":
        left = b.w_rounds - rnd
        return {0: "Winners final", 1: "Winners semis", 2: "Winners quarters"}.get(left, f"Winners round {rnd}")
    left = b.l_rounds - rnd
    return {0: "Losers final", 1: "Losers semis", 2: "Losers quarters"}.get(left, f"Losers round {rnd}")


def build(n: int) -> Bracket:
    """Double-elimination bracket for n players (n >= 2). Seeds beyond n are byes."""
    if n < 2:
        raise ValueError("need at least 2 players")
    k = max(1, math.ceil(math.log2(n)))
    size = 2 ** k
    seats = [s - 1 if s <= n else None for s in bracket_order(size)]   # 0-based player index or bye
    M: dict[str, Match] = {}

    def add(m: Match):
        M[m.id] = m

    # winners bracket
    w = {1: []}
    for j in range(size // 2):
        a, b_ = seats[2 * j], seats[2 * j + 1]
        m = Match(f"W1-{j + 1}", "W", 1, j, [("seed", a), ("seed", b_)])
        w[1].append(m)
    l: dict[int, list[Match]] = {}
    lr = 0

    def w_round(r):
        w[r] = []
        for j in range(len(w[r - 1]) // 2):
            f1, f2 = w[r - 1][2 * j], w[r - 1][2 * j + 1]
            w[r].append(Match(f"W{r}-{j + 1}", "W", r, j, [("win", f1.id), ("win", f2.id)], [f1.id, f2.id]))

    def drop_order(losers: list, r: int) -> list:
        # vary the order in which winners-bracket losers drop, so early rematches are avoided
        if r % 2 == 0:
            return losers[::-1]
        h = len(losers) // 2
        return losers[h:] + losers[:h] if h else losers

    for m in w[1]:
        add(m)
    if k == 1:                               # 2 players: winners final straight into grand final
        lf = None
    else:
        # losers round 1: losers of winners round 1, paired
        lr = 1
        l[1] = [Match(f"L1-{j + 1}", "L", 1, j, [("lose", w[1][2 * j].id), ("lose", w[1][2 * j + 1].id)])
                for j in range(len(w[1]) // 2)]
        for r in range(2, k + 1):
            w_round(r)
            for m in w[r]:
                add(m)
            if r == 2:
                for m in l[1]:
                    add(m)
            # drop-in round: losers-bracket survivors vs this round's winners-bracket losers
            lr += 1
            drops = drop_order([("lose", m.id) for m in w[r]], r)
            l[lr] = [Match(f"L{lr}-{j + 1}", "L", lr, j, [("win", p.id), drops[j]], [p.id])
                     for j, p in enumerate(l[lr - 1])]
            for m in l[lr]:
                add(m)
            # consolidation round: pair the survivors (not after the winners final)
            if r < k:
                lr += 1
                prev = l[lr - 1]
                l[lr] = [Match(f"L{lr}-{j + 1}", "L", lr, j, [("win", prev[2 * j].id), ("win", prev[2 * j + 1].id)],
                               [prev[2 * j].id, prev[2 * j + 1].id]) for j in range(len(prev) // 2)]
                for m in l[lr]:
                    add(m)
        lf = l[lr][0]
    if k == 1:
        add(Match("GF", "GF", 1, 0, [("win", "W1-1"), ("lose", "W1-1")]))
        # with two players the "losers champion" is simply the loser of the only winners match
    else:
        add(Match("GF", "GF", 1, 0, [("win", w[k][0].id), ("win", lf.id)], [w[k][0].id, lf.id]))
    add(Match("GF2", "GF", 2, 0, [("win", "GF"), ("lose", "GF")], ["GF"]))   # bracket reset, if needed
    return Bracket(n, size, M, k, lr)


# ── playing the bracket ────────────────────────────────────────────────

def _play(b: Bracket, decide) -> tuple[dict, np.ndarray]:
    """Run the bracket once. decide(i, j) -> (winner, p_of_that_result).
    Returns (results by match id, placement per player)."""
    res, win, lose = {}, {}, {}
    placement = np.zeros(b.n, dtype=int)
    alive = b.n
    pending_elim = []
    current_round = None

    def who(src):
        kind, x = src
        if kind == "seed":
            return x
        return (win if kind == "win" else lose).get(x)

    def flush():
        nonlocal alive, pending_elim
        if pending_elim:
            alive -= len(pending_elim)
            for p in pending_elim:
                placement[p] = alive + 1
            pending_elim = []

    for mid, m in b.matches.items():
        rnd = (m.side, m.round)
        if rnd != current_round:
            flush()
            current_round = rnd
        if mid == "GF2":
            gf = res["GF"]
            if gf["winner"] == gf["players"][0]:      # winners-bracket champion won: no reset
                res[mid] = None
                continue
        a, c = who(m.sources[0]), who(m.sources[1])
        if mid == "GF" and b.w_rounds == 1:           # 2-player event: loser of W1 comes back for the final
            c = lose.get("W1-1")
        if a is None and c is None:
            res[mid] = None
            win[mid] = lose[mid] = None
            continue
        if a is None or c is None:                    # bye: the other player goes through, no match played
            p = a if c is None else c
            res[mid] = {"players": (a, c), "winner": p, "loser": None, "p": None, "bye": True}
            win[mid], lose[mid] = p, None
            continue
        wnr, pw = decide(a, c)
        lsr = c if wnr == a else a
        res[mid] = {"players": (a, c), "winner": wnr, "loser": lsr, "p": pw, "bye": False}
        win[mid], lose[mid] = wnr, lsr
        if m.side == "L":
            pending_elim.append(lsr)
        if mid == "GF2" or (mid == "GF" and wnr == a):
            flush()
            placement[lsr], placement[wnr] = 2, 1
            alive = 0
    return res, placement


def predict(b: Bracket, P: np.ndarray) -> tuple[dict, np.ndarray]:
    """Most likely bracket: the favourite wins every match."""
    def decide(i, j):
        return (i, P[i, j]) if P[i, j] >= 0.5 else (j, P[j, i])
    return _play(b, decide)


def simulate(b: Bracket, P: np.ndarray, n_sims: int = 2000, seed: int = 0) -> dict:
    """Monte Carlo over the whole bracket. Returns per-player arrays: win, top8, avg placement."""
    rng = np.random.default_rng(seed)
    places = np.zeros((n_sims, b.n), dtype=int)
    for s in range(n_sims):
        u = rng.random(len(b.matches) + 2)
        it = iter(u)

        def decide(i, j):
            return (i, P[i, j]) if next(it) < P[i, j] else (j, P[j, i])
        places[s] = _play(b, decide)[1]
    return {"win": (places == 1).mean(0), "top8": (places <= 7).mean(0), "avg_place": places.mean(0)}


# ── drawing ────────────────────────────────────────────────────────────

def pct(p: float) -> str:
    return "<1%" if p < 0.005 else ">99%" if p > 0.995 else f"{p:.0%}"


def svg_size(svg: str) -> tuple[int, int]:
    """(width, height) of an SVG made by to_svg; (0, 0) for an empty one."""
    import re
    m = re.search(r'width="(\d+)" height="(\d+)"', svg)
    return (int(m.group(1)), int(m.group(2))) if m else (0, 0)


def page(parts: list[tuple[str, str]], title: str) -> str:
    """Self-contained HTML page with the bracket parts, for download."""
    body = "".join(f"<h2>{html.escape(h)}</h2>{s}" for h, s in parts if s)
    return (f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>{html.escape(title)}</title>"
            "<style>body{margin:24px;background:#f6f7f9;font-family:system-ui,-apple-system,'Segoe UI',sans-serif}"
            "h1{font-size:20px}h2{font-size:15px;margin:28px 0 8px}</style></head>"
            f"<body><h1>{html.escape(title)}</h1>{body}</body></html>")

BOX_W, ROW_H, GAP_Y, GAP_X, HEAD = 190, 20, 14, 46, 28


def _layout(b: Bracket, side: str, rounds: list[int]) -> dict:
    """y-centre of every match on one side: first shown round evenly spaced, later rounds centred
    on the matches feeding them (or level with the single feeder in a losers drop-in round)."""
    ms = [m for m in b.matches.values() if m.side == side and m.round in rounds]
    y = {}
    unit = 2 * ROW_H + GAP_Y
    for m in ms:
        fs = [f for f in m.feeders if f in y]
        y[m.id] = sum(y[f] for f in fs) / len(fs) if fs else HEAD + unit * (m.slot + 0.5)
    return y


def visible(res: dict, mid: str) -> bool:
    r = res.get(mid)
    return r is not None and not r.get("bye")


def to_svg(b: Bracket, res: dict, names: list[str], part: str = "winners", highlight: int | None = None,
           top8_only: bool = False) -> str:
    """SVG of one part of the predicted bracket: 'winners', 'losers' or 'final'."""
    if part == "final":
        ids = [i for i in ("GF", "GF2") if visible(res, i)]
        rounds_side = [("GF", [1, 2])]
    else:
        side = "W" if part == "winners" else "L"
        n_rounds = b.w_rounds if side == "W" else b.l_rounds
        rounds = list(range(1, n_rounds + 1))
        if top8_only:
            per_round = {r: sum(1 for m in b.matches.values() if m.side == side and m.round == r) for r in rounds}
            first = next(r for r in rounds if per_round[r] <= 2)
            rounds = [r for r in rounds if r >= first]
        # drop leading rounds that are all byes (e.g. 5 players in an 8-bracket losers round 1)
        while rounds and not any(visible(res, m.id) for m in b.matches.values()
                                 if m.side == side and m.round == rounds[0]):
            rounds = rounds[1:]
        rounds_side = [(side, rounds)]
    side, rounds = rounds_side[0]
    if part == "final":
        ys = {i: HEAD + (2 * ROW_H + GAP_Y) * 0.5 for i in ids}
        cols = {i: n for n, i in enumerate(ids)}
    else:
        ys = _layout(b, side, rounds)
        cols = {m.id: rounds.index(m.round) for m in b.matches.values() if m.id in ys}
    shown = [i for i in ys if visible(res, i)]
    if not shown:
        return ""
    width = (max(cols[i] for i in shown) + 1) * (BOX_W + GAP_X)
    height = max(ys[i] for i in shown) + ROW_H + GAP_Y + 10
    esc = html.escape
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width:.0f}" height="{height:.0f}" '
           f'viewBox="0 0 {width:.0f} {height:.0f}" font-family="system-ui, -apple-system, Segoe UI, sans-serif" '
           f'font-size="12">',
           "<style>.bx{fill:#fff;stroke:#c9ced6}.hl .bx{stroke:#2563eb;stroke-width:2}"
           ".w{font-weight:600;fill:#111827}.l{fill:#6b7280}.sd{fill:#9ca3af;font-size:10px}"
           ".pc{fill:#2563eb;font-size:11px;font-weight:600}.hd{fill:#374151;font-size:12px;font-weight:600}"
           ".ln{stroke:#c9ced6;fill:none}.hl-ln{stroke:#2563eb;stroke-width:2;fill:none}</style>"]
    # round headings
    if part == "final":
        for i in ids:
            out.append(f'<text class="hd" x="{cols[i] * (BOX_W + GAP_X)}" y="16">'
                       f'{"Grand final" if i == "GF" else "Grand final reset"}</text>')
    else:
        for r in rounds:
            if any(i in shown for i in ys if b.matches[i].round == r):
                out.append(f'<text class="hd" x="{rounds.index(r) * (BOX_W + GAP_X)}" y="16">'
                           f'{esc(round_name(side, r, b))}</text>')
    # connector lines
    for i in shown:
        m = b.matches[i]
        for f in m.feeders:
            if f in shown and part != "final":
                x0 = cols[f] * (BOX_W + GAP_X) + BOX_W
                x1 = cols[i] * (BOX_W + GAP_X)
                xm = (x0 + x1) / 2
                on_path = highlight is not None and res[f]["winner"] == highlight and highlight in res[i]["players"]
                out.append(f'<path class="{"hl-ln" if on_path else "ln"}" '
                           f'd="M{x0},{ys[f]:.1f} H{xm} V{ys[i]:.1f} H{x1}"/>')
    # match boxes
    for i in shown:
        r = res[i]
        x, yc = cols[i] * (BOX_W + GAP_X), ys[i]
        hl = highlight is not None and highlight in r["players"]
        out.append(f'<g class="{"hl" if hl else ""}"><rect class="bx" x="{x}" y="{yc - ROW_H:.1f}" '
                   f'width="{BOX_W}" height="{2 * ROW_H}" rx="4"/>')
        out.append(f'<line class="ln" x1="{x}" x2="{x + BOX_W}" y1="{yc:.1f}" y2="{yc:.1f}"/>')
        for row, p in enumerate(r["players"]):
            ty = yc - ROW_H + 14 + row * ROW_H
            is_w = p == r["winner"]
            name = names[p] if len(names[p]) <= 18 else names[p][:17] + "…"
            out.append(f'<text class="sd" x="{x + 6}" y="{ty:.1f}">{p + 1}</text>'
                       f'<text class="{"w" if is_w else "l"}" x="{x + 28}" y="{ty:.1f}">{esc(name)}</text>')
            if is_w:
                out.append(f'<text class="pc" x="{x + BOX_W - 6}" y="{ty:.1f}" text-anchor="end">{pct(r["p"])}</text>')
        out.append("</g>")
    out.append("</svg>")
    return "".join(out)


def match_table(b: Bracket, res: dict, names: list[str]) -> list[dict]:
    """Every predicted match as rows (for a CSV download)."""
    rows = []
    for mid, m in b.matches.items():
        r = res.get(mid)
        if not r or r.get("bye"):
            continue
        a, c = r["players"]
        rows.append({"match": mid, "round": round_name(m.side, m.round, b) if mid != "GF2" else "Grand final reset",
                     "seed_a": a + 1, "player_a": names[a], "seed_b": c + 1, "player_b": names[c],
                     "predicted_winner": names[r["winner"]], "win_chance": round(float(r["p"]), 3)})
    return rows
