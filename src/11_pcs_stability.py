# Contains Claude generated code

"""
11_pcs_stability.py  —  PCS checks on the character results (Veridical Data Science, ch. 1, 5, 6).

    python src/11_pcs_stability.py      (~40 min; needs data/processed and data/models;
                                          run step 10 first to reuse its bootstrap)

Writes reports/pcs_stability.md and reports/tables/pcs_*.csv.

1. Stability to cleaning judgment calls: every combination of the five calls in clean.JUDGMENT_CALLS
   (32 cleaned datasets), plus a preprocessing call (capping each player's weight).
2. Stability to algorithm choices: raw win rates, ridge penalties, the main step-05 model, Elo instead
   of Glicko-2, and per-player terms instead of ratings.
3. Stability to data perturbations: summary of the event bootstrap from step 10.
4. Representativeness: do the sets that report characters differ from those that don't?
5. Predictability: 2024 strengths vs 2025 games, and a negative control with shuffled characters.
"""

from itertools import product
import gc
import pickle
from pathlib import Path
import json
import sys
import time

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import kendalltau, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import clean  # noqa: E402
import pcs  # noqa: E402

ROOT = pcs.ROOT
REPORTS, TABLES = ROOT / "reports", ROOT / "reports" / "tables"
TEST_FROM = pd.Timestamp("2026-01-01")
SEED = 534
t0 = time.time()


def log(msg):
    print(f"[{time.time() - t0:6.0f}s] {msg}", flush=True)


def heldout_gain(d, ents=None):
    """Log-loss on 2026 games: ratings only minus ratings + character strengths (fit before 2026).
    > 0 means characters improve predictions of future games."""
    tr, te = d[d.date < TEST_FROM], d[d.date >= TEST_FROM]
    ents = ents or sorted(set(tr.c1) | set(tr.c2))
    te = te[te.c1.isin(ents) & te.c2.isin(ents)]
    y = te.y.to_numpy(float)
    b0 = pcs.fit_logit(sparse.csr_matrix(tr.rdiff.to_numpy()[:, None]), tr.y.to_numpy(float), np.zeros(1))
    s, beta = pcs.fit_strengths(tr, ents, return_beta=True)
    z0 = b0[0] * te.rdiff.to_numpy()
    z1 = beta * te.rdiff.to_numpy() + s.reindex(te.c1).to_numpy() - s.reindex(te.c2).to_numpy()
    ll = lambda z: float(np.mean(np.logaddexp(0, z) - y * z))
    return ll(z0) - ll(z1), ll(z0), ll(z1), len(te)


# ── 1. cleaning judgment calls ─────────────────────────────────────────

def judgment_grid(raw, rated, tier, s_ref):
    log("1. judgment-call grid")
    names = list(clean.JUDGMENT_CALLS)
    rows = []
    for combo in product([0, 1], repeat=len(names)):
        kw = {n: clean.JUDGMENT_CALLS[n][c] for n, c in zip(names, combo)}
        d0 = clean.load_clean(ROOT, data=raw, **kw)
        d = pcs.prep(d0["games"], rated)
        ents = sorted(set(d.c1) | set(d.c2))
        s = pcs.fit_strengths(d, ents)
        gain, *_ = heldout_gain(d)
        rows.append({**{n: str(kw[n]) for n in names}, "n_changed": sum(combo), "games": len(d),
                     "rho_vs_main_analysis": pcs.spearman(s, s_ref), "rho_vs_experts": pcs.spearman(s, -tier.rank_2026),
                     "heldout_gain": gain, "top5": ", ".join(s.sort_values(ascending=False).index[:5])})
        log(f"   {sum(combo)} changed, {len(d):,} games: rho experts {rows[-1]['rho_vs_experts']:.3f}, gain {gain:.4f}")
        del d0, d
        gc.collect()
        pd.DataFrame(rows).to_csv(TABLES / "pcs_judgment_calls.csv", index=False)    # saved as it goes
    g = pd.DataFrame(rows)
    g.to_csv(TABLES / "pcs_judgment_calls.csv", index=False)
    return g


# ── 2. algorithm choices ───────────────────────────────────────────────

def elo_rated(rated, k=32.0):
    """Plain Elo (K=32, everyone starts at 1500, no uncertainty) as an alternative skill measure,
    in the same columns as sets_rated so prep() can use it unchanged."""
    s = rated.sort_values("date", kind="stable")
    ids = pd.unique(np.r_[s.p1_id.to_numpy(), s.p2_id.to_numpy()])
    pos = {p: i for i, p in enumerate(ids)}
    a = s.p1_id.map(pos).to_numpy(); b = s.p2_id.map(pos).to_numpy(); won = s.p1_won.to_numpy(float)
    r = np.full(len(ids), 1500.0)
    ra, rb = np.empty(len(s)), np.empty(len(s))
    for i in range(len(s)):                              # ~2.8M sets; sequential by nature
        x, y_ = a[i], b[i]
        ra[i], rb[i] = r[x], r[y_]
        e = 1 / (1 + 10 ** ((r[y_] - r[x]) / 400))
        r[x] += k * (won[i] - e); r[y_] -= k * (won[i] - e)
    out = s.copy()
    out["p1_r"], out["p2_r"], out["p1_rd"], out["p2_rd"] = ra, rb, 0.0, 0.0
    return out


def player_effects_strengths(d, ents, lam_c=10.0, lam_p=1.0, min_games=20):
    """Skill measured by a separate term per player (fitted jointly) instead of the rating."""
    n = pd.concat([d.pa, d.pb]).value_counts()
    keep = n[n >= min_games].index
    pidx = {p: i for i, p in enumerate(keep)}
    X = pcs.design(d, ents)[:, 1:]                       # drop the rating-gap column
    ka = d.pa.map(pidx).to_numpy(float); kb = d.pb.map(pidx).to_numpy(float)
    rows = np.arange(len(d)); ma, mb = ~np.isnan(ka), ~np.isnan(kb)
    P = sparse.csr_matrix((np.r_[np.ones(ma.sum()), -np.ones(mb.sum())],
                           (np.r_[rows[ma], rows[mb]], np.r_[ka[ma], kb[mb]].astype(int))), shape=(len(d), len(keep)))
    b = pcs.fit_logit(sparse.hstack([X, P]).tocsr(), d.y.to_numpy(float),
                      np.r_[np.full(len(ents), lam_c), np.full(len(keep), lam_p)])
    s = pd.Series(b[:len(ents)], index=ents)
    usage = pd.concat([d.c1, d.c2]).value_counts().reindex(ents).fillna(0)
    return s - np.average(s, weights=usage), len(keep)


def algorithms(d, d0, rated, tier, s_ref):
    log("2. algorithm choices")
    ents = sorted(tier.index)
    res = {}
    res["Raw win rate (no skill adjustment)"] = pcs.raw_win_rates(d).reindex(ents)
    for lam in (1.0, 10.0, 100.0):
        res[f"Ridge, penalty {lam:g}" + (" (main PCS analysis)" if lam == 10 else "")] = pcs.fit_strengths(d, ents, lam)
    for cap in (50, 20):
        res[f"Ridge, each player capped at {cap} games per character"] = pcs.fit_strengths(
            d, ents, 10.0, weights=pcs.player_cap_weights(d, cap))
    m = json.loads((ROOT / "data" / "models" / "matchup_model.json").read_text())
    full = pd.Series(m["strength"])
    res["Main step-05 model (with matchup + player-on-character terms)"] = full.groupby(full.index.map(pcs.to_tier)).mean()
    g = d0["games"]
    res["Game 1 only (characters chosen before any counterpick)"] = pcs.fit_strengths(pcs.prep(g[g.game_num == 1], rated), ents)
    pg = d0["pg"]
    share = pg.groupby(["player_id", "char"]).size()
    share = share / share.groupby(level=0).transform("sum")
    multi = share.groupby(level=0).max()
    multi = set(multi[multi <= 0.8].index)                # players with no character above 80% of their games
    res[f"Only games between multi-character players ({len(multi):,} players)"] = pcs.fit_strengths(
        d[d.pa.isin(multi) & d.pb.isin(multi)], ents)
    log("   Elo instead of Glicko-2")
    de = pcs.prep(d0["games"], elo_rated(rated))
    res["Skill = plain Elo instead of Glicko-2"] = pcs.fit_strengths(de, ents)
    log("   per-player terms instead of ratings")
    sp, n_p = player_effects_strengths(d, ents)
    res[f"Skill = a fitted term per player ({n_p:,} players) instead of ratings"] = sp
    rows = [{"method": k, "rho_vs_main_analysis": pcs.spearman(v, s_ref), "rho_vs_experts": pcs.spearman(v, -tier.rank_2026),
             "top5": ", ".join(v.sort_values(ascending=False).index[:5])} for k, v in res.items()]
    a = pd.DataFrame(rows)
    a.to_csv(TABLES / "pcs_algorithms.csv", index=False)
    pd.DataFrame(res).to_csv(TABLES / "pcs_algorithm_strengths.csv", index_label="character")
    return a


# ── 3. data perturbations (from step 10's bootstrap) ──────────────────

def bootstrap_summary(tier):
    f = TABLES / "expert_strength_bootstrap.csv"
    if not f.exists():
        return None
    S = pd.read_csv(f)
    ranks = S.rank(axis=1, ascending=False)
    width = ranks.quantile(0.975) - ranks.quantile(0.025)
    top10 = (ranks <= 10).mean().sort_values(ascending=False)
    rho_pairs = [pcs.spearman(S.iloc[i], S.iloc[j]) for i in range(0, len(S), 5) for j in range(i + 1, len(S), 7)]
    return dict(n=len(S), median_width=float(width.median()), max_width=float(width.max()),
                top10=top10[top10 >= 0.5], rho_pairs=float(np.median(rho_pairs)))


# ── 4. representativeness of character reporting ──────────────────────

def representativeness(d0, rated):
    log("4. who reports characters?")
    s = d0["sets"][["set_id", "event_id", "num_entrants", "year", "state", "has_chars"]]
    r = rated[["set_id", "p1_r", "p2_r", "p1_rd", "p2_rd", "p1_won", "p1_prior_sets", "p2_prior_sets"]]
    x = s.merge(r, on="set_id")
    x["has_chars"] = x.has_chars.astype(bool)
    x["mean_r"] = (x.p1_r + x.p2_r) / 2
    x["gap"] = (x.p1_r - x.p2_r).abs()
    x["favourite_won"] = np.where(x.p1_r >= x.p2_r, x.p1_won == 1, x.p1_won == 0)
    x["both_established"] = (x.p1_prior_sets >= 10) & (x.p2_prior_sets >= 10)
    g = x.groupby("has_chars")
    summ = pd.DataFrame({
        "sets": g.size(), "mean_player_rating": g.mean_r.mean(), "median_event_size": g.num_entrants.median(),
        "share_2024_on": g.year.apply(lambda y: (y >= 2024).mean()), "share_both_established": g.both_established.mean(),
        "favourite_win_rate": g.favourite_won.mean(),
    })
    # the key check: given the same rating gap, is the favourite equally likely to win in reported sets?
    x["gap_bin"] = pd.cut(x.gap, [0, 50, 100, 200, 400, 5000], include_lowest=True)
    est = x[x.both_established]
    by_gap = est.groupby(["gap_bin", "has_chars"], observed=True).favourite_won.mean().unstack()
    by_gap["sets_reported"] = est[est.has_chars].groupby("gap_bin", observed=True).size()
    top_states = x.groupby("state").has_chars.agg(["mean", "size"]).sort_values("size", ascending=False).head(10)
    summ.to_csv(TABLES / "pcs_reporting_summary.csv")
    by_gap.to_csv(TABLES / "pcs_reporting_by_gap.csv")
    return summ, by_gap, top_states


# ── 5. predictability ─────────────────────────────────────────────────

def predictability(d, tier):
    log("5. predictability: 2024 -> 2025, and a negative control")
    ents = sorted(tier.index)
    d24 = d[d.date.dt.year == 2024]; d25 = d[d.date.dt.year == 2025]
    s24, b24 = pcs.fit_strengths(d24, ents, return_beta=True)
    s25 = pcs.fit_strengths(d25, ents)
    y = d25.y.to_numpy(float)
    b0 = pcs.fit_logit(sparse.csr_matrix(d24.rdiff.to_numpy()[:, None]), d24.y.to_numpy(float), np.zeros(1))[0]
    ll = lambda z: float(np.mean(np.logaddexp(0, z) - y * z))
    z0 = b0 * d25.rdiff.to_numpy()
    z1 = b24 * d25.rdiff.to_numpy() + s24.reindex(d25.c1).to_numpy() - s24.reindex(d25.c2).to_numpy()
    acc = lambda z: float(np.mean((z > 0) == (y == 1)))
    gain_real, *_ = heldout_gain(d)
    # negative control: characters shuffled across games (keeps how often each is played, breaks any link to winning)
    rng = np.random.default_rng(SEED)
    gains_null = []
    for _ in range(5):
        dn = d.copy()
        perm = rng.permutation(len(dn))
        dn["c1"], dn["c2"] = dn.c1.to_numpy()[perm], dn.c2.to_numpy()[perm]
        dn = dn[dn.c1 != dn.c2]
        gains_null.append(heldout_gain(dn)[0])
    return dict(rho_24_25=pcs.spearman(s24, s25), ll0=ll(z0), ll1=ll(z1), acc0=acc(z0), acc1=acc(z1),
                n25=len(d25), gain_real=gain_real, gains_null=gains_null,
                rho24_experts=pcs.spearman(s24, -tier.rank_2026), rho25_experts=pcs.spearman(s25, -tier.rank_2026))


# ── report ─────────────────────────────────────────────────────────────

def write_report(g, a, bs, rep, pr, s_ref, tier):
    names = list(clean.JUDGMENT_CALLS)
    labels = {"min_entrants": "Events kept: 32+ entrants -> 64+", "since": "Years: all -> after final patch (Dec 2021)",
              "min_char_share": "Events: all -> 80%+ of sets report characters",
              "complete_sets_only": "Sets: partial character reports kept -> only fully reported",
              "bad_game_numbers": "Bad game numbers: drop the set -> drop only the game"}
    base = g[g.n_changed == 0].iloc[0]
    one = g[g.n_changed == 1]
    L = ["# PCS stability and predictability of the character results", "",
         f"Generated {time.strftime('%Y-%m-%d %H:%M')} by `src/11_pcs_stability.py`. "
         "Character strength = skill-adjusted log-odds per game (see `src/pcs.py`).", "",
         "## 1. Stability to cleaning judgment calls", "",
         "Every cleaning choice is an argument of `clean.load_clean()` (defaults = main analysis). "
         f"All {len(g)} combinations of the five alternatives were re-run from the raw tables.", "",
         "**One call changed at a time:**", "",
         "| Judgment call (default -> alternative) | Games | Ranking vs main analysis | Agreement with experts | Held-out gain from characters |",
         "| --- | --- | --- | --- | --- |",
         f"| None (main analysis) | {base.games:,} | 1.00 | {base.rho_vs_experts:.2f} | {base.heldout_gain:.4f} |"]
    for n in names:
        r = one[one[n] != str(clean.JUDGMENT_CALLS[n][0])].iloc[0]
        L.append(f"| {labels[n]} | {r.games:,} | {r.rho_vs_main_analysis:.2f} | {r.rho_vs_experts:.2f} | {r.heldout_gain:.4f} |")
    L += ["", f"**All {len(g)} combinations:** ranking vs main analysis {g.rho_vs_main_analysis.min():.2f} to "
          f"{g.rho_vs_main_analysis.max():.2f} (median {g.rho_vs_main_analysis.median():.2f}); agreement with experts "
          f"{g.rho_vs_experts.min():.2f} to {g.rho_vs_experts.max():.2f} (median {g.rho_vs_experts.median():.2f}); "
          f"held-out gain from characters {g.heldout_gain.min():.4f} to {g.heldout_gain.max():.4f}, "
          f"above zero in {int((g.heldout_gain > 0).sum())} of {len(g)}. Full grid: `reports/tables/pcs_judgment_calls.csv`.", "",
          "## 2. Stability to algorithm choices", "",
          "| Method | Ranking vs main analysis | Agreement with experts | Top 5 |", "| --- | --- | --- | --- |"]
    L += [f"| {r.method} | {r.rho_vs_main_analysis:.2f} | {r.rho_vs_experts:.2f} | {r.top5} |" for _, r in a.iterrows()]
    L += [""]
    if bs:
        L += ["## 3. Stability to data perturbations (event bootstrap)", "",
              f"{bs['n']} datasets made by resampling whole events (step 10). Median agreement between two bootstrap "
              f"rankings: {bs['rho_pairs']:.2f}. Median width of a character's 95% rank interval: {bs['median_width']:.0f} "
              f"places (widest {bs['max_width']:.0f}). Characters in the data's top 10 in at least half of the "
              "bootstrap samples: " + ", ".join(f"{c} ({100 * v:.0f}%)" for c, v in bs["top10"].items()) + ".", ""]
    summ, by_gap, states = rep
    L += ["## 4. Representativeness: which sets report characters?", "",
          "| | Sets without characters | Sets with characters |", "| --- | --- | --- |"]
    for col, lab, fmt in [("sets", "Sets", "{:,.0f}"), ("mean_player_rating", "Mean player rating", "{:.0f}"),
                          ("median_event_size", "Median event size", "{:.0f}"), ("share_2024_on", "Share from 2024 on", "{:.0%}"),
                          ("share_both_established", "Both players 10+ earlier sets", "{:.0%}"),
                          ("favourite_win_rate", "Higher-rated player wins", "{:.1%}")]:
        L.append(f"| {lab} | {fmt.format(summ.loc[False, col])} | {fmt.format(summ.loc[True, col])} |")
    L += ["", "**Same rating gap, same outcome?** Share of sets won by the higher-rated player, both players established:", "",
          "| Rating gap | Without characters | With characters | Sets with characters |", "| --- | --- | --- | --- |"]
    L += [f"| {idx} | {r[False]:.1%} | {r[True]:.1%} | {int(r.sets_reported):,} |" for idx, r in by_gap.iterrows()]
    L += ["", "If reporting depended on who won, the favourite's win rate would differ between the two columns at the "
          "same rating gap.", "",
          "## 5. Predictability", "",
          f"- **Over time:** strengths fitted on 2024 games vs strengths fitted on 2025 games: rank correlation "
          f"**{pr['rho_24_25']:.2f}**. Using 2024 strengths to predict {pr['n25']:,} games in 2025: log loss "
          f"{pr['ll0']:.4f} (ratings only) -> {pr['ll1']:.4f}, accuracy {pr['acc0']:.3f} -> {pr['acc1']:.3f}.",
          f"- **Against experts by year:** 2024 strengths vs tier list {pr['rho24_experts']:.2f}; 2025 strengths "
          f"{pr['rho25_experts']:.2f}.",
          f"- **Negative control:** with characters shuffled across games, the held-out gain from characters is "
          f"{np.mean(pr['gains_null']):.5f} on average over 5 shuffles (range {min(pr['gains_null']):.5f} to "
          f"{max(pr['gains_null']):.5f}), against {pr['gain_real']:.4f} with the real characters.", ""]
    (REPORTS / "pcs_stability.md").write_text("\n".join(L), encoding="utf-8")


SET_COLS = ["event_id", "set_id", "status", "p1_id", "p2_id", "winner_id", "has_chars", "display_score",
            "date", "num_entrants", "tournament_id", "state"]
GAME_COLS = ["event_id", "set_id", "game_num", "p1_id", "p1_tag", "p1_char", "p2_id", "p2_tag", "p2_char", "winner_id", "date", "num_entrants"]


def main():
    TABLES.mkdir(parents=True, exist_ok=True)
    tier = pcs.load_tier_list()
    sets_raw, games_raw = clean.load_processed(ROOT)
    raw = (sets_raw[SET_COLS].copy(), games_raw[GAME_COLS].copy())          # only what cleaning needs
    del sets_raw, games_raw
    gc.collect()
    rated = pcs.load_rated()
    cache = TABLES / "pcs_results.pkl"
    res = pickle.loads(cache.read_bytes()) if cache.exists() and "--resume" in sys.argv else {}

    d0 = clean.load_clean(ROOT, data=raw)
    d = pcs.prep(d0["games"], rated)
    s_ref = pcs.fit_strengths(d, sorted(tier.index))
    for key, fn in [("a", lambda: algorithms(d, d0, rated, tier, s_ref)), ("pr", lambda: predictability(d, tier)),
                    ("rep", lambda: representativeness(d0, rated))]:
        if key not in res:
            res[key] = fn()
            cache.write_bytes(pickle.dumps(res))                              # each section saved when done
    del d0, d
    gc.collect()
    if "--redo-grid" in sys.argv:
        res.pop("g", None)
    if "g" not in res:
        res["g"] = judgment_grid(raw, rated, tier, s_ref)
        cache.write_bytes(pickle.dumps(res))
    bs = bootstrap_summary(tier)
    write_report(res["g"], res["a"], bs, res["rep"], res["pr"], s_ref, tier)
    log(f"wrote {REPORTS / 'pcs_stability.md'}")


if __name__ == "__main__":
    main()
