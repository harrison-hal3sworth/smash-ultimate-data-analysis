# Contains Claude generated code

"""
10_expert_comparison.py  —  the research question: do expert tier lists and matchup expectations
agree with tournament outcomes once player skill is accounted for?

    python src/10_expert_comparison.py        (~15 min; needs data/processed and data/models)

Writes reports/expert_comparison.md, reports/tables/expert_*.csv, reports/figures/expert_*.png.

A. Character strength vs the UltRank tier list #4 (May 2026): rank correlation with an event-bootstrap
   interval, a negative control (shuffled tier lists), the same for raw win rates, earlier tier lists,
   and by skill level; per-character disagreements with a false-discovery-rate correction.
B. Matchups vs what the tier list implies (no expert matchup chart exists; see data/external/README.md).
C. Player ratings vs the UltRank Half Year 2026 player ranking (predictability against domain knowledge).
"""

from pathlib import Path
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import norm, spearmanr  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import clean  # noqa: E402
import pcs  # noqa: E402

ROOT = pcs.ROOT
REPORTS, TABLES, FIGS = ROOT / "reports", ROOT / "reports" / "tables", ROOT / "reports" / "figures"
N_BOOT, N_PERM, SEED = 100, 10_000, 534
MIN_MATCHUP_GAMES = clean.MIN_GAMES          # same "sufficient observations" cutoff as the EDA
WINDOW = ("2025-12-16", "2026-07-12")        # UltRank Half Year 2026 period
t0 = time.time()


def log(msg):
    print(f"[{time.time() - t0:6.0f}s] {msg}", flush=True)


def ci(x, lo=2.5, hi=97.5):
    return np.percentile(x, [lo, hi])


# ── data ───────────────────────────────────────────────────────────────

def load():
    raw = clean.load_processed(ROOT)
    d0 = clean.load_clean(ROOT, data=raw)
    rated = pcs.load_rated()
    d = pcs.prep(d0["games"], rated)
    # weaker player's pre-set rating, for the skill-level breakdown
    r = rated.set_index("set_id")[["p1_r", "p2_r"]].min(axis=1).rename("min_r")
    return d0, rated, d, r


# ── A. character strength vs the tier list ─────────────────────────────

def part_a(d, d0, rated, min_r, tier, out):
    log("A. character strength vs the UltRank tier list")
    ents = sorted(tier.index)
    s = pcs.fit_strengths(d, ents)
    wr = pcs.raw_win_rates(d).reindex(ents)
    expert = -tier.rank_2026                                   # higher = stronger, to match strength
    rho = pcs.spearman(s, expert)
    rho_raw = pcs.spearman(wr, expert)

    f_boot = TABLES / "expert_strength_bootstrap.csv"
    if "--reuse-bootstrap" in sys.argv and f_boot.exists():
        S = pd.read_csv(f_boot)
        log(f"   reusing {len(S)} saved bootstrap replicates")
    else:
        log(f"   event bootstrap x{N_BOOT}")
        S = pd.DataFrame(pcs.event_bootstrap(d, lambda x: pcs.fit_strengths(x, ents), N_BOOT, SEED))
        S.to_csv(f_boot, index=False)                              # rows = bootstrap replicates
    rho_b = np.array([pcs.spearman(S.iloc[i], expert) for i in range(len(S))])
    ranks_b = S.rank(axis=1, ascending=False)                  # 1 = strongest

    # negative control: a tier list with the characters shuffled should not agree with the data
    rng = np.random.default_rng(SEED)
    null = np.array([spearmanr(s[ents], rng.permutation(expert[ents].to_numpy())).statistic for _ in range(N_PERM)])
    p_perm = (1 + np.sum(null >= rho)) / (N_PERM + 1)

    # earlier tier lists: does the data agree more with recent expert opinion?
    earlier = {name: pcs.spearman(s, -tier[col]) for name, col in
               [("list 1 (Feb 2023)", "rank_list1_2023"), ("list 2 (Feb 2024)", "rank_list2_2024"),
                ("list 3 (Feb 2025)", "rank_list3_2025"), ("list 4 (May 2026)", "rank_2026")]}

    # skill level: tier lists describe top-level play; does agreement rise with the players' level?
    levels = {}
    gm = d0["games"].merge(min_r, left_on="set_id", right_index=True, how="left")
    for name, q in [("all games", 0.0), ("weaker player in top half", 0.5), ("weaker player in top 10%", 0.9),
                    ("weaker player in top 2%", 0.98)]:
        thr = gm.min_r.quantile(q) if q > 0 else -np.inf
        dl = pcs.prep(gm[gm.min_r >= thr].drop(columns="min_r"), rated)
        sl = pcs.fit_strengths(dl, sorted(set(dl.c1) | set(dl.c2)))
        bl = pcs.event_bootstrap(dl, lambda x: pcs.spearman(pcs.fit_strengths(x, sorted(set(x.c1) | set(x.c2))), expert),
                                 30, SEED)
        levels[name] = {"games": len(dl), "rating_threshold": None if q == 0 else float(thr),
                        "rho": pcs.spearman(sl, expert), "lo": float(ci(bl)[0]), "hi": float(ci(bl)[1])}
        log(f"   {name}: {len(dl):,} games, rho {levels[name]['rho']:.3f}")

    # why does skill adjustment lower agreement? (a) who plays each character, (b) counterpicks
    log("   diagnostics: who plays each character, game 1 only")
    rr = rated.set_index("set_id")[["p1_id", "p1_r", "p2_r"]]
    gm2 = d0["games"][["set_id", "p1_id", "p1_char", "p2_char"]].merge(rr.rename(columns={"p1_id": "rp1"}),
                                                                       left_on="set_id", right_index=True)
    same = (gm2.p1_id == gm2.rp1).to_numpy()
    who = pd.concat([pd.DataFrame({"c": gm2.p1_char.map(pcs.to_tier), "r": np.where(same, gm2.p1_r, gm2.p2_r)}),
                     pd.DataFrame({"c": gm2.p2_char.map(pcs.to_tier), "r": np.where(same, gm2.p2_r, gm2.p1_r)})])
    mean_r = who.groupby("c").r.mean()
    shift = wr.rank() - s.rank()                               # > 0: adjustment moved the character down
    g1 = pcs.prep(d0["games"][d0["games"].game_num == 1], rated)
    pg = d0["pg"]
    share = pg.groupby(["player_id", "char"]).size()
    share = share / share.groupby(level=0).transform("sum")
    diag = dict(rho_meanr_expert=pcs.spearman(mean_r, expert), rho_shift_meanr=pcs.spearman(shift, mean_r),
                g1_games=len(g1), g1_adj=pcs.spearman(pcs.fit_strengths(g1, ents), expert),
                g1_raw=pcs.spearman(pcs.raw_win_rates(g1), expert),
                onetrick_share=float(pg.set_index(["player_id", "char"]).index.map(share).to_series().ge(0.9).mean()))

    # per character: where do data and experts disagree?
    se = S.std()
    # expected strength given the expert score (linear fit), and how far each character sits from it
    x = tier.score_2026.reindex(ents)
    slope, intercept = np.polyfit(x, s[ents], 1)
    resid = s[ents] - (intercept + slope * x)
    z = resid / se[ents]
    p = 2 * norm.sf(np.abs(z.to_numpy()))
    q = pcs.bh(p)
    usage = pd.concat([d.c1, d.c2]).value_counts().reindex(ents)
    per = pd.DataFrame({
        "expert_rank": tier.rank_2026.reindex(ents), "expert_score": x,
        "data_strength": s[ents].round(4), "strength_lo": S.quantile(0.025)[ents].round(4),
        "strength_hi": S.quantile(0.975)[ents].round(4),
        "data_rank": s[ents].rank(ascending=False).astype(int),
        "data_rank_lo": ranks_b.quantile(0.025)[ents].round().astype(int),
        "data_rank_hi": ranks_b.quantile(0.975)[ents].round().astype(int),
        "raw_win_rate": wr.round(4), "games": usage.astype(int),
        "vs_expert_z": z.round(2), "p": p.round(5), "q_bh": np.round(q, 5),
    }).sort_values("expert_rank")
    per["expert_rank_outside_data_interval"] = ~per.expert_rank.between(per.data_rank_lo, per.data_rank_hi)
    per["verdict"] = np.select([(per.q_bh < 0.05) & (per.vs_expert_z > 0), (per.q_bh < 0.05) & (per.vs_expert_z < 0)],
                               ["data: stronger than experts rate", "data: weaker than experts rate"], "consistent")
    per.index.name = "character"
    per.to_csv(TABLES / "expert_character_comparison.csv")
    import json
    model_chars = json.loads((ROOT / "data" / "models" / "matchup_model.json").read_text())["characters"]
    export_for_app(per, tier, model_chars)

    # figure
    fig, ax = plt.subplots(figsize=(10, 6.5))
    col = per.verdict.map({"consistent": "#9aa4b1", "data: stronger than experts rate": "#2563eb",
                           "data: weaker than experts rate": "#d97706"})
    ax.errorbar(per.expert_rank, per.data_strength, yerr=[per.data_strength - per.strength_lo,
                per.strength_hi - per.data_strength], fmt="none", ecolor="#c9ced6", lw=1, zorder=1)
    ax.scatter(per.expert_rank, per.data_strength, c=col, s=28, zorder=2)
    # label the clearest disagreements only (8 per direction); flip a label left if it would hit a neighbour's
    flagged = pd.concat([per[per.verdict == "data: stronger than experts rate"].nlargest(8, "vs_expert_z"),
                         per[per.verdict == "data: weaker than experts rate"].nsmallest(8, "vs_expert_z")])
    # place each label in the first slot whose (approximate) text box doesn't overlap an earlier label's
    ylo, yhi = per.strength_lo.min(), per.strength_hi.max()
    ux, uy = 86 / 590, (yhi - ylo) * 1.1 / 410             # data units per point, x and y (figure geometry)
    slots = [((5, 2), "left"), ((5, -11), "left"), ((-5, 2), "right"), ((-5, -11), "right"), ((5, 14), "left"),
             ((-5, 14), "right")]
    boxes = []

    def box(x, y, dx, dy, ha, name):
        w = len(name) * 4.6 * ux
        x0 = x + dx * ux if ha == "left" else x + dx * ux - w
        return (x0, x0 + w, y + dy * uy - 2 * uy, y + dy * uy + 9 * uy)

    def overlaps(b1, b2):
        return not (b1[1] < b2[0] or b2[1] < b1[0] or b1[3] < b2[2] or b2[3] < b1[2])
    for name, r in flagged.sort_values("expert_rank").iterrows():
        for (dx, dy), ha in slots:
            bx = box(r.expert_rank, r.data_strength, dx, dy, ha, name)
            if not any(overlaps(bx, o) for o in boxes):
                break
        boxes.append(bx)
        ax.annotate(name, (r.expert_rank, r.data_strength), xytext=(dx, dy), ha=ha, textcoords="offset points", fontsize=8)
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=c, label=l) for c, l in
                       [("#2563eb", "stronger in the data than experts rate"), ("#d97706", "weaker in the data than experts rate"),
                        ("#9aa4b1", "consistent with experts (q >= 0.05)")]], frameon=False, fontsize=8, loc="lower left")
    ax.axhline(0, color="#6b7280", lw=0.6)
    ax.set_xlabel("UltRank tier list #4 rank (1 = best, May 2026)")
    ax.set_ylabel("Skill-adjusted strength in tournament data\n(log-odds per game, 95% event-bootstrap interval)")
    ax.text(0.99, 0.01, "Labelled: the 8 clearest disagreements in each direction", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=7, color="#6b7280")
    ax.set_title(f"Experts vs data: rank correlation {rho:.2f} "
                 f"(95% interval {ci(rho_b)[0]:.2f} to {ci(rho_b)[1]:.2f})", fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(FIGS / "expert_strength_vs_tier.png", dpi=150); plt.close(fig)

    out["A"] = dict(diag=diag, rho=rho, rho_ci=ci(rho_b), rho_raw=rho_raw, p_perm=p_perm, null_95=np.percentile(null, 95),
                    earlier=earlier, levels=levels, per=per, slope=slope, n_games=len(d))
    return s, S


def export_for_app(per: pd.DataFrame, tier: pd.DataFrame, characters: list) -> pd.DataFrame:
    """One row per start.gg character (echo fighters share their tier-list entry's values), written to
    data/models/expert_characters.csv for the dashboard's data-vs-experts panel."""
    rows = []
    for c in characters:
        e = pcs.to_tier(c)
        if e not in per.index:
            continue
        r = per.loc[e]
        # plain-language verdict for the dashboard: is the experts' rank inside the data's 95% rank interval?
        if r.expert_rank < r.data_rank_lo:
            verdict = "experts rank it higher than the data does"
        elif r.expert_rank > r.data_rank_hi:
            verdict = "the data ranks it higher than experts do"
        else:
            verdict = "consistent with experts"
        rows.append({"char": c, "tier_entry": e, "tier_2026": tier.at[e, "tier_2026"], "expert_rank": int(r.expert_rank),
                     "data_rank": int(r.data_rank), "data_rank_lo": int(r.data_rank_lo), "data_rank_hi": int(r.data_rank_hi),
                     "verdict": verdict})
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "data" / "models" / "expert_characters.csv", index=False)
    return out


# ── B. matchups vs what the tier list implies ──────────────────────────

def matchup_effects(d, beta):
    """Per unordered matchup (lo, hi): skill-adjusted log-odds that `lo` beats `hi`, fitted alone with the
    rating gap as an offset (one-parameter logistic regression, Newton steps), with its standard error."""
    lo = np.where(d.c1 < d.c2, d.c1, d.c2)
    a_is_lo = (d.c1 < d.c2).to_numpy()
    y = np.where(a_is_lo, d.y, 1 - d.y)
    off = np.where(a_is_lo, 1, -1) * beta * d.rdiff.to_numpy()
    key = pd.Series(lo).str.cat(np.where(a_is_lo, d.c2, d.c1), sep="|").to_numpy()
    df = pd.DataFrame({"key": key, "y": y, "off": off})
    g = df.groupby("key")
    theta = pd.Series(0.0, index=g.size().index)
    for _ in range(25):
        t = df.key.map(theta).to_numpy()
        p = 1 / (1 + np.exp(-(off + t)))
        score = pd.Series(y - p).groupby(df.key.to_numpy()).sum()
        info = pd.Series(p * (1 - p)).groupby(df.key.to_numpy()).sum()
        step = (score / info).clip(-2, 2)
        theta = theta + step
        if step.abs().max() < 1e-8:
            break
    t = df.key.map(theta).to_numpy()
    p = 1 / (1 + np.exp(-(off + t)))
    info = pd.Series(p * (1 - p)).groupby(df.key.to_numpy()).sum()
    out = pd.DataFrame({"theta": theta, "se": 1 / np.sqrt(info), "games": g.size()})
    out[["char_lo", "char_hi"]] = out.index.to_series().str.split("|", expand=True)
    return out


def part_b(d, tier, out):
    log("B. matchups vs the tier list")
    _, beta = pcs.fit_strengths(d, return_beta=True)
    m = matchup_effects(d, beta)
    m = m[m.games >= MIN_MATCHUP_GAMES].copy()
    sc = tier.score_2026
    m["tier_gap"] = sc.reindex(m.char_lo).to_numpy() - sc.reindex(m.char_hi).to_numpy()   # >0: lo rated higher
    m["z"] = m.theta / m.se
    m["p"] = 2 * norm.sf(np.abs(m.z))
    m["q_bh"] = pcs.bh(m.p.to_numpy())
    m["higher_tier"] = np.where(m.tier_gap > 0, m.char_lo, m.char_hi)
    # the higher-tier character's skill-adjusted chance of winning a game between equal players
    m["higher_tier_logit"] = np.sign(m.tier_gap) * m.theta
    m["higher_tier_win_pct"] = 100 / (1 + np.exp(-m.higher_tier_logit))
    sig = m[m.q_bh < 0.05]
    agree_all = float(np.mean(m.higher_tier_logit > 0))
    agree_sig = float(np.mean(sig.higher_tier_logit > 0)) if len(sig) else np.nan
    rho = float(spearmanr(m.theta, m.tier_gap).statistic)
    # negative control: shuffle which character holds which tier score
    rng = np.random.default_rng(SEED)
    null = []
    names = sc.index.to_numpy()
    for _ in range(2000):
        perm = pd.Series(rng.permutation(sc.to_numpy()), index=names)
        gap = perm.reindex(m.char_lo).to_numpy() - perm.reindex(m.char_hi).to_numpy()
        null.append(np.mean(np.sign(gap) * m.theta.to_numpy() > 0))
    null = np.array(null)
    upsets = sig[sig.higher_tier_logit < 0].copy()
    upsets["favoured_by_data"] = np.where(upsets.theta > 0, upsets.char_lo, upsets.char_hi)
    upsets = upsets.sort_values("higher_tier_logit")
    keep = ["char_lo", "char_hi", "games", "theta", "se", "q_bh", "tier_gap", "higher_tier", "higher_tier_win_pct"]
    m[keep].round(4).to_csv(TABLES / "expert_matchups.csv", index=False)
    # matchups whose tier gap is large: how often does the higher-tier character win them?
    big = m[np.abs(m.tier_gap) >= 2]
    out["B"] = dict(n=len(m), n_sig=len(sig), agree_all=agree_all, agree_sig=agree_sig, rho=rho,
                    null_mean=float(null.mean()), null_95=float(np.percentile(null, 95)),
                    p_null=float((1 + np.sum(null >= agree_all)) / (len(null) + 1)),
                    big_n=len(big), big_agree=float(np.mean(big.higher_tier_logit > 0)) if len(big) else np.nan,
                    upsets=upsets, median_games=float(m.games.median()))

    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.scatter(m.tier_gap.abs(), m.higher_tier_win_pct, s=8, alpha=0.35, color="#2563eb", edgecolor="none")
    bins = pd.cut(m.tier_gap.abs(), [0, 0.5, 1, 2, 3, 4, 9])
    med = m.groupby(bins, observed=True).higher_tier_win_pct.median()
    ax.plot([b.mid for b in med.index], med.to_numpy(), color="#111827", lw=2, marker="o", label="median per gap bin")
    ax.axhline(50, color="#6b7280", lw=0.8, ls="--")
    ax.set_xlabel("Gap in UltRank tier-list score between the two characters")
    ax.set_ylabel("Higher-rated character's skill-adjusted game win %")
    ax.set_title(f"{len(m):,} matchups with {MIN_MATCHUP_GAMES}+ games: higher tier wins "
                 f"{100 * agree_all:.0f}% of matchups", fontsize=11)
    ax.legend(frameon=False); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(FIGS / "expert_matchups_vs_tier_gap.png", dpi=150); plt.close(fig)


# ── C. player ratings vs the UltRank player ranking ────────────────────

MANUAL_TAGS = {"doramigi": "ドラ右", "acola": "あcola", "raru": "らる"}   # romanized on SmashWiki, kana on start.gg


def part_c(rated, out):
    log("C. player ratings vs UltRank Half Year 2026")
    ur = pd.read_csv(pcs.EXTERNAL / "ultrank_half_year_2026.csv")
    players = pd.read_csv(ROOT / "data" / "models" / "players.csv", low_memory=False)
    w0, w1 = pd.Timestamp(WINDOW[0]), pd.Timestamp(WINDOW[1])
    win = rated[(rated.date >= w0) & (rated.date <= w1)]
    both = pd.concat([win[["date", "p1_id", "p1_r"]].set_axis(["date", "pid", "r"], axis=1),
                      win[["date", "p2_id", "p2_r"]].set_axis(["date", "pid", "r"], axis=1)])
    n_sets = both.groupby("pid").size()
    last_r = both.sort_values("date").groupby("pid").r.last()                    # rating going into their last window set
    players["tag_l"] = players.tag.astype(str).str.lower()
    rows = []
    for _, u in ur.iterrows():
        key = MANUAL_TAGS.get(u.tag.lower(), u.tag).lower()
        cand = players[players.tag_l == key]
        cand = cand[cand.player_id.isin(n_sets.index)]
        if cand.empty:
            rows.append((u["rank"], u.tag, u.country, None, 0, np.nan)); continue
        pid = int(cand.loc[cand.player_id.map(n_sets).idxmax(), "player_id"])     # most active namesake
        rows.append((u["rank"], u.tag, u.country, pid, int(n_sets[pid]), float(last_r[pid])))
    t = pd.DataFrame(rows, columns=["ultrank", "tag", "country", "player_id", "us_sets_in_window", "our_rating"])
    t.to_csv(TABLES / "expert_player_ranking_match.csv", index=False)
    m10 = t[t.us_sets_in_window >= 10]
    rho = float(spearmanr(m10.ultrank, -m10.our_rating).statistic) if len(m10) > 3 else np.nan
    # among every player with 10+ US sets in the window, how high do UltRank's top 50 sit in our ratings?
    pool = last_r[n_sets[n_sets >= 10].index].rank(ascending=False)
    top50 = m10[m10.ultrank <= 50]
    our_rank = top50.player_id.map(pool)
    out["C"] = dict(n_listed=len(t), n_matched=int(t.player_id.notna().sum()), n10=len(m10), rho=rho,
                    top50_n=len(top50), top50_median_our_rank=float(our_rank.median()) if len(top50) else np.nan,
                    top50_in_our_top100=int((our_rank <= 100).sum()), pool=len(pool))


# ── report ─────────────────────────────────────────────────────────────

def write_report(out):
    A, Bm, C = out["A"], out["B"], out["C"]
    per = A["per"]
    stronger = per[per.verdict == "data: stronger than experts rate"].sort_values("vs_expert_z", ascending=False)
    weaker = per[per.verdict == "data: weaker than experts rate"].sort_values("vs_expert_z")
    L = ["# Experts vs tournament data", "",
         f"Generated {time.strftime('%Y-%m-%d %H:%M')} by `src/10_expert_comparison.py`. "
         f"Expert sources and caveats: `data/external/README.md`.", "",
         "## A. Character strength vs the UltRank tier list (#4, May 2026)", "",
         f"Skill-adjusted strength per character, from {A['n_games']:,} non-mirror games with both characters "
         "reported (rating gap + one strength per character; echo fighters pooled as on the tier list).", "",
         "| Comparison | Rank correlation (Spearman) |", "| --- | --- |",
         f"| Skill-adjusted strength vs tier list | **{A['rho']:.2f}** (95% event-bootstrap interval "
         f"{A['rho_ci'][0]:.2f} to {A['rho_ci'][1]:.2f}) |",
         f"| Raw win rate (no skill adjustment) vs tier list | {A['rho_raw']:.2f} |",
         f"| Negative control: shuffled tier lists (95th percentile of {N_PERM:,}) | {A['null_95']:.2f} "
         f"(real list beats it: p = {A['p_perm']:.4f}) |", "",
         "**Agreement with each tier list** (same data strengths):", "",
         "| Tier list | Rank correlation |", "| --- | --- |"]
    L += [f"| {k} | {v:.2f} |" for k, v in A["earlier"].items()]
    L += ["", "**By skill level** (tier lists describe top-level play):", "",
          "| Games included | Games | Rank correlation (95% interval, 30 event bootstraps) |", "| --- | --- | --- |"]
    L += [f"| {k} | {v['games']:,} | {v['rho']:.2f} ({v['lo']:.2f} to {v['hi']:.2f}) |" for k, v in A["levels"].items()]
    dg = A["diag"]
    L += ["", "**Why does adjusting for skill lower the agreement?** Three checks:", "",
          f"- Experts' top characters are played by stronger players: rank correlation {dg['rho_meanr_expert']:.2f} between "
          "tier placement and the average rating of a character's players. The adjustment moves exactly those characters "
          f"down (rank correlation {dg['rho_shift_meanr']:.2f} between the size of the move and the players' average rating).",
          f"- {100 * dg['onetrick_share']:.0f}% of all games are played by someone using that character in 90%+ of their games. "
          "For these players the rating *is* skill plus character, so adjusting for the rating also removes much of the "
          "character's effect.",
          f"- Counterpicks are not the explanation: game 1 only, before anyone switches ({dg['g1_games']:,} games), gives "
          f"{dg['g1_adj']:.2f} adjusted and {dg['g1_raw']:.2f} raw.", "",
          "So the two measures bracket the truth. Raw win rates overstate character effects (better players choose the "
          "characters experts rate highly) and rating-adjusted strengths understate them (ratings absorb the character). "
          f"The agreement between experts and data lies between about {A['rho']:.2f} and {A['rho_raw']:.2f}; observational "
          "data cannot pin it down further without a skill measure that is independent of character choice.", ""]
    L += ["", f"**Where data and experts disagree.** Each character's strength is compared with what its tier-list "
          "score predicts (straight-line fit), in units of its bootstrap standard error; p-values are adjusted for "
          f"testing all 82 characters (Benjamini-Hochberg, q < 0.05). {len(stronger)} characters do better in the data "
          f"than their tier placement suggests and {len(weaker)} do worse; the other {82 - len(stronger) - len(weaker)} "
          "are consistent with the experts.", ""]
    for title, tab in [("Stronger in the data than experts rate", stronger), ("Weaker in the data than experts rate", weaker)]:
        if len(tab):
            L += [f"*{title}:*", "", "| Character | Expert rank | Data rank (95% interval) | Games | q |", "| --- | --- | --- | --- | --- |"]
            L += [f"| {c} | {r.expert_rank} | {r.data_rank} ({r.data_rank_lo}-{r.data_rank_hi}) | {r.games:,} | {r.q_bh:.3g} |"
                  for c, r in tab.iterrows()]
            L.append("")
    L += ["Full table: `reports/tables/expert_character_comparison.csv`; figure: `reports/figures/expert_strength_vs_tier.png`.", "",
          "## B. Matchups vs what the tier list implies", "",
          "No expert matchup chart exists for Ultimate (see `data/external/README.md`), so each matchup is compared "
          "with the tier list's implication that the higher-ranked character should be favoured.", "",
          f"- Matchups with {MIN_MATCHUP_GAMES}+ skill-adjusted games: **{Bm['n']:,}** (median {Bm['median_games']:.0f} games each).",
          f"- The higher-tier character is favoured by the data in **{100 * Bm['agree_all']:.0f}%** of them "
          f"(shuffled tier lists: {100 * Bm['null_mean']:.0f}% on average, 95th percentile {100 * Bm['null_95']:.0f}%; p = {Bm['p_null']:.4f}).",
          f"- Rank correlation between the tier-score gap and the data's matchup estimate: {Bm['rho']:.2f}.",
          f"- Matchups whose tier-score gap is 2+ points: higher tier favoured in {100 * Bm['big_agree']:.0f}% of {Bm['big_n']:,}.",
          f"- {Bm['n_sig']:,} matchups differ from even after the false-discovery-rate correction; of those, the higher-tier "
          f"character is the one favoured in **{100 * Bm['agree_sig']:.0f}%**.", ""]
    ups = Bm["upsets"]
    if len(ups):
        L += [f"**Clear exceptions** ({len(ups)}: the lower-tier character is significantly favoured, q < 0.05):", "",
              "| Matchup | Favoured by the data | Higher-tier character's win % | Games | q |", "| --- | --- | --- | --- | --- |"]
        L += [f"| {r.char_lo} vs {r.char_hi} | {r.favoured_by_data} | {r.higher_tier_win_pct:.1f}% | {r.games:,} | {r.q_bh:.2g} |"
              for _, r in ups.head(15).iterrows()]
        if len(ups) > 15:
            L.append(f"| ... {len(ups) - 15} more in `reports/tables/expert_matchups.csv` | | | | |")
        L.append("")
    L += ["## C. Player ratings vs the UltRank Half Year 2026 ranking", "",
          f"UltRank ranks the world's top 150 players from {WINDOW[0]} to {WINDOW[1]}. {C['n_matched']} of them appear in "
          f"our US data in that period and {C['n10']} played 10+ US sets there.", "",
          f"- Rank correlation between UltRank's order and our ratings for those {C['n10']} players: **{C['rho']:.2f}**.",
          f"- UltRank top 50 with 10+ US sets: {C['top50_n']}. Among all {C['pool']:,} players with 10+ US sets in the window, "
          f"their median position in our ratings is {C['top50_median_our_rank']:.0f}, and {C['top50_in_our_top100']} of "
          f"them are in our top 100.", "",
          "This is predictability evidence for the rating system: an independent, expert-curated ranking built mostly from "
          "major results worldwide largely agrees with ratings built from every US set.", ""]
    (REPORTS / "expert_comparison.md").write_text("\n".join(L), encoding="utf-8")


def main():
    TABLES.mkdir(parents=True, exist_ok=True); FIGS.mkdir(parents=True, exist_ok=True)
    tier = pcs.load_tier_list()
    d0, rated, d, min_r = load()
    log(f"{len(d):,} non-mirror games ready")
    out = {}
    part_a(d, d0, rated, min_r, tier, out)
    part_b(d, tier, out)
    part_c(rated, out)
    write_report(out)
    log(f"wrote {REPORTS / 'expert_comparison.md'}")


if __name__ == "__main__":
    main()
