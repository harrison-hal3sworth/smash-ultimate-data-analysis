# Contains Claude generated code

"""
12_eda_figures.py  —  slide-sized exploratory figures from the cleaned data.

Writes
  reports/figures/eda/eda_1_activity.png     sets per year with character reporting, sets per player
  reports/figures/eda/eda_2_characters.png   character usage, share of each character's games from its top player
  reports/eda_summary.md                     the numbers quoted on the slides

The notebook EDA/cleaning.ipynb has the full exploration; this script redraws the headline views
at presentation scale so they refresh with every data update. Run after step 04 (about a minute):
    python src/12_eda_figures.py
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import clean  # noqa: E402
import pcs  # noqa: E402

GREEN, LIGHT, GREY, INK = "#006B54", "#8DBFAF", "#9CA3AF", "#1F2937"
NEWCOMER_SETS = 5           # same cutoff as the seeding validation
TOP_CHARS = 15              # characters shown in the usage panel
MIN_CHAR_GAMES = 2000       # characters considered in the concentration panel
TOP_CONC = 12               # most concentrated characters shown

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 13, "axes.titlesize": 15, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#6B7280", "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "savefig.dpi": 200, "savefig.bbox": "tight",
})


def activity(sets_all, sets, out):
    cov = clean.coverage(sets_all, "year")
    cov = cov[cov.index >= 2019]
    last = sets.date.max()
    years = [str(y) for y in cov.index]
    if last.month < 12:
        years[-1] += "*"

    appear = pd.concat([sets.p1_id, sets.p2_id]).value_counts()
    share = appear / appear.sum()
    top1 = share.iloc[: max(1, len(share) // 100)].sum() * 100

    fig, (a, b) = plt.subplots(1, 2, figsize=(13.5, 4.6), gridspec_kw={"wspace": 0.38})

    a.bar(years, cov.sets / 1000, color=LIGHT, label="completed sets")
    a.set_ylabel("completed sets (thousands)")
    a.set_title("Sets per year and % reporting characters", pad=14)
    a2 = a.twinx()
    a2.plot(years, cov.pct_with_chars, color=GREEN, lw=3, marker="o", label="% with characters")
    a2.set_ylim(0, 112)
    a2.set_yticks(range(0, 101, 20))
    a2.set_ylabel("% of sets with characters", color=GREEN)
    a2.spines["right"].set_visible(True)
    a2.tick_params(axis="y", colors=GREEN)
    for x, p in zip(years, cov.pct_with_chars):
        a2.annotate(f"{p:.0f}%", (x, p), textcoords="offset points", xytext=(0, 9), ha="center",
                    fontsize=11, color=GREEN, fontweight="bold")
    if years[-1].endswith("*"):
        a.text(1, -0.16, f"*through {last:%b %d, %Y}", transform=a.transAxes, ha="right", fontsize=10, color="#6B7280")

    bins = np.unique(np.logspace(0, np.log10(appear.max() + 1), 36).astype(int))
    b.hist(appear, bins=bins, color=GREEN)
    b.set_xscale("log")
    b.set_yscale("log")
    b.set_xlabel("completed sets played (log scale)")
    b.set_ylabel("players (log scale)")
    b.set_title("Sets per player")
    b.axvline(NEWCOMER_SETS, color=INK, ls="--", lw=1.3)
    newc = (appear < NEWCOMER_SETS).mean() * 100
    b.annotate(f"{newc:.0f}% of players have\nfewer than {NEWCOMER_SETS} sets", (NEWCOMER_SETS, 0.55),
               xycoords=("data", "axes fraction"), xytext=(8, 0), textcoords="offset points", fontsize=12, va="center",
               bbox=dict(fc="white", ec="none", alpha=0.9, pad=2))
    b.text(0.98, 0.95, f"median {appear.median():.0f} sets\ntop 1% of players are in\n{top1:.0f}% of set appearances",
           transform=b.transAxes, ha="right", va="top", fontsize=12)

    fig.savefig(out / "eda_1_activity.png")
    plt.close(fig)
    return {
        "first year shown": str(cov.index.min()), "last set date": f"{last:%Y-%m-%d}",
        "completed sets": int(len(sets)), "players": int(len(appear)),
        "median sets per player": float(appear.median()),
        f"% players with < {NEWCOMER_SETS} sets": round(newc, 1),
        f"% sets from players with < {NEWCOMER_SETS} sets": round(appear[appear < NEWCOMER_SETS].sum() / appear.sum() * 100, 1),
        "% set appearances by top 1% of players": round(top1, 1),
        "max sets by one player": int(appear.max()),
        **{f"% sets with characters {y}": float(p) for y, p in cov.pct_with_chars.items()},
        **{f"completed sets {y}": int(n) for y, n in cov.sets.items()},
    }


def characters(pg, out):
    pg = pg.assign(char=pg.char.map(pcs.to_tier))
    use = pg.groupby("char").size().sort_values(ascending=False)
    pct = use / use.sum() * 100
    top = pct.head(TOP_CHARS)

    per = pg.groupby(["char", "player_id"]).size().rename("g").reset_index()
    tags = pg.drop_duplicates("player_id").set_index("player_id").player_tag
    dom = (per.sort_values("g", ascending=False).groupby("char")
              .agg(games=("g", "sum"), top_games=("g", "first"), top_player=("player_id", "first"),
                   players=("player_id", "nunique")))
    dom["top_share"] = dom.top_games / dom.games * 100
    big = dom[dom.games >= MIN_CHAR_GAMES]
    conc = big.sort_values("top_share", ascending=False).head(TOP_CONC)

    fig, (a, b) = plt.subplots(1, 2, figsize=(13.5, 5.0), gridspec_kw={"wspace": 0.75})
    a.barh(top.index[::-1], top.values[::-1], color=GREEN)
    a.set_xlabel("% of character picks")
    a.set_title(f"Most-played {TOP_CHARS} of {len(use)} characters ({top.sum():.0f}% of picks)")
    a.set_xlim(0, top.max() * 1.15)
    for y, v in enumerate(top.values[::-1]):
        a.text(v + 0.1, y, f"{v:.1f}", va="center", fontsize=11)

    labels = [f"{c}  ({tags.get(p, '?')})" for c, p in zip(conc.index, conc.top_player)]
    b.barh(labels[::-1], conc.top_share.values[::-1], color=GREEN)
    b.axvline(big.top_share.median(), color=INK, ls="--", lw=1.3)
    b.text(big.top_share.median() + 0.4, -0.9, f"median {big.top_share.median():.0f}%", fontsize=11)
    b.set_xlabel("% of the character's games played by its top player")
    b.set_xlim(0, conc.top_share.max() * 1.12)
    b.set_title("One player can dominate a character's data")
    for y, v in enumerate(conc.top_share.values[::-1]):
        b.text(v + 0.3, y, f"{v:.0f}%", va="center", fontsize=11)

    fig.savefig(out / "eda_2_characters.png")
    plt.close(fig)
    return {
        "characters (tier-list entries)": int(len(use)),
        f"% picks from top {TOP_CHARS} characters": round(top.sum(), 1),
        "most played": f"{top.index[0]} ({top.iloc[0]:.1f}%)",
        f"characters with {MIN_CHAR_GAMES}+ games": int(len(big)),
        "median top-player share": round(big.top_share.median(), 1),
        **{f"top-player share: {c} ({tags.get(p, '?')})": round(s, 1)
           for c, p, s in zip(conc.index[:5], conc.top_player[:5], conc.top_share[:5])},
    }


def main():
    root = clean.find_root(Path(__file__).resolve().parent)
    out = root / "reports" / "figures" / "eda"
    out.mkdir(parents=True, exist_ok=True)
    print("loading and cleaning ...", flush=True)
    d = clean.load_clean(root)
    print("figure 1: activity", flush=True)
    s1 = activity(d["sets_all"], d["sets"], out)
    print("figure 2: characters", flush=True)
    s2 = characters(d["pg"], out)
    lines = ["# EDA summary", "", "Generated by `src/12_eda_figures.py`; figures in `reports/figures/eda/`.", "",
             "| quantity | value |", "|---|---|"]
    lines += [f"| {k} | {v:,} |" if isinstance(v, (int, float)) else f"| {k} | {v} |" for k, v in {**s1, **s2}.items()]
    (root / "reports" / "eda_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
