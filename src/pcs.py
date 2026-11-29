# Contains Claude generated code

"""
pcs.py  —  shared pieces for the expert comparison (step 10) and the PCS stability checks (step 11).

Character strength here = how much a character adds to a player's chance of winning a game once
the two players' ratings are accounted for. It is estimated with a ridge-penalised logistic
regression on non-mirror games:

    logit P(A wins game) = beta * rating_gap(A, B) + strength[char_A] - strength[char_B]

(the main model in step 05 adds matchup and player-on-character terms; the strengths-only version
here is fast enough to refit hundreds of times for the bootstrap and judgment-call grids; its
character ranking agrees with the main model's at a rank correlation of 0.90, reported in step 11).

Characters are pooled to the 82 entries of the UltRank tier list (echo fighters together, as the
list does), so data and experts rank the same things.
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import minimize
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import clean  # noqa: E402

ROOT = clean.find_root(Path(__file__).resolve().parent)
EXTERNAL = ROOT / "data" / "external"

# start.gg character name -> UltRank tier-list entry
TO_TIER = {
    "Peach": "Peach/Daisy", "Daisy": "Peach/Daisy",
    "Samus": "Samus/Dark Samus", "Dark Samus": "Samus/Dark Samus",
    "Pit": "Pit/Dark Pit", "Dark Pit": "Pit/Dark Pit",
    "Simon Belmont": "Simon/Richter", "Richter": "Simon/Richter",
    "Banjo-Kazooie": "Banjo & Kazooie", "Pokemon Trainer": "Pokémon Trainer",
    "Pyra & Mythra": "Pyra/Mythra", "Rosalina": "Rosalina & Luma",
}


def to_tier(char: str) -> str:
    return TO_TIER.get(char, char)


def load_tier_list() -> pd.DataFrame:
    t = pd.read_csv(EXTERNAL / "ultrank_tier_list.csv")
    for c in ("rank_2026", "rank_list1_2023", "rank_list2_2024", "rank_list3_2025"):
        assert sorted(t[c]) == list(range(1, len(t) + 1)), f"{c} is not a full ranking"
    return t.set_index("character")


def load_build():
    """The step-05 module (file name starts with a digit, so import it by path)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("build05", ROOT / "src" / "05_build_models.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


B = load_build()


def load_rated() -> pd.DataFrame:
    return pd.read_csv(ROOT / "data" / "models" / "sets_rated.csv.gz", parse_dates=["date"])


def prep(games: pd.DataFrame, rated: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """Non-mirror games with pre-set ratings, as (c1, c2, rdiff, y, pa, pb, event_id, date),
    characters pooled to tier-list entries. Pooled mirrors (Pit vs Dark Pit) are dropped."""
    g = games.assign(p1_exp=0.0, p2_exp=0.0)            # familiarity is not needed here
    d = B.prep_games(g, rated, seed=seed)
    d["c1"], d["c2"] = d.c1.map(to_tier), d.c2.map(to_tier)
    return d[d.c1 != d.c2].reset_index(drop=True)


def design(d: pd.DataFrame, ents: list) -> sparse.csr_matrix:
    idx = {c: i for i, c in enumerate(ents)}
    n = len(d)
    rows = np.r_[np.arange(n), np.arange(n)]
    cols = np.r_[d.c1.map(idx).to_numpy(), d.c2.map(idx).to_numpy()]
    vals = np.r_[np.ones(n), -np.ones(n)]
    X_c = sparse.csr_matrix((vals, (rows, cols)), shape=(n, len(ents)))
    return sparse.hstack([sparse.csr_matrix(d.rdiff.to_numpy()[:, None]), X_c]).tocsr()


def fit_logit(X, y, pen, w=None):
    """Weighted ridge logistic regression, no intercept (the model is symmetric)."""
    w = np.ones(len(y)) if w is None else np.asarray(w, float)
    wsum = w.sum()

    def fg(b):
        z = X @ b
        p = 1 / (1 + np.exp(-z))
        ll = np.sum(w * (np.logaddexp(0, z) - y * z)) / wsum + 0.5 * np.sum(pen * b * b) / wsum
        grad = X.T @ (w * (p - y)) / wsum + pen * b / wsum
        return ll, grad
    return minimize(fg, np.zeros(X.shape[1]), jac=True, method="L-BFGS-B",
                    options={"maxiter": 2000, "gtol": 1e-8}).x


def player_cap_weights(d: pd.DataFrame, cap: int) -> np.ndarray:
    """Down-weight games so no (player, character) pair counts for more than `cap` games: stops one
    prolific player from defining a character's strength."""
    both = pd.concat([d[["pa", "c1"]].set_axis(["p", "c"], axis=1), d[["pb", "c2"]].set_axis(["p", "c"], axis=1)])
    n = both.value_counts()
    na = pd.Series(list(zip(d.pa, d.c1))).map(n).to_numpy(float)
    nb = pd.Series(list(zip(d.pb, d.c2))).map(n).to_numpy(float)
    return np.minimum(1.0, cap / na) * np.minimum(1.0, cap / nb)


def fit_strengths(d: pd.DataFrame, ents: list | None = None, lam: float = 10.0, weights=None,
                  return_beta: bool = False):
    """Skill-adjusted strength per character (log-odds per game, centred on the game-weighted mean)."""
    ents = ents or sorted(set(d.c1) | set(d.c2))
    X = design(d, ents)
    b = fit_logit(X, d.y.to_numpy(float), np.r_[0.0, np.full(len(ents), lam)], weights)
    s = pd.Series(b[1:], index=ents)
    usage = pd.concat([d.c1, d.c2]).value_counts().reindex(ents).fillna(0)
    s = s - np.average(s, weights=usage)
    return (s, b[0]) if return_beta else s


def raw_win_rates(d: pd.DataFrame) -> pd.Series:
    """Unadjusted game win rate per character (non-mirror games)."""
    wins = pd.concat([d.c1[d.y == 1], d.c2[d.y == 0]]).value_counts()
    n = pd.concat([d.c1, d.c2]).value_counts()
    return (wins.reindex(n.index).fillna(0) / n).rename("win_rate")


def event_bootstrap(d: pd.DataFrame, fn, n_boot: int = 100, seed: int = 0) -> list:
    """Re-run fn on datasets made by resampling whole events with replacement (games from one event
    are not independent, so events are the resampling unit)."""
    rng = np.random.default_rng(seed)
    ev = d.event_id.to_numpy()
    uniq, inv = np.unique(ev, return_inverse=True)
    rows_by_event = np.split(np.argsort(inv, kind="stable"), np.cumsum(np.bincount(inv))[:-1])
    out = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        rows = np.concatenate([rows_by_event[i] for i in pick])
        out.append(fn(d.iloc[rows].reset_index(drop=True)))
    return out


def spearman(a: pd.Series, b: pd.Series) -> float:
    common = a.index.intersection(b.index)
    return float(spearmanr(a[common], b[common]).statistic)


def bh(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values (false discovery rate)."""
    p = np.asarray(p, float)
    n = len(p)
    order = np.argsort(p)
    adj = np.empty(n)
    adj[order] = np.minimum.accumulate((p[order] * n / np.arange(1, n + 1))[::-1])[::-1]
    return np.minimum(adj, 1.0)
