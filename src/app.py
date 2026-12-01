# Contains Claude generated code

"""
app.py  —  Smash Ultimate matchup dashboard (PM deliverables 1-6).

Run from the project root:
    pip install streamlit
    streamlit run src/app.py

Needs data/models/ from step 05 (python src/05_build_models.py).
Character icons: optional, from data/models/character_icons.csv (python src/06_fetch_icons.py).
"""

from pathlib import Path
import sys

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

sys.path.insert(0, str(Path(__file__).resolve().parent))
from predict import SmashModel  # noqa: E402
import bracket as br  # noqa: E402

NONE = "—"

st.set_page_config(page_title="Smash Ultimate Matchups", layout="wide")


@st.cache_resource
def load_model() -> SmashModel:
    return SmashModel()


@st.cache_data
def load_icons() -> dict:
    f = Path(__file__).resolve().parents[1] / "data" / "models" / "character_icons.csv"
    if not f.exists():
        return {}
    icons = pd.read_csv(f)
    return dict(zip(icons.char, icons.url))


m = load_model()
icons = load_icons()


def icon(char: str, width: int = 40):
    url = icons.get(char)
    if url:
        st.image(url, width=width)


def pct(p: float) -> str:
    return "<1%" if p < 0.005 else ">99%" if p > 0.995 else f"{p:.0%}"


def char_label(char: str, share: float | None = None) -> str:
    return f"{char} {share:.0%}" if share is not None else char


# ── header ─────────────────────────────────────────────────────────────

st.title("Smash Ultimate matchup predictor")
st.caption("US offline singles events with 32+ entrants, 2019 to 2026, from start.gg.")
tab_predict, tab_seed = st.tabs(["Matchup predictor", "Auto-seeder"])


def predictor_tab():
    st.caption("Pick two players, two characters, or both.")


    best_of = st.radio("Set length", [3, 5], format_func=lambda n: f"Best of {n}", horizontal=True)
    st.divider()


    # ── one column per side ────────────────────────────────────────────────

    def side(col, key: str, title: str):
        """Player search -> character split -> character picker. Returns (player_id, character)."""
        with col:
            st.subheader(title)

            # 1. search by start.gg tag
            query = st.text_input("start.gg tag", key=f"q_{key}", placeholder="e.g. Sparg0")
            pid = None
            if query.strip():
                hits = m.search(query, limit=15)
                if hits.empty:
                    st.warning(f"No player found for '{query}'.")
                else:
                    options = [None] + list(hits.index)
                    pid = st.selectbox(
                        "Which player?", options, key=f"p_{key}",
                        format_func=lambda p: NONE if p is None else m.label(p),
                        index=1 if len(hits) == 1 else 0,
                    )

            # 2. character split for the chosen player
            if pid is not None:
                split = m.usage(pid)
                if split is None:
                    st.info("No character data reported for this player.")
                else:
                    window = m.usage_tbl.loc[m.usage_tbl.player_id == pid, "window"].iat[0]
                    st.markdown(f"**Most-used characters** ({window})")
                    for char, share in split:
                        c_icon, c_bar = st.columns([1, 6])
                        with c_icon:
                            if char != "Other":
                                icon(char, width=36)
                        with c_bar:
                            st.progress(min(max(share, 0.0), 1.0), text=char_label(char, share))

            # 3. character picker (main character first when known)
            main = m.main_char(pid) if pid is not None else None
            chars = sorted(m.characters)
            if main:
                chars = [main] + [c for c in chars if c != main]
            char = st.selectbox("Character", [NONE] + chars, key=f"c_{key}")
            char = None if char == NONE else char
            if char:
                icon(char, width=64)
            return pid, char


    left, right = st.columns(2, gap="large")
    pa, ca = side(left, "a", "Player 1")
    pb, cb = side(right, "b", "Player 2")
    st.divider()


    # ── 4 + 5: prediction ──────────────────────────────────────────────────

    def name(pid, char, fallback):
        if pid is not None:
            tag = m.players.at[pid, "tag"]
            return f"{tag} ({char})" if char else tag
        return char or fallback


    both_players = pa is not None and pb is not None
    both_chars = ca is not None and cb is not None

    if both_players and pa == pb:
        st.warning("Pick two different players.")
    elif not both_players and not both_chars:
        st.info("Select two players, two characters, or both to see a prediction.")
    else:
        res = m.predict(pa if both_players else None, pb if both_players else None,
                        ca if both_chars or both_players else None,
                        cb if both_chars or both_players else None, best_of=best_of)
        # use the characters the model actually used (a missing pick is filled with that player's main)
        used_a, used_b = res["char_a"], res["char_b"]
        n1 = name(pa if both_players else None, used_a, "Player 1")
        n2 = name(pb if both_players else None, used_b, "Player 2")
        if both_players and (used_a, used_b) != (ca, cb) and used_a and used_b:
            st.caption("One character wasn't picked, so that player's most-used character is assumed.")

        st.subheader("Prediction")
        st.caption({"players + characters": "Players' ratings plus the character matchup.",
                    "characters only": "Character matchup alone, assuming two equally skilled players.",
                    "players only": "Players' ratings only (no characters selected)."}[res["mode"]])
        if "headline" in res:
            st.markdown(f"### {res['headline']}")

        c1, c2, c3 = st.columns([2, 1, 2])
        with c1:
            st.metric(n1, pct(res["p_set"]))
        with c2:
            st.markdown(f"<h2 style='text-align:center'>{res['set_split']}</h2>", unsafe_allow_html=True)
        with c3:
            st.metric(n2, pct(1 - res["p_set"]))
        st.progress(res["p_set"], text=f"Set win chance, best of {best_of}")
        st.caption(f"Per game: {res['game_split']}. The set figure assumes games are independent.")
        for note in res["notes"]:
            st.warning(note)
        if used_a and used_b:
            experts_panel(used_a, used_b)


def experts_panel(char_a: str, char_b: str):
    """Pitch spec for the matchup view: games observed, win rate, uncertainty, adjusted estimate,
    expert expectation, and the difference between the data and expert opinion."""
    v = m.vs_experts(char_a, char_b)
    if v is None:
        return
    st.divider()
    st.subheader("Data vs experts")
    st.caption("Expert view: the UltRank official tier list #4 (May 2026, 73 top players). Data view: skill-adjusted "
               "results from US tournaments. Characters the tier list ranks together (e.g. Peach and Daisy) share their ranks.")

    cols = st.columns(2, gap="large")
    for col, c in zip(cols, (char_a, char_b)):
        e = v["characters"][c]
        with col:
            ic, txt = st.columns([1, 5])
            with ic:
                icon(c, width=44)
            with txt:
                st.markdown(f"**{c}**  \nExperts: **{e['tier_2026']}** tier, #{e['expert_rank']} of 82  \n"
                            f"Data: #{e['data_rank']} (95% interval {e['data_rank_lo']}-{e['data_rank_hi']})")
                st.caption(e["verdict"].capitalize() + ".")

    o = v["observed"]
    k1, k2, k3 = st.columns(3)
    with k1:
        st.metric("Games observed", f"{o['games']:,}")
    with k2:
        if o["games"]:
            st.metric(f"{char_a} observed win rate", f"{100 * o['win_pct']:.1f}%",
                      help="Share of games won, all players. Uncertainty: 95% Wilson interval.")
            st.caption(f"95% interval {100 * o['ci'][0]:.1f}-{100 * o['ci'][1]:.1f}%")
        else:
            st.metric(f"{char_a} observed win rate", "no games")
    with k3:
        st.metric(f"{char_a} skill-adjusted", f"{100 * v['adjusted_pct']:.1f}%",
                  help="Chance of winning a game between two equally rated players (the matchup model).")
        st.caption("between equally rated players")
    st.markdown(f"**Expert expectation.** {v['expected']}")
    box = {True: st.success, False: st.error, None: st.info}[v["agree"]]
    box(v["difference"])
    if o["games"] and v["clear"] and o["ci"][0] <= 0.5 <= o["ci"][1]:
        st.caption("The raw record is close to even but the skill-adjusted figure isn't: the two characters' players "
                   "differ in rating, and adjusting for that reveals the edge.")
    if o["games"] and o["games"] < 100:
        st.caption(f"Only {o['games']} games: the skill-adjusted figure leans on each character's overall strength.")


NEW_PLAYER = -1          # dropdown value for "not in the data: seed as a new player"


@st.cache_data(show_spinner=False, max_entries=5000)
def candidates(line: str) -> list:
    """Player ids matching a tag, best match first (cached: searching is the slow part)."""
    return [int(p) for p in m.search(line, limit=10).index]


@st.cache_data(show_spinner=False, max_entries=5000)
def resolve(line: str):
    """One tag -> (player_id or None, note). Exact tag matches win; ties go to the most active."""
    hits = m.search(line, limit=10)
    if hits.empty:
        return None, "not found: seeded as a new player"
    exact = hits[hits.tag.str.lower() == line.lower()]
    active = exact[exact.sets_last_12m >= 10]
    if len(active) > 1:      # only worth flagging when more than one ACTIVE player uses the tag
        others = ", ".join(m.label(p) for p in active.index[1:3])
        return int(exact.index[0]), f"{len(active)} active players use this tag: picked {m.label(exact.index[0])}; also {others}"
    if len(exact) >= 1:      # one exact match, or several but only one of them active
        return int(exact.index[0]), ""
    return int(hits.index[0]), f"no exact match: using closest, {m.label(hits.index[0])}"


def pick_player(line: str, guess, note: str, i: int):
    """Dropdown to confirm or change who an entrant line refers to (like the 1v1 predictor).
    Manual picks are kept per tag in session state, so they survive hiding the dropdown or
    editing other lines of the entrant list."""
    picks = st.session_state.setdefault("seed_picks", {})
    options = candidates(line) + [NEW_PLAYER]
    current = picks.get(line, NEW_PLAYER if guess is None else guess)
    default = options.index(current) if current in options else len(options) - 1
    label = line + (f"  ·  {note}" if note and line not in picks else "")
    pid = st.selectbox(label, options, index=default, key=f"pick_{i}_{line}",
                       format_func=lambda p: "New player (not in the data)" if p == NEW_PLAYER
                       else m.label(p))
    if pid != (NEW_PLAYER if guess is None else guess) or line in picks:
        picks[line] = pid
    return None if pid == NEW_PLAYER else pid


@st.cache_data(show_spinner=False)
def seeding_and_bracket(ids: tuple, names: tuple, use_chars: bool, best_of: int):
    """Seeding table, predicted bracket and simulated odds (cached per field)."""
    table, P = m.seed(list(ids), names=list(names), use_chars=use_chars, best_of=best_of, return_probs=True)
    b = br.build(len(ids))
    res, place = br.predict(b, P)
    odds = br.simulate(b, P, n_sims=2000 if len(ids) <= 64 else 1000)
    table = table.assign(player_id=table.player_id.astype("Int64"), rank=table["rank"].astype("Int64"),
                         predicted_finish=place, win_event=odds["win"].round(4), top_8=odds["top8"].round(4))
    return table, b, res


def seeder_tab():
    st.caption("Paste the entrants, one start.gg tag per line. Each player is assumed to use "
               "their most-used character; the seeding orders players by their average chance of "
               "beating everyone else in the field.")
    text = st.text_area("Entrants", key="entrants", height=220, placeholder="Sparg0\nSonix\nHurt\n...")
    c1, c2 = st.columns(2)
    with c1:
        use_chars = st.checkbox("Use character matchups", value=True, key="seed_chars")
    with c2:
        bo = st.radio("Sets are", [3, 5], format_func=lambda n: f"Best of {n}", horizontal=True, key="seed_bo")

    lines = list(dict.fromkeys(l.strip() for l in text.splitlines() if l.strip()))   # drop blanks + repeats
    if len(lines) < 2:
        st.info("Enter at least two players.")
        return
    if len(lines) > 256:
        st.warning("The auto-seeder handles up to 256 entrants.")
        return

    # ── confirm or change who each entrant is ──
    guesses = [resolve(l) for l in lines]
    flagged = [i for i, (_, note) in enumerate(guesses) if note]
    ids = [g for g, _ in guesses]
    with st.expander(f"Check players ({len(flagged)} to review)" if flagged else "Check players",
                     expanded=bool(flagged)):
        st.caption("Each entrant is matched to a start.gg player automatically. Use the dropdowns to "
                   "pick a different player when a tag is shared or the match is wrong.")
        show_all = st.checkbox("Show every entrant", value=not flagged and len(lines) <= 30, key="seed_show_all")
        n_manual = sum(l in st.session_state.get("seed_picks", {}) for l in lines)
        if n_manual:
            st.caption(f"{n_manual} entrant(s) changed by hand.")
        for i, (line, (guess, note)) in enumerate(zip(lines, guesses)):
            if show_all or i in flagged:
                ids[i] = pick_player(line, guess, note, i)
            elif line in st.session_state.get("seed_picks", {}):          # keep an earlier manual pick
                v = st.session_state["seed_picks"][line]
                ids[i] = None if v == NEW_PLAYER else v

    dupes = {p for p in ids if p is not None and ids.count(p) > 1}
    if dupes:
        st.warning("These entrants point to the same player: "
                   + ", ".join(m.players.at[p, "tag"] for p in dupes)
                   + ". Change one of them under Check players; until then each is seeded once.")
        keep, seen = [], set()
        for i, p in enumerate(ids):
            if p is None or p not in seen:
                keep.append(i)
                seen.add(p)
        lines, ids = [lines[i] for i in keep], [ids[i] for i in keep]

    with st.spinner("Seeding and simulating the bracket ..."):
        table, b, res = seeding_and_bracket(tuple(None if p is None else int(p) for p in ids),
                                            tuple(lines), use_chars, bo)

    # ── seeding table ──
    st.subheader("Seeding")
    show = table.drop(columns="player_id").assign(
        avg_win_chance=lambda d: (100 * d.avg_win_chance).round(1).astype(str) + "%",
        win_event=lambda d: d.win_event.map(pct), top_8=lambda d: d.top_8.map(pct))
    show = show.rename(columns={"avg_win_chance": "avg win chance", "predicted_finish": "predicted finish",
                                "win_event": "wins event", "top_8": "top 8"})
    st.dataframe(show, hide_index=True, use_container_width=True)
    st.caption("**Predicted finish**: placement if every match goes to the favourite. **Wins event / top 8**: "
               "share of simulated brackets in which the player wins or finishes top 8.")
    st.download_button("Download seeding (CSV)", table.to_csv(index=False), file_name="auto_seeding.csv",
                       mime="text/csv")

    # ── predicted bracket ──
    st.subheader("Predicted bracket")
    st.caption("Double elimination, seeded as above; the top seeds get any byes. Each match shows the "
               "more likely winner (bold) and their chance of winning that set.")
    names = table.player.astype(str).tolist()
    v1, v2 = st.columns([1, 2])
    with v1:
        view = st.radio("Show", ["Full bracket", "Top 8"], horizontal=True, key="br_view")
    with v2:
        hl = st.selectbox("Highlight a player's path", [None] + list(range(len(names))), key="br_hl",
                          format_func=lambda i: "—" if i is None else f"{i + 1}. {names[i]}")
    top8 = view == "Top 8"
    parts = [("Winners bracket", br.to_svg(b, res, names, "winners", hl, top8)),
             ("Losers bracket", br.to_svg(b, res, names, "losers", hl, top8)),
             ("Grand final", br.to_svg(b, res, names, "final", hl))]
    tabs = st.tabs([h for h, s in parts if s])
    for tab, (h, svg) in zip(tabs, [p for p in parts if p[1]]):
        with tab:
            w, ht = br.svg_size(svg)
            components.html(f"<div style='background:#f6f7f9;border-radius:8px;padding:12px;"
                            f"overflow:auto;max-height:{680}px'>{svg}</div>", height=min(ht + 40, 720),
                            scrolling=False)
    d1, d2 = st.columns(2)
    full = [(h, br.to_svg(b, res, names, part, hl)) for h, part in
            (("Winners bracket", "winners"), ("Losers bracket", "losers"), ("Grand final", "final"))]
    with d1:
        st.download_button("Download bracket (HTML)", br.page(full, "Predicted bracket"),
                           file_name="predicted_bracket.html", mime="text/html")
    with d2:
        st.download_button("Download matches (CSV)", pd.DataFrame(br.match_table(b, res, names)).to_csv(index=False),
                           file_name="predicted_matches.csv", mime="text/csv")


with tab_predict:
    predictor_tab()
with tab_seed:
    seeder_tab()

with st.expander("How this works"):
    st.markdown(
        "- **Ratings:** Glicko-2 over 2.8M completed sets. Ratings pick the winner of about 76% of 2026 sets.\n"
        "- **Rank:** among players with 10+ sets in the last 12 months and a settled rating (RD ≤ 100).\n"
        "- **Characters:** a matchup model fitted on 1.41M games with both characters reported, "
        "after accounting for player ratings. Matchups with few games are pulled toward each "
        "character's overall strength.\n"
        "- **Limits:** characters are reported for about 18% of sets, mostly 2024 to 2026; "
        "character choice adds only a little predictive power once skill is known.\n"
        "- **Auto-seeder:** for every pair of entrants, the chance each wins a set (ratings + each "
        "player's most-used character); players are seeded by their average chance against the field.\n"
        "- **Data vs experts:** each character's UltRank tier (official tier list #4, May 2026) and its rank in the "
        "skill-adjusted data with a 95% interval; for the matchup, the games observed, the observed win rate with a 95% "
        "interval, the skill-adjusted estimate, what the tier list implies, and whether the data clearly agrees.\n"
        "- **Predicted bracket:** a standard double-elimination bracket from that seeding. Each match "
        "goes to the more likely winner; the event odds come from playing the whole bracket out "
        "2,000 times with those set probabilities."
    )
