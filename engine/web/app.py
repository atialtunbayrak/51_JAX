"""Flask web GUI: play against agents, watch them, the feature demo, a rules sandbox and the
training dashboard.

    python -m engine.web.app        # then open http://127.0.0.1:5051
"""

from __future__ import annotations

import os
from collections import Counter

from flask import Flask, jsonify, render_template, request

from ..action import action_from_dict
from ..agents import RandomAgent
from ..cards import Card
from ..game import GameEngine
from ..meld import enumerate_melds
from ..opening import normal_opening_options, pairs_opening_options

app = Flask(__name__)

# Single in-memory game session (this is a local testing tool, not multi-user).
# "You" are seat 0 (rendered at the bottom). Project default is 3 players.
SESSION: dict = {"state": None, "config": {"num_players": 3, "seed": 1}}


def _find_gosterge_seed(n: int, start: int, limit: int = 5000) -> int:
    """First seed >= `start` where seat 0 ("you") is dealt a duplicate of the gosterge,
    so the gosterge swap (declare double first) is testable."""
    for seed in range(start, start + limit):
        st = GameEngine.new_hand(n, dealer=0, hand_number=0, seed=seed)
        if Counter(st.players[0].hand).get(st.gosterge, 0) >= 1:
            return seed
    return start


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _enriched_legal(state) -> list[dict]:
    """Legal actions as dicts, enriched with human detail for the GUI."""
    actor = state.actor()
    p = state.players[actor]
    hand = Counter(p.hand)
    table = state.phase == "table"
    forced = GameEngine._forced_card(state, actor) if table else None
    melds = enumerate_melds(hand) if table else []
    norm_opts = (normal_opening_options(hand, state.barrier, forced)
                 if table and not p.opened and not p.is_double else [])
    pair_opts = (pairs_opening_options(hand, forced)
                 if table and not p.opened and p.is_double else [])

    out = []
    for a in GameEngine.legal_actions(state):
        d = a.to_dict()
        d["label"] = a.label()
        if a.kind == "open_with" and a.option_index < len(norm_opts):
            ms = norm_opts[a.option_index]
            d["detail"] = " | ".join(m.describe() for m in ms)
            d["value"] = sum(m.value() for m in ms)
            d["cards"] = [c.index for m in ms for c in m.cards]
        elif a.kind == "open_pairs_with" and a.option_index < len(pair_opts):
            pairs, meld = pair_opts[a.option_index]
            bits = [f"{pr.card.label}{'+JK' if pr.with_joker else ''}" for pr in pairs]
            if meld:
                bits.append("[" + meld.describe() + "]")
            d["detail"] = " | ".join(bits)
            d["cards"] = [c.index for pr in pairs for c in pr.cards] + (
                [c.index for c in meld.cards] if meld else [])
        elif a.kind == "lay_meld" and a.meld_index < len(melds):
            m = melds[a.meld_index]
            d["detail"] = m.describe()
            d["value"] = m.value()
            d["cards"] = [c.index for c in sorted(m.cards)]
        elif a.kind == "lay_off":
            from ..meld import swap_joker
            if a.target_pair >= 0:
                d["detail"] = f"{a.card.label} → P{a.target_player}'s joker pair (takes the joker)"
            elif a.card.joker:
                meld = state.players[a.target_player].melds[a.target_meld]
                where = "triplet" if meld.kind == "set" else ("low end" if a.end == 0 else "high end")
                d["detail"] = f"JK → P{a.target_player} meld#{a.target_meld} {where}"
            else:
                meld = state.players[a.target_player].melds[a.target_meld]
                swap = swap_joker(meld, a.card) is not None
                d["detail"] = (f"{a.card.label} → P{a.target_player} meld#{a.target_meld}"
                               + (" (takes the joker)" if swap else ""))
            d["cards"] = [a.card.index]
        elif a.kind in ("discard", "lay_pair", "gosterge_swap", "declare_tur"):
            card = getattr(a, "card", None) or getattr(a, "give_up", None)
            if card is not None:
                d["cards"] = [card.index]
        out.append(d)
    return out


def _payload() -> dict:
    state = SESSION["state"]
    return {
        "state": state.to_dict(reveal_all=True),
        "legal": _enriched_legal(state),
        "config": SESSION["config"],
    }


def _ensure_state():
    if SESSION["state"] is None:
        cfg = SESSION["config"]
        SESSION["state"] = GameEngine.new_hand(cfg["num_players"], dealer=0,
                                               hand_number=0, seed=cfg["seed"])


# --------------------------------------------------------------------------- #
# routes
# --------------------------------------------------------------------------- #
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/state")
def api_state():
    _ensure_state()
    return jsonify(_payload())


@app.route("/api/new", methods=["POST"])
def api_new():
    body = request.get_json(force=True) or {}
    n = int(body.get("num_players", SESSION["config"]["num_players"]))
    seed = int(body.get("seed", SESSION["config"]["seed"]))
    n = max(2, min(4, n))
    if body.get("gosterge"):                       # deal a hand where seat 0 holds a gosterge dup
        seed = _find_gosterge_seed(n, seed)
    SESSION["config"] = {"num_players": n, "seed": seed}
    SESSION["state"] = GameEngine.new_hand(n, dealer=0, hand_number=0, seed=seed)
    return jsonify(_payload())


@app.route("/api/kinds")
def api_kinds():
    """All 53 card kinds, for the hand-editor palette."""
    return jsonify([Card.from_index(i).to_dict() for i in range(53)])


@app.route("/api/set_hand", methods=["POST"])
def api_set_hand():
    """Replace a seat's hand with an arbitrary multiset of card kinds (testing tool).

    Editing breaks the 106-card conservation invariant, so we disable that assertion for
    the rest of the session; everything else (legal actions, scoring) keeps working.
    """
    _ensure_state()
    state = SESSION["state"]
    body = request.get_json(force=True) or {}
    seat = max(0, min(state.num_players - 1, int(body.get("seat", 0))))
    cards = [Card.from_index(int(i)) for i in body.get("cards", [])]
    p = state.players[seat]
    p.hand = cards
    p.sort_hand()
    have = Counter(cards)
    p.known = Counter({c: min(n, have.get(c, 0)) for c, n in p.known.items() if c in have})
    state.enforce_invariant = False
    state.log.append(f"[edit] P{seat} hand set to {len(cards)} cards (invariant check off).")
    return jsonify(_payload())


@app.route("/api/action", methods=["POST"])
def api_action():
    _ensure_state()
    body = request.get_json(force=True)
    action = action_from_dict(body)
    try:
        GameEngine.apply(SESSION["state"], action)
    except ValueError as exc:
        return jsonify({"error": str(exc), **_payload()}), 400
    return jsonify(_payload())


@app.route("/api/random_step", methods=["POST"])
def api_random_step():
    """Let a RandomAgent take one action for whoever is on the clock."""
    _ensure_state()
    state = SESSION["state"]
    if not state.over:
        legal = GameEngine.legal_actions(state)
        agent = RandomAgent(seed=len(state.action_history) * 7 + 1)
        GameEngine.apply(state, agent.choose(state, legal))
    return jsonify(_payload())


@app.route("/api/auto_finish", methods=["POST"])
def api_auto_finish():
    """Play the rest of the hand out with random agents (quick exploration)."""
    _ensure_state()
    state = SESSION["state"]
    steps = 0
    while not state.over and steps < 10000:
        legal = GameEngine.legal_actions(state)
        agent = RandomAgent(seed=len(state.action_history) * 7 + 1)
        GameEngine.apply(state, agent.choose(state, legal))
        steps += 1
    return jsonify(_payload())


# --------------------------------------------------------------------------- #
# agent self-play viewer: watch the trained JAX policy play itself (read-only)
# --------------------------------------------------------------------------- #
def _players(body: dict) -> int:
    return int(body.get("num_players", 3))


@app.route("/api/agent/runs")
def api_agent_runs():
    """Agents for one table size (?players=3 or 4): trained runs, then the heuristic bots."""
    try:
        from . import agent_bridge
        return jsonify({"runs": agent_bridge.list_runs(int(request.args.get("players", 3)))})
    except Exception as exc:                          # jax missing / import error
        return jsonify({"runs": [], "error": str(exc)})


@app.route("/api/agent/new", methods=["POST"])
def api_agent_new():
    """Generate a fresh self-play game for a trained policy; returns step-through frames."""
    from . import agent_bridge
    body = request.get_json(force=True) or {}
    runs = agent_bridge.list_runs(_players(body))
    run = body.get("run_name") or (runs[0] if runs else None)
    seed = int(body.get("seed", 0))
    try:
        out = agent_bridge.play_game(run, seed, num_players=_players(body))
    except (FileNotFoundError, ValueError) as exc:
        return jsonify({"error": str(exc), "runs": runs}), 400
    out["runs"] = runs
    return jsonify(out)


# --------------------------------------------------------------------------- #
# interactive play: you drive seat 0, the chosen agent plays the rest (concealed)
# --------------------------------------------------------------------------- #
@app.route("/api/play/new", methods=["POST"])
def api_play_new():
    from . import agent_bridge
    body = request.get_json(force=True) or {}
    runs = agent_bridge.list_runs(_players(body))
    run = body.get("run_name") or (runs[0] if runs else None)
    try:
        view = agent_bridge.play_new(run, int(body.get("seed", 0)), animate=bool(body.get("animate")),
                                     num_players=_players(body))
    except (FileNotFoundError, ValueError) as exc:
        return jsonify({"error": str(exc), "runs": runs}), 400
    view["runs"] = runs
    return jsonify(view)


@app.route("/api/play/action", methods=["POST"])
def api_play_action():
    from . import agent_bridge
    body = request.get_json(force=True) or {}
    return jsonify(agent_bridge.play_action(int(body["index"]), animate=bool(body.get("animate"))))


# --------------------------------------------------------------------------- #
# match play: 11 hands vs the agent with a running score sheet
# --------------------------------------------------------------------------- #
@app.route("/api/match/new", methods=["POST"])
def api_match_new():
    from . import agent_bridge
    body = request.get_json(force=True) or {}
    runs = agent_bridge.list_runs(_players(body))
    run = body.get("run_name") or (runs[0] if runs else None)
    try:
        view = agent_bridge.match_new(run, int(body.get("seed", 0)), animate=bool(body.get("animate")),
                                      num_players=_players(body))
    except (FileNotFoundError, ValueError) as exc:
        return jsonify({"error": str(exc), "runs": runs}), 400
    return jsonify(view)


@app.route("/api/match/action", methods=["POST"])
def api_match_action():
    from . import agent_bridge
    body = request.get_json(force=True) or {}
    return jsonify(agent_bridge.match_action(int(body["index"]), animate=bool(body.get("animate"))))


@app.route("/api/match/state")
def api_match_state():
    from . import agent_bridge
    return jsonify(agent_bridge.match_state())


@app.route("/api/match/next", methods=["POST"])
def api_match_next():
    from . import agent_bridge
    body = request.get_json(silent=True) or {}
    return jsonify(agent_bridge.match_next(animate=bool(body.get("animate"))))


# --------------------------------------------------------------------------- #
# feature demo (JAX engine): one-click positions for each rule / feature
# --------------------------------------------------------------------------- #
@app.route("/api/demo/list")
def api_demo_list():
    from . import agent_bridge
    return jsonify({"scenarios": agent_bridge.demo_list()})


@app.route("/api/demo/load", methods=["POST"])
def api_demo_load():
    from . import agent_bridge
    body = request.get_json(force=True) or {}
    return jsonify(agent_bridge.demo_load(body["id"]))


@app.route("/api/demo/action", methods=["POST"])
def api_demo_action():
    from . import agent_bridge
    body = request.get_json(force=True) or {}
    return jsonify(agent_bridge.demo_action(int(body["index"])))


@app.route("/api/demo/bot", methods=["POST"])
def api_demo_bot():
    from . import agent_bridge
    return jsonify(agent_bridge.demo_bot())


# --------------------------------------------------------------------------- #
# training dashboard: live view of JAX/checkpoints/<P>p/<run>_log.jsonl and the trainer's stdout
# --------------------------------------------------------------------------- #
_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_CKPT = os.path.join(_REPO, "JAX", "checkpoints")


def _run_paths(key: str):
    """'3p/name' -> (log path, stdout path); None for anything outside JAX/checkpoints/<P>p."""
    folder, _, name = key.partition("/")
    if folder not in ("3p", "4p") or not name or name != os.path.basename(name):
        return None
    d = os.path.join(_CKPT, folder)
    return os.path.join(d, f"{name}_log.jsonl"), os.path.join(d, f"{name}.out")


def _run_meta(key: str) -> dict:
    import re
    import time as _time
    log, out = _run_paths(key)
    total = None
    if os.path.exists(out):
        with open(out, encoding="utf-8", errors="replace") as f:
            for line in f:
                m = re.match(r"train \S+: (\d+) iters", line)
                if m:
                    total = int(m.group(1))
                    break
    mtime = max(os.path.getmtime(x) for x in (log, out) if os.path.exists(x))
    return {"name": key, "total": total, "mtime": mtime, "running": _time.time() - mtime < 300}


@app.route("/dashboard")
def dashboard():
    return render_template("dashboard.html")


@app.route("/api/train/runs")
def api_train_runs():
    import glob
    keys = []
    for folder in ("3p", "4p"):
        for f in glob.glob(os.path.join(_CKPT, folder, "*_log.jsonl")):
            keys.append(f"{folder}/{os.path.basename(f)[:-len('_log.jsonl')]}")
    runs = sorted((_run_meta(k) for k in keys), key=lambda r: -r["mtime"])
    return jsonify({"runs": runs})


@app.route("/api/train/log/<path:key>")
def api_train_log(key: str):
    import json as _json
    paths = _run_paths(key)
    if paths is None:
        return jsonify({"error": "unknown run"}), 404
    log, out = paths
    recs = []
    if os.path.exists(log):
        with open(log, encoding="utf-8") as f:
            for line in f:
                try:
                    recs.append(_json.loads(line))
                except ValueError:
                    pass
    tail = ""
    if os.path.exists(out):
        with open(out, encoding="utf-8", errors="replace") as f:
            tail = "".join(l for l in f.readlines()[-40:] if "cuda_" not in l and "Source Location" not in l)
    return jsonify({"meta": _run_meta(key) if recs or tail else None, "records": recs, "tail": tail})


def _start_warmup() -> None:
    """Compile the best agent in the background (only in the serving process, not the
    debug reloader's file watcher)."""
    if os.environ.get("WERKZEUG_RUN_MAIN") != "true":
        return
    import threading

    def _go():
        from . import agent_bridge
        agent_bridge.warmup()
    threading.Thread(target=_go, daemon=True).start()


if __name__ == "__main__":
    _start_warmup()
    port = int(os.environ.get("PORT", "5051"))
    app.run(host="127.0.0.1", port=port, debug=True)
