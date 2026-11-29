"""Watch and play against the JAX agents in the web GUI.

Games run in the JAX environment and each state is converted to the JSON the GUI renders.
Agents are listed per table size from JAX/checkpoints/3p and JAX/checkpoints/4p. This runs on
the CPU (`JAX_PLATFORMS=cpu`) so it never competes with a training run for the GPU.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")        # never grab the trainer's GPU

_ROOT = Path(__file__).resolve().parents[2]
_JAX = _ROOT / "JAX"
if str(_JAX) not in sys.path:
    sys.path.insert(0, str(_JAX))

import numpy as np
import jax
import jax.numpy as jnp

from ellibir_jax.env import EllibirEnv, MELD_CARDS, MELD_VALUE, PENALTY, JOKER
from ellibir_jax import action as A
from ellibir_jax.state import K
from ellibir_jax.train import network as net, checkpoint, baselines
import ellibir_jax.observation as obs_mod
from ..cards import Card

# hard-coded strategy heuristics (not checkpoints); shown in the dropdown as "heuristic: NAME"
_HEURISTICS = {f"heuristic: {name}": fn for name, fn in baselines.HEURISTICS.items()}

_MELD_CARDS = np.asarray(MELD_CARDS)
_MELD_VALUE = np.asarray(MELD_VALUE)
from ellibir_jax import goout as _goout, tables as _tables          # noqa: E402
_MELD_KIND = np.asarray(_tables.MELD_KIND_NP)
_RUN_SUIT, _RUN_START, _RUN_END = (np.asarray(_goout._NP[k]) for k in ("RUN_SUIT", "RUN_START", "RUN_END"))
_PENALTY = np.asarray(PENALTY)
_FINISH_TYPES = ["normal", "elden", "elden+joker", "tur"]
PLAYER_COUNTS = (3, 4)
_CACHE: dict = {}                                     # (run_name, P) -> (env, params, step_fn)
_ENVS: dict = {}


def _env(num_players: int) -> EllibirEnv:
    P = int(num_players)
    if P not in PLAYER_COUNTS:
        raise ValueError(f"tables have {' or '.join(map(str, PLAYER_COUNTS))} players, not {P}")
    if P not in _ENVS:
        _ENVS[P] = EllibirEnv(P)
    return _ENVS[P]


def list_runs(num_players: int = 3) -> list[str]:
    """Agents for one table size: trained runs in JAX/checkpoints/<P>p (the one named in BEST.txt
    first, then newest first), then the heuristic bots, which fit any table size."""
    d = Path(checkpoint.run_dir(int(num_players)))
    files = sorted(d.glob("*_latest.pkl"), key=lambda p: p.stat().st_mtime, reverse=True) if d.is_dir() else []
    runs = [p.name[: -len("_latest.pkl")] for p in files
            if not p.name.startswith(("smoke", "gpu_smoke"))]
    best_file = d / "BEST.txt"
    best = best_file.read_text(encoding="utf-8").strip() if best_file.exists() else ""
    if best in runs:
        runs.remove(best)
        runs.insert(0, best)
    return runs + list(_HEURISTICS)


_JIT: dict = {}


def _jstep(env):
    """Jitted `refresh(_transition(s, a))` for the human's moves (the agents' step_fn is jitted
    too) -- un-jitted, every move re-ran the go-out search op by op and took seconds."""
    k = ("step", id(env))
    if k not in _JIT:
        _JIT[k] = jax.jit(lambda s, a: env.refresh(env._transition(s, a)))
    return _JIT[k]


def _jdeal(env):
    k = ("deal", id(env))
    if k not in _JIT:
        _JIT[k] = jax.jit(lambda key, dealer: env.refresh(env._deal(key, dealer)))
    return _JIT[k]


def _load(run_name: str, num_players: int = 3):
    env = _env(num_players)
    ck = (run_name, env.P)
    if ck in _CACHE:
        return _CACHE[ck]
    if run_name in _HEURISTICS:
        act_fn = _HEURISTICS[run_name]

        @jax.jit
        def step_fn(params, state, key):
            a = env.legalize(state, act_fn(state, state.legal_action_mask))   # log what's applied
            return env.refresh(env._transition(state, a)), a
        _CACHE[ck] = (env, None, step_fn)
        return _CACHE[ck]

    d = checkpoint.run_dir(env.P)
    path = checkpoint.latest(d, run_name) if Path(run_name).name == run_name else None
    if path is None:
        raise FileNotFoundError(f"no checkpoint for run '{run_name}' in JAX/checkpoints/{env.P}p")
    params = checkpoint.load_params(path)
    need = obs_mod.obs_dims(env.P)["base"]
    if checkpoint.base_obs_dim(params) != need:
        raise ValueError(f"'{run_name}' was not trained for {env.P}-player tables")

    @jax.jit
    def step_fn(params, state, key):
        logits, _ = net.forward(params, env.observe(state, state.current_player))
        a = env.legalize(state, net.sample(key, logits, state.legal_action_mask))
        return env.refresh(env._transition(state, a)), a
    _CACHE[ck] = (env, params, step_fn)
    return _CACHE[ck]


# --------------------------------------------------------------------------- #
# state -> GUI JSON
# --------------------------------------------------------------------------- #
def _cards(counts) -> list[dict]:
    out = []
    for k in range(len(counts)):
        out.extend(Card.from_index(k).to_dict() for _ in range(int(counts[k])))
    return out


def _meld_cards(m) -> list[dict]:
    """A meld's cards in display order: a run left to right in increasing value (an ace after a
    king sits rightmost; the A..A run has one at each end) with each joker in the cell it stands
    for (`as`); a set in suit order, jokers last."""
    m = int(m)
    cnt = np.asarray(_MELD_CARDS[m]).astype(int).copy()
    if int(_MELD_KIND[m]) != 0:
        return _cards(cnt)
    suit, a, b = int(_RUN_SUIT[m]), int(_RUN_START[m]), int(_RUN_END[m])
    out = []
    for v in range(a, b + 1):
        k = suit * 13 + (0 if v == 14 else v - 1)
        if cnt[k] > 0:
            cnt[k] -= 1
            out.append(Card.from_index(k).to_dict())
        else:
            out.append({**Card.from_index(JOKER).to_dict(), "as": Card.from_index(k).label})
    return out


def _pairs(pc) -> list[dict]:
    """Pair-card counts [K] -> [{cards, with_joker}]: two copies of a kind is a natural pair; a
    leftover single natural + a joker is a joker pair."""
    out = []
    jokers = int(pc[JOKER])
    for k in range(len(pc)):
        if k == JOKER:
            continue
        c = int(pc[k])
        for _ in range(c // 2):
            d = Card.from_index(k).to_dict()
            out.append({"cards": [d, d], "with_joker": False})
        if c % 2 and jokers > 0:
            out.append({"cards": [Card.from_index(k).to_dict(), Card.from_index(JOKER).to_dict()],
                        "with_joker": True})
            jokers -= 1
    return out


def _state_dict(env, s, human_seat=None) -> dict:
    """One JAX State -> the GUI's JSON shape. `human_seat` set = conceal every
    other seat's concealed hand (public zones and hand size still show)."""
    P = env.P
    hands, known = np.asarray(s.hands), np.asarray(s.known)
    opened, is_double = np.asarray(s.opened), np.asarray(s.is_double)
    score, meld_ids = np.asarray(s.score), np.asarray(s.meld_ids)
    pair_count, pair_cards = np.asarray(s.pair_count), np.asarray(s.pair_cards)
    discard, owners = np.asarray(s.discard), np.asarray(s.discard_owner)
    discard_len = int(s.discard_len)
    fin, taken = int(s.finisher), int(s.taken_card)
    players = []
    for p in range(P):
        cnt = hands[p]
        melds = [{"cards": _meld_cards(m), "value": int(_MELD_VALUE[int(m)])}
                 for m in meld_ids[p] if int(m) >= 0]
        reveal = human_seat is None or p == human_seat
        players.append({
            "seat": p, "opened": bool(opened[p]), "is_double": bool(is_double[p]),
            "score": int(score[p]), "hand_size": int(cnt.sum()),
            "hand_penalty": int((cnt * _PENALTY).sum()) if reveal else None,
            "hand": _cards(cnt) if reveal else None, "known": _cards(np.minimum(known[p], cnt)),
            "melds": melds, "staged": [], "pairs": _pairs(pair_cards[p]), "pair_count": int(pair_count[p]),
            "showed_gosterge": bool(np.asarray(s.gosterge_revealed)[p]),
        })
    disc = [Card.from_index(int(discard[i])).to_dict() for i in range(discard_len)]
    return {
        "num_players": P, "dealer": int(s.dealer), "hand_number": 0,
        "to_act": int(s.to_act), "actor": int(s.current_player),
        "phase": "draw" if int(s.phase) == 0 else "table",
        "barrier": int(s.barrier), "double_declared": bool(s.double_declared),
        "tur_declared": bool(s.tur_declared), "tur_player": int(s.tur_player),
        "stock_size": max(int(s.stock_top) + 1, 0),
        "gosterge": Card.from_index(max(int(s.gosterge), 0)).to_dict(),
        "gosterge_available": bool(s.gosterge_available),
        "gosterge_swapped_by": int(s.gosterge_swapped_by) if int(s.gosterge_swapped_by) >= 0 else None,
        "gosterge_slot": (Card.from_index(int(np.asarray(s.deck)[0])).to_dict()
                          if int(s.gosterge_swapped_by) >= 0 and int(s.stock_top) >= 0 else None),
        "gosterge_swapping": bool(s.gosterge_swapping),
        "starter": (int(s.dealer) + 1) % P, "starter_public_card": None,
        "discard_top": disc[-1] if disc else None,
        "discard_top_locked": bool(discard_len and int(s.locked_discard_index) == discard_len - 1),
        "discard_size": discard_len, "discard": disc,
        "discard_by": [int(owners[i]) for i in range(discard_len)],
        "contest_stage": int(s.contest_stage), "contest_taker": int(s.contest_taker),
        "contest_discarder": int(s.contest_discarder), "last_discarder": int(s.last_discarder),
        "took_discard": bool(s.took_discard),
        "taken_card": Card.from_index(taken).to_dict() if taken >= 0 else None,
        "received_card": (Card.from_index(int(s.received_card)).to_dict()
                          if int(s.received_card) >= 0 else None),
        "over": bool(s.terminated), "finisher": fin if fin >= 0 else None,
        "finish_type": _FINISH_TYPES[int(s.finish_type)],
        "players": players,
    }


# --------------------------------------------------------------------------- #
# describing moves
# --------------------------------------------------------------------------- #
_SIMPLE = {A.A_DRAW: "draws from stock", A.A_TAKE_DISCARD: "takes the top discard",
           A.A_DECLARE_DOUBLE: "declares DOUBLE", A.A_DECLARE_TUR: "declares TUR (discards a joker)",
           A.A_REVEAL_GOSTERGE: "shows the gösterge", A.A_ALLOW: "allows the pickup",
           A.A_BLOCK: "OBJECTS - declares double", A.A_COUNTER: "COUNTERS - declares double",
           A.A_DECLINE: "gives it up, draws stock"}


def _slot_info(s, i: int) -> dict:
    """What PLAY slot `i` lays down: {melds: [[cards]], pairs: [[c, c]], cards, text, detail}."""
    f = np.asarray(s.cand_feat[i])
    sc = f[K:]
    melds = [_meld_cards(m) for m in np.asarray(s.cand_melds[i]) if int(m) >= 0]
    prs = _pairs(np.asarray(s.cand_pairs[i]))
    parts = ["[" + " ".join(c["label"] for c in m) + "]" for m in melds]
    if prs:
        parts.append(f"{len(prs)} pairs")
    lay = _cards(np.asarray(s.go_lay)) if bool(np.asarray(s.cand_layoff)[i]) else []
    if lay:
        parts.append("+ lays off " + " ".join(c["label"] for c in lay))
    goes_out, pts, isl = sc[4] > 0.5, int(round(sc[0] * 100)), int(round(sc[8] * 16))
    verb = "goes out with" if goes_out else ("opens with" if sc[14] > 0.5 else "lays down")
    if goes_out and not melds and not prs:
        verb, parts = "goes out by laying off", [" ".join(c["label"] for c in lay)]
    bits = []
    if pts and sc[15] < 0.5:
        bits.append(f"{pts}p")
    if goes_out:
        bits.append("goes out")
    if sc[13] > 0.5:
        bits.append("swaps in the gösterge")
    if isl:
        bits.append(f"{isl} işler")
    if sc[6] < 0.01 and not goes_out and int(np.asarray(s.hands[s.to_act])[JOKER]) > 0:
        bits.append("keeps the joker")
    if sc[5] > 0.5:
        bits.append("discards the joker (x4)")
    cards = [c for m in melds for c in m] + [c for p in prs for c in p["cards"]] + lay
    return {"text": f"{verb} {' '.join(parts)}", "detail": " | ".join(bits), "cards": cards}


def _swap_step(a, s) -> str | None:
    """'start' / 'give' when `a` is part of the gösterge swap in state `s`, else None."""
    if s is None:
        return None
    if a == A.A_REVEAL_GOSTERGE and int(s.phase) == 1 and bool(np.asarray(s.gosterge_revealed)[int(s.to_act)]):
        return "start"
    if A.is_discard(a) and bool(s.gosterge_swapping):
        return "give"
    return None


def _describe(a, s=None) -> str:
    a = int(a)
    step = _swap_step(a, s)
    if step == "start":
        return f"swaps the gösterge {Card.from_index(max(int(s.gosterge), 0)).label} (then picks the card for its slot)"
    if step == "give":
        return f"puts {Card.from_index(a - A.DISCARD_BASE).label} in the gösterge slot"
    if a in _SIMPLE:
        return _SIMPLE[a]
    if A.is_play(a):
        return _slot_info(s, a - A.PLAY_BASE)["text"] if s is not None else "lays down"
    if A.is_layoff(a):
        return f"lays off {Card.from_index(a - A.LAYOFF_BASE).label}"
    if A.is_discard(a):
        return f"discards {Card.from_index(a - A.DISCARD_BASE).label}"
    return f"action {a}"


_CONTEST_ALT = {A.A_ALLOW: "letting it go", A.A_BLOCK: "objecting by declaring double",
                A.A_COUNTER: "countering with double and taking it anyway",
                A.A_DECLINE: "giving it up and drawing from stock"}


def _narrate(s, a, ns) -> tuple[str, str | None]:
    """(what the seat did, the alternatives it passed on) for move `a` from `s` to `ns`."""
    a = int(a)
    top = int(s.discard[max(int(s.discard_len) - 1, 0)]) if int(s.discard_len) else -1
    card = Card.from_index(top).label if top >= 0 else "card"
    if a == A.A_TAKE_DISCARD:
        owner = int(s.last_discarder)
        if int(ns.contest_stage) == 1:
            return f"asks for P{owner}'s {card} (P{owner} may object)", None
        return f"takes the {card} from the discard", None
    stage = int(s.contest_stage)
    if stage and a in _CONTEST_ALT:
        taker = int(s.contest_taker)
        did = {A.A_ALLOW: f"lets P{taker} take the {card}",
               A.A_BLOCK: f"OBJECTS to P{taker} taking the {card} - declares double",
               A.A_COUNTER: f"COUNTERS - declares double and takes the {card} anyway",
               A.A_DECLINE: f"gives up the {card} and draws from stock"}[a]
        legal = np.nonzero(np.asarray(s.legal_action_mask))[0]
        others = [_CONTEST_ALT[int(x)] for x in legal if int(x) != a and int(x) in _CONTEST_ALT]
        if others:
            return did, "could have: " + " / ".join(others)
        if a == A.A_DECLINE and bool(s.opened[taker]):
            return did, "no choice: already opened, so it can't go double to take a double's card"
        return did, "no other option"
    if A.is_play(a):
        info = _slot_info(s, a - A.PLAY_BASE)
        return info["text"] + (f" ({info['detail']})" if info["detail"] else ""), None
    if A.is_layoff(a):
        seat = int(s.to_act)
        c = a - A.LAYOFF_BASE
        lab = Card.from_index(c).label
        got = int(ns.hands[seat, JOKER]) - int(s.hands[seat, JOKER]) + (1 if c == JOKER else 0)
        if got > 0:
            return f"lays off {lab} and takes the joker", None
        if c == JOKER:
            return "lays off a joker", None
        return f"lays off {lab}", None
    if _swap_step(a, s) == "give":
        g = Card.from_index(max(int(s.gosterge), 0)).label
        return f"puts {Card.from_index(a - A.DISCARD_BASE).label} in the gösterge slot and takes the gösterge {g}", None
    return _describe(a, s), None


def _log_line(seat: int, text: str, alt: str | None) -> str:
    return f"P{seat} {text}" + (f" ({alt})" if alt else "")


# --------------------------------------------------------------------------- #
# observation decoder (follows observation.layout, so it can't drift from the encoder)
# --------------------------------------------------------------------------- #
_SCALE = {"own": 1, "dead": 1, "discards": 2, "melds": 2, "pairs": 2, "known": 2}


def _decode_obs(env, s) -> dict:
    seat = int(s.current_player)
    P = env.P
    vec = np.asarray(env.observe(s, seat))
    ego = [(seat + i) % P for i in range(P)]
    name_seat = lambda n: n.replace("seat0", "you").replace("seat1", f"P{ego[1]}").replace(
        "seat2", f"P{ego[2] if P > 2 else ''}").replace("seat3", f"P{ego[3] if P > 3 else ''}")

    def cards(arr, scale):
        out = []
        for k in range(K):
            out.extend([Card.from_index(k).to_dict()] * int(round(float(arr[k]) * scale)))
        return out

    blocks, o = [], 0
    for name, size, kind in obs_mod.layout(P):
        seg = vec[o:o + size]
        span = [o, o + size]
        o += size
        if kind == "priv":
            blocks.append({"name": "privileged (value net only - the policy never sees it)",
                           "kind": "scalars", "span": span, "items": []})
        elif kind == "cards":
            blocks.append({"name": name_seat(name), "kind": "cards", "span": span,
                           "cards": cards(seg, _SCALE.get(name.split()[0], 2))})
        elif kind == "card":
            blocks.append({"name": name_seat(name), "kind": "card", "span": span,
                           "card": Card.from_index(int(seg.argmax())).to_dict() if seg.sum() > 0 else None})
        elif kind == "seats":
            per = seg.reshape(P, 10)
            blocks.append({"name": "per-seat status (ego order)", "kind": "seats", "span": span, "rows": [{
                "label": "you" if i == 0 else f"P{ego[i]}", "opened": bool(per[i, 0] > 0.5),
                "is_double": bool(per[i, 1] > 0.5), "hand_size": int(round(per[i, 2] * 15)),
                "pair_count": int(round(per[i, 3] * 7)), "meld_count": int(round(per[i, 4] * 6)),
            } for i in range(P)]})
        elif kind == "cands":
            n = int(np.asarray(s.cand_valid).sum()) if seat == int(s.to_act) else 0
            blocks.append({"name": f"laydown candidates ({n} offered)", "kind": "scalars",
                           "span": span, "items": []})
        else:
            blocks.append({"name": name, "kind": "scalars", "span": span,
                           "items": [{"label": str(j), "value": round(float(x), 3)} for j, x in enumerate(seg)]})
    return {"seat": seat, "dim": int(len(vec)), "blocks": blocks, "vector": []}


# --------------------------------------------------------------------------- #
# watch: one full self-play game as step-through frames
# --------------------------------------------------------------------------- #
def play_game(run_name: str, seed: int = 0, max_steps: int = 400, num_players: int = 3) -> dict:
    env, params, step_fn = _load(run_name, num_players)
    key = jax.random.PRNGKey(int(seed))
    key, dk = jax.random.split(key)
    s = _jdeal(env)(dk, jnp.int32(0))
    log: list[str] = []
    frames = [{"state": {**_state_dict(env, s), "log": []}, "move": "new deal", "obs": _decode_obs(env, s)}]
    for _ in range(max_steps):
        if bool(s.terminated):
            break
        actor = int(s.current_player)
        key, sk = jax.random.split(key)
        ns, a = step_fn(params, s, sk)
        text, alt = _narrate(s, a, ns)
        s = ns
        log.append(_log_line(actor, text, alt))
        frames.append({"state": {**_state_dict(env, s), "log": log[-60:]}, "move": f"P{actor} {text}",
                       "alt": alt, "obs": _decode_obs(env, s)})
    return {"run_name": run_name, "seed": int(seed), "frames": frames}


# --------------------------------------------------------------------------- #
# interactive play: a human drives one seat, the chosen agent plays the rest (concealed)
# --------------------------------------------------------------------------- #
_CONTEST_KIND = {A.A_ALLOW: "allow", A.A_BLOCK: "block_with_double",
                 A.A_COUNTER: "counter_declare_double", A.A_DECLINE: "decline_and_draw_stock"}
_NAMED_KIND = {A.A_DRAW: "draw_stock", A.A_TAKE_DISCARD: "take_discard",
               A.A_DECLARE_DOUBLE: "declare_double", A.A_DECLARE_TUR: "declare_tur",
               A.A_REVEAL_GOSTERGE: "reveal_gosterge"}
_PLAY: dict = {}


def _action_view(a, s) -> dict:
    a = int(a)
    step = _swap_step(a, s)
    kind = ({"start": "gosterge_swap", "give": "gosterge_give"}.get(step) or _CONTEST_KIND.get(a)
            or _NAMED_KIND.get(a) or ("play" if A.is_play(a) else "lay_off" if A.is_layoff(a) else "discard"))
    d = {"index": a, "kind": kind, "label": _describe(a, s)}
    if A.is_play(a):
        info = _slot_info(s, a - A.PLAY_BASE)
        d.update(cards=info["cards"], detail=info["detail"])
    elif A.is_layoff(a):
        d["cards"] = [Card.from_index(a - A.LAYOFF_BASE).to_dict()]
    elif A.is_discard(a):
        d["cards"] = [Card.from_index(a - A.DISCARD_BASE).to_dict()]
    return d


def _legal_actions(s) -> list[dict]:
    return [_action_view(a, s) for a in np.nonzero(np.asarray(s.legal_action_mask))[0]]


def _advance_agents(max_steps: int = 800, sess=None, frames=None) -> None:
    """Play the agents' moves until the human is on the clock. With `frames` (a list), every
    agent move also appends the concealed view after it, so the page can replay them slowly."""
    sess = _PLAY if sess is None else sess
    env, s, hs, step_fn, params = (sess[k] for k in ("env", "s", "human_seat", "step_fn", "params"))
    n = 0
    while (not bool(s.terminated)) and int(s.current_player) != hs and n < max_steps:
        actor = int(s.current_player)
        sess["key"], sk = jax.random.split(sess["key"])
        ns, a = step_fn(params, s, sk)
        text, alt = _narrate(s, a, ns)
        sess["log"].append(_log_line(actor, text, alt))
        s = ns
        n += 1
        if frames is not None:
            frames.append({"state": {**_state_dict(env, s, human_seat=hs), "log": sess["log"][-80:]},
                           "move": f"P{actor} {text}", "actor": actor})
    sess["s"] = s


def _play_view(sess=None) -> dict:
    _PLAY_ = _PLAY if sess is None else sess
    env, s, hs = _PLAY_["env"], _PLAY_["s"], _PLAY_["human_seat"]
    over = bool(s.terminated)
    your_turn = (not over) and int(s.current_player) == hs
    notice = None
    if (your_turn and bool(s.took_discard) and not bool(s.placed_this_turn)
            and int(s.contest_stage) == 0 and int(s.taken_card) >= 0):
        tc = Card.from_index(int(s.taken_card)).label
        if not bool(s.opened[hs]) and not bool(s.is_double[hs]):
            notice = (f"You took {tc}: you must open WITH it this turn (every opening offered "
                      f"uses it), or declare double.")
        elif bool(s.opened[hs]):
            notice = f"You took {tc}: lay it down (lay-off / meld / pair) before you discard."
    if your_turn and bool(s.tur_declared) and int(s.tur_player) == hs and int(s.phase) == 1:
        notice = "TUR: your hand is frozen - go out if the card frees your joker, else throw it back."
    return {"state": {**_state_dict(env, s, human_seat=hs), "log": _PLAY_["log"][-80:]},
            "legal": _legal_actions(s) if your_turn else [],
            "you": hs, "run": _PLAY_["run"], "your_turn": your_turn, "notice": notice}


def play_new(run_name: str, seed: int = 0, human_seat: int = 0, animate: bool = False,
             num_players: int = 3) -> dict:
    env, params, step_fn = _load(run_name, num_players)
    key = jax.random.PRNGKey(int(seed))
    key, dk = jax.random.split(key)
    _PLAY.clear()
    _PLAY.update(env=env, params=params, step_fn=step_fn, run=run_name,
                 human_seat=int(human_seat), key=key, log=[], s=_jdeal(env)(dk, jnp.int32(0)))
    frames = [] if animate else None
    _advance_agents(frames=frames)
    return {**_play_view(), "frames": frames or []}


def play_action(index: int, animate: bool = False) -> dict:
    if not _PLAY:
        raise RuntimeError("no active game - start one first")
    env, s, hs = _PLAY["env"], _PLAY["s"], _PLAY["human_seat"]
    a = int(index)
    if bool(s.terminated) or int(s.current_player) != hs or not bool(s.legal_action_mask[a]):
        return _play_view()
    ns = _jstep(env)(s, jnp.int32(a))
    _PLAY["log"].append(_log_line(hs, *_narrate(s, a, ns)))
    _PLAY["s"] = ns
    frames = [] if animate else None
    _advance_agents(frames=frames)
    return {**_play_view(), "frames": frames or []}


# --------------------------------------------------------------------------- #
# feature demo: hand-built positions showing each rule / engine feature
# (all hands visible; you drive whichever seat is on the clock, or let a bot move)
# --------------------------------------------------------------------------- #
_DEMO: dict = {}


def demo_list() -> list[dict]:
    from .demo_scenarios import SCENARIOS
    return [{"id": s["id"], "group": s["group"], "title": s["title"]} for s in SCENARIOS]


def _demo_env():
    if "env" not in _DEMO:
        _DEMO["env"] = EllibirEnv(3)
    return _DEMO["env"]


def _demo_view() -> dict:
    env, s = _DEMO["env"], _DEMO["s"]
    sc = _DEMO["scenario"]
    over = bool(s.terminated)
    return {"state": {**_state_dict(env, s, human_seat=None), "log": _DEMO["log"][-80:]},
            "legal": [] if over else _legal_actions(s), "actor": int(s.current_player),
            "scenario": {"id": sc["id"], "title": sc["title"], "group": sc["group"], "explain": sc["explain"]},
            "over": over}


def demo_load(sid: str) -> dict:
    from .demo_scenarios import by_id
    env = _demo_env()
    sc = by_id(sid)
    _DEMO.update(scenario=sc, s=sc["build"](env), log=[], key=jax.random.PRNGKey(0))
    return _demo_view()


def demo_action(index: int) -> dict:
    env, s = _DEMO["env"], _DEMO["s"]
    a = int(index)
    if bool(s.terminated) or not bool(s.legal_action_mask[a]):
        return _demo_view()
    actor = int(s.current_player)
    ns = _jstep(env)(s, jnp.int32(a))
    _DEMO["log"].append(_log_line(actor, *_narrate(s, a, ns)))
    _DEMO["s"] = ns
    return _demo_view()


def demo_bot() -> dict:
    """One move for the seat on the clock by the matching greedy heuristic (normal / double)."""
    env, s = _DEMO["env"], _DEMO["s"]
    if bool(s.terminated):
        return _demo_view()
    seat = int(s.current_player)
    fn = baselines.HEURISTICS["greedy-double" if bool(s.is_double[seat]) else "greedy-normal"]
    a = int(fn(s, s.legal_action_mask))
    return demo_action(a)



# --------------------------------------------------------------------------- #
# match play: 11 hands vs the agent, the dealer rotating, cumulative scores (low total wins).
# The agents see their match block exactly as in training (equal scores, 11 hands left) --
# no run has been trained with live match scores yet, so real totals would be unseen inputs.
# --------------------------------------------------------------------------- #
_MATCH: dict = {}
MATCH_HANDS = 11


def _match_deal(frames=None) -> None:
    env = _MATCH["env"]
    _MATCH["key"], dk = jax.random.split(_MATCH["key"])
    dealer = _MATCH["hand"] % env.P
    _MATCH["s"] = _jdeal(env)(dk, jnp.int32(dealer))
    _MATCH["recorded"] = False
    _MATCH["log"].append(f"<b>── Hand {_MATCH['hand'] + 1} of {MATCH_HANDS} | dealer P{dealer}, "
                         f"P{(dealer + 1) % env.P} starts ──</b>")
    _advance_agents(sess=_MATCH, frames=frames)
    _match_record()


def _match_record() -> None:
    s = _MATCH["s"]
    if not bool(s.terminated) or _MATCH["recorded"]:
        return
    pts = [int(x) for x in np.asarray(s.score)]
    totals = [a + b for a, b in zip(_MATCH["totals"], pts)]
    fin = int(s.finisher)
    _MATCH["totals"] = totals
    _MATCH["rows"].append({
        "hand": _MATCH["hand"] + 1, "dealer": int(s.dealer),
        "finisher": fin if fin >= 0 else None,
        "result": (f"P{fin} | {_FINISH_TYPES[int(s.finish_type)]}" if fin >= 0 else "stock ran out"),
        "doubles": [bool(x) for x in np.asarray(s.is_double)],
        "points": pts, "totals": totals})
    _MATCH["recorded"] = True


def _match_view() -> dict:
    view = _play_view(sess=_MATCH)
    s = _MATCH["s"]
    hand_over = bool(s.terminated)
    totals = _MATCH["totals"]
    low = min(totals)
    view["match"] = {
        "hand": _MATCH["hand"] + 1, "hands": MATCH_HANDS, "dealer": int(s.dealer),
        "rows": _MATCH["rows"], "totals": totals,
        "leaders": [i for i, x in enumerate(totals) if x == low],
        "hand_over": hand_over, "match_over": hand_over and _MATCH["hand"] + 1 >= MATCH_HANDS}
    return view


def match_new(run_name: str, seed: int = 0, animate: bool = False, num_players: int = 3) -> dict:
    env, params, step_fn = _load(run_name, num_players)
    _MATCH.clear()
    _MATCH.update(env=env, params=params, step_fn=step_fn, run=run_name, human_seat=0,
                  key=jax.random.PRNGKey(int(seed)), log=[], hand=0, totals=[0] * env.P, rows=[],
                  recorded=False)
    frames = [] if animate else None
    _match_deal(frames)
    return {**_match_view(), "frames": frames or []}


def match_action(index: int, animate: bool = False) -> dict:
    if not _MATCH:
        raise RuntimeError("no active match -- start one first")
    env, s, hs = _MATCH["env"], _MATCH["s"], _MATCH["human_seat"]
    a = int(index)
    if bool(s.terminated) or int(s.current_player) != hs or not bool(s.legal_action_mask[a]):
        return _match_view()
    ns = _jstep(env)(s, jnp.int32(a))
    _MATCH["log"].append(_log_line(hs, *_narrate(s, a, ns)))
    _MATCH["s"] = ns
    frames = [] if animate else None
    _advance_agents(sess=_MATCH, frames=frames)
    _match_record()
    return {**_match_view(), "frames": frames or []}


def match_next(animate: bool = False) -> dict:
    """Deal the next hand once the current one is over."""
    if not _MATCH:
        raise RuntimeError("no active match -- start one first")
    frames = [] if animate else None
    if bool(_MATCH["s"].terminated) and _MATCH["hand"] + 1 < MATCH_HANDS:
        _MATCH["hand"] += 1
        _match_deal(frames)
    return {**_match_view(), "frames": frames or []}


def warmup() -> None:
    """Compile the best run's agent step + the deal / human-move paths in the background at
    server start, so the first game doesn't wait ~2 minutes for XLA."""
    try:
        runs = list_runs()
        if not runs:
            return
        env, params, step_fn = _load(runs[0])
        key = jax.random.PRNGKey(0)
        s = _jdeal(env)(key, jnp.int32(0))
        step_fn(params, s, key)
        _jstep(env)(s, jnp.int32(int(np.argmax(np.asarray(s.legal_action_mask)))))
        print(f"[warmup] {runs[0]} ready", flush=True)
    except Exception as exc:                                   # never block the server
        print(f"[warmup] skipped: {exc}", flush=True)


def match_state() -> dict:
    """The current match view (so a page reload resumes it), or {} if none."""
    return _match_view() if _MATCH else {}
