"""Scenario tests for the JAX environment.

Each mechanic is driven on a hand-built State and checked against the rules, plus jitted
batched sweeps: 106-card conservation, hand sizes, and no policy (random or heuristic) ever
emitting an illegal action.

    python -m JAX.tests.test_jax_rules
"""

from __future__ import annotations

import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for p in (str(ROOT / "JAX"), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from ellibir_jax import tables, candidates as cand                      # noqa: E402
from ellibir_jax.env import EllibirEnv, meld_fits                        # noqa: E402
from ellibir_jax.state import K                                          # noqa: E402
from ellibir_jax.action import (                                        # noqa: E402
    A_DRAW, A_TAKE_DISCARD, A_DECLARE_DOUBLE, A_DECLARE_TUR, A_REVEAL_GOSTERGE,
    A_ALLOW, A_BLOCK, A_COUNTER, A_DECLINE, PLAY_BASE, LAYOFF_BASE, DISCARD_BASE, N_SLOTS,
)
from ellibir_jax.rollout import make_conservation_check                # noqa: E402
from ellibir_jax.wrappers import reset_terminated                      # noqa: E402
from ellibir_jax.train import baselines, network as net                # noqa: E402
import ellibir_jax.observation as obs_mod                              # noqa: E402

JOKER = 52
ENV = EllibirEnv(3)
MS = tables.MELD_SIZE_NP
S0 = ENV.init(jax.random.PRNGKey(0))
F = lambda s, i: np.asarray(s.cand_feat[:, K + i])                      # per-slot feature i


def _find_meld(card_idxs):
    want = np.zeros(53, np.int8)
    for i in card_idxs:
        want[i] += 1
    return next(m for m in range(tables.NUM_MELDS) if np.array_equal(tables.MELD_CARDS_NP[m], want))


def _vec(*pairs):
    v = jnp.zeros((53,), jnp.int32)
    for k, n in pairs:
        v = v.at[k].add(n)
    return v


def _state(hand0, **kw):
    """P0 to act in the table phase holding `hand0`, refreshed."""
    base = dict(hands=S0.hands.at[0].set(hand0), to_act=jnp.int32(0), phase=jnp.int32(1))
    base.update(kw)
    return ENV.refresh(S0.replace(**base))


def _valid_slots(s):
    return [i for i in range(N_SLOTS) if bool(s.cand_valid[i])]


# --------------------------------------------------------------------------- #
def test_structural_joker_runs():
    k, j = tables.MELD_KIND_NP, tables.MELD_CARDS_NP[:, JOKER]
    assert ((k == 0) & (j > 0)).sum() > 0, "the meld table must contain joker runs"
    w = np.zeros(53, np.int8); w[[4, 5]] = 1; w[JOKER] = 1               # S5 S6 JK
    ids = [m for m in range(tables.NUM_MELDS) if np.array_equal(tables.MELD_CARDS_NP[m], w)]
    vals = sorted(int(tables.MELD_VALUE_NP[m]) for m in ids)
    assert vals == [15, 18], f"S5 S6 JK must be 4-5-6 (15) and 5-6-7 (18), got {vals}"
    # hand-based enumeration only lists melds that really fit, jokers in missing cells only
    hs = jax.random.randint(jax.random.PRNGKey(1), (400, 53), 0, 3).at[:, JOKER].set(1)
    ids, ok = jax.vmap(cand.hand_melds)(hs)
    fits = jax.vmap(meld_fits)(hs)
    assert bool((~ok | jnp.take_along_axis(fits, ids, 1)).all())
    print(f"  ok: {int(((k == 0) & (j > 0)).sum())} joker run types; joker placement variants exist")


def test_layoff():
    set7 = _find_meld([6, 19, 32])                                     # S7 H7 D7
    s = _state(_vec((45, 1), (1, 1)), opened=jnp.array([True, False, False]),
               meld_ids=S0.meld_ids.at[0, 0].set(set7), meld_count=jnp.array([1, 0, 0]))
    assert bool(s.legal_action_mask[LAYOFF_BASE + 45])
    s2 = ENV.step(s, jnp.int32(LAYOFF_BASE + 45))
    assert int(s2.hands[0].sum()) == 1 and MS[int(s2.meld_ids[0, 0])] == 4
    print("  ok: lay-off grows the set 3 -> 4")


def test_one_shot_opening():
    # S5 S6 S7 S8 | HK DK CK | H4 H5 | JK | C2 D9 HJ SQ CQ
    h = _vec((4, 1), (5, 1), (6, 1), (7, 1), (25, 1), (38, 1), (51, 1), (16, 1), (17, 1),
             (JOKER, 1), (40, 1), (34, 1), (23, 1), (11, 1), (50, 1))
    s = _state(h)
    v = _valid_slots(s)
    pts = F(s, 0)[v] * 100
    assert len(v) >= 3 and (pts >= 51 - 1e-3).all(), "every offered opening clears the baraj"
    assert abs(pts.max() - 86) < 1e-3, f"best opening is 5-8 + KKK + Q-Q-JK = 86, got {pts.max()}"
    kept = [i for i in v if F(s, 6)[i] < 0.01]
    assert kept and abs(max(F(s, 0)[kept] * 100) - 56) < 1e-3, "a joker-kept opening (56) is offered"
    best = v[int(np.argmax(pts))]
    s2 = ENV.step(s, jnp.int32(PLAY_BASE + best))
    assert bool(s2.opened[0]) and int(s2.barrier) == 87 and int(s2.meld_count[0]) == 3
    assert int(s2.hands[0].sum()) == 5
    print(f"  ok: {len(v)} one-shot openings (best 86, joker-kept 56); baraj ratchets to 87")


def test_goout_only_when_possible():
    # (b): a closed hand that can go out is only offered go-outs; elden x2 after the discard
    h = _vec((4, 1), (5, 1), (6, 1), (17, 1), (18, 1), (19, 1), (27, 1))   # S5-7 H5-7 D2
    s = _state(h)
    v = _valid_slots(s)
    assert v and all(F(s, 4)[i] > 0.5 for i in v), "only go-outs offered when one exists"
    s = ENV.step(s, jnp.int32(PLAY_BASE + v[0]))
    s = ENV.step(s, jnp.int32(DISCARD_BASE + 27))
    assert int(s.finish_type) == 1 and list(map(int, s.score)) == [0, 200, 200]
    # a go-out that needs a lay-off onto an opponent's meld: S10-A (51) then C5 onto C2-3-4
    c234 = _find_meld([40, 41, 42])
    h2 = _vec((9, 1), (10, 1), (11, 1), (12, 1), (0, 1), (43, 1), (34, 1))
    s = _state(h2, meld_ids=S0.meld_ids.at[1, 0].set(c234), meld_count=jnp.array([0, 1, 0]),
               opened=jnp.array([False, True, False]))
    v = _valid_slots(s)
    assert v and all(F(s, 4)[i] > 0.5 for i in v) and bool(s.cand_layoff[v[0]])
    s = ENV.step(s, jnp.int32(PLAY_BASE + v[0]))
    assert int(s.hands[0].sum()) == 1 and int(s.hands[0, 34]) == 1 and MS[int(s.meld_ids[1, 0])] == 4
    print("  ok: go-outs hidden-otherwise (b); go-out with a lay-off onto an opponent's meld")


def test_taken_card_must_be_used():
    # closed P0 took S K: every offered opening uses it; discards blocked; double is the escape
    h = _vec((9, 1), (10, 1), (11, 1), (12, 1), (25, 1), (38, 1), (0, 1), (13, 1), (26, 1),
             (40, 1), (41, 1), (44, 1), (47, 1), (16, 1), (18, 1))
    s = _state(h, took_discard=jnp.bool_(True), taken_card=jnp.int32(12), placed_this_turn=jnp.bool_(False))
    v = _valid_slots(s)
    assert v and all(F(s, 7)[i] > 0.5 for i in v), "openings must use the taken card"
    assert not bool(s.legal_action_mask[DISCARD_BASE:].any()) and bool(s.legal_action_mask[A_DECLARE_DOUBLE])
    # same hand without an opening that uses it -> only the double escape (no PLAY, no discard)
    h2 = _vec((12, 1), (40, 1), (41, 1), (44, 1), (47, 1), (16, 1), (18, 1), (2, 1), (30, 1))
    s = _state(h2, took_discard=jnp.bool_(True), taken_card=jnp.int32(12), placed_this_turn=jnp.bool_(False))
    m = s.legal_action_mask
    assert not bool(m[PLAY_BASE:LAYOFF_BASE].any()) and not bool(m[DISCARD_BASE:].any()) and bool(m[A_DECLARE_DOUBLE])
    print("  ok: a closed taker opens WITH the card, or is forced to declare double")


def test_double_opening_keeps_pairs():
    h = _vec((4, 2), (5, 2), (6, 1), (25, 2), (37, 2), (1, 1), (14, 1), (27, 1), (47, 1))
    s = _state(h, is_double=jnp.array([True, False, False]))
    v = _valid_slots(s)
    twos = _find_meld([1, 14, 27])
    pick = [i for i in v if int(s.cand_melds[i, 0]) == twos and round(F(s, 12)[i] * 7) == 4]
    assert pick, "the 2s set + 4 pairs opening is offered (not the pair-breaking S5-6-7)"
    s2 = ENV.step(s, jnp.int32(PLAY_BASE + pick[0]))
    assert int(s2.pair_count[0]) == 4 and int(s2.meld_ids[0, 0]) == twos and int(s2.hands[0].sum()) == 2
    print("  ok: double meld+pairs opening keeps the pairs")


def test_gosterge_reveal_and_swap():
    g = int(S0.gosterge)
    pairs = [k for k in range(52) if k != g][:5]
    junk = [k for k in range(52) if k != g and k not in pairs][:4]
    h = _vec(*[(k, 2) for k in pairs], (g, 1), *[(k, 1) for k in junk[:3]])      # 14 cards
    s = _state(h, phase=jnp.int32(0))
    assert bool(s.legal_action_mask[A_REVEAL_GOSTERGE]), "reveal before the first stock draw"
    s_late = _state(h, phase=jnp.int32(0), drew_stock_ever=jnp.array([True, False, False]))
    assert not bool(s_late.legal_action_mask[A_REVEAL_GOSTERGE]), "no reveal once you've drawn from stock"
    s = ENV.step(s, jnp.int32(A_REVEAL_GOSTERGE))
    s = _state(s.hands[0].at[junk[3]].add(1), gosterge_revealed=s.gosterge_revealed,
               is_double=jnp.array([True, False, False]))
    gw = bool(s.cand_valid[0]) and F(s, 4)[0] > 0.5                             # slot 0 = exact go-out
    rest = [i for i in _valid_slots(s) if not (gw and i == 0)]
    assert rest and not any(bool(s.cand_swap[i]) for i in rest), "openings no longer fold the swap in"
    assert bool(s.legal_action_mask[A_REVEAL_GOSTERGE]), "a shown double may start the swap"
    s1 = ENV.step(s, jnp.int32(A_REVEAL_GOSTERGE))
    m = np.asarray(s1.legal_action_mask)
    gives = [c for c in range(K) if m[DISCARD_BASE + c]]
    assert m[:DISCARD_BASE].sum() == 0 and g not in gives and JOKER not in gives and junk[1] in gives,         "swapping: the only choices are the card that goes into the gösterge slot"
    s2 = ENV.step(s1, jnp.int32(DISCARD_BASE + junk[1]))
    assert int(s2.hands[0, g]) == 2 and int(s2.deck[0]) == junk[1] and int(s2.gosterge_swapped_by) == 0
    assert int(s2.to_act) == 0 and int(s2.phase) == 1 and not bool(s2.gosterge_available)
    assert int(s2.hands[0].sum()) == int(s.hands[0].sum()), "card for card: the turn goes on"
    assert not bool(s2.legal_action_mask[A_REVEAL_GOSTERGE]) and bool(s2.legal_action_mask[DISCARD_BASE:].any())
    print("  ok: reveal before the first stock draw; the swap is its own step, the player picks the card")


def test_last_stock_card_is_gosterge():
    s = ENV._deal(jax.random.PRNGKey(4))
    def draw(s, _):
        s2 = ENV._draw_stock_for(s, s.to_act)
        return s2, s2.received_card
    s_end, drawn = jax.lax.scan(draw, s, None, length=int(s.stock_top) + 1)
    assert int(drawn[-1]) == int(s.gosterge) and int(s_end.stock_top) == -1
    assert not bool(s_end.gosterge_available)
    print("  ok: the last stock card is the gösterge (and drawing it spends the gösterge)")


def test_tur():
    # S2-5 H2-5 D2-4 C2-3 + JK (the hand is complete with one joker) + the second JK
    base = [(1, 1), (2, 1), (3, 1), (4, 1), (14, 1), (15, 1), (16, 1), (17, 1), (27, 1), (28, 1),
            (29, 1), (40, 1), (41, 1)]
    s = _state(_vec(*base, (JOKER, 2)))
    assert bool(s.tur_ok) and bool(s.legal_action_mask[A_DECLARE_TUR])
    s = ENV.step(s, jnp.int32(A_DECLARE_TUR))
    waits = set(np.nonzero(np.asarray(s.tur_waits))[0].tolist())
    assert {39, 42} <= waits, f"C A and C 4 free the joker in C2-3-JK, got {waits}"
    assert bool(s.tur_declared) and int(s.barrier) == 101 and int(s.locked_discard_index) == 0
    # P0's next turn: a non-wait draw must be thrown back; a wait finishes x8
    tw = dict(to_act=jnp.int32(0), phase=jnp.int32(0), tur_declared=jnp.bool_(True),
              tur_player=jnp.int32(0), tur_waits=s.tur_waits)
    hand = _vec(*base, (JOKER, 1))
    for card, wins in ((34, False), (42, True)):
        st = ENV.refresh(S0.replace(hands=S0.hands.at[0].set(hand), deck=S0.deck.at[S0.stock_top].set(card), **tw))
        st = ENV.step(st, jnp.int32(A_DRAW))
        m = st.legal_action_mask
        if not wins:
            assert int(m.sum()) == 1 and bool(m[DISCARD_BASE + card]), "frozen hand: throw it back"
            continue
        v = _valid_slots(st)
        assert v and not bool(m[DISCARD_BASE:].any())
        st = ENV.step(st, jnp.int32(PLAY_BASE + v[0]))
        assert int(st.hands[0].sum()) == 1 and int(st.hands[0, JOKER]) == 1
        st = ENV.step(st, jnp.int32(DISCARD_BASE + JOKER))
        assert int(st.finish_type) == 3 and list(map(int, st.score)) == [0, 800, 800]
    print("  ok: tur needs a complete hand; frozen hand; a wait finishes x8 (800)")


def test_objection_rules():
    base = dict(to_act=jnp.int32(1), phase=jnp.int32(0),
                discard=S0.discard.at[0].set(45), discard_owner=S0.discard_owner.at[0].set(0),
                discard_len=jnp.int32(1), last_discarder=jnp.int32(0))
    s = ENV.refresh(S0.replace(**base, is_double=jnp.array([True, False, False])))
    assert not bool(s.legal_action_mask[A_TAKE_DISCARD]), "a normal player never takes a double's card"
    s = ENV.refresh(S0.replace(**base, is_double=jnp.array([True, True, False])))
    assert bool(s.legal_action_mask[A_TAKE_DISCARD])
    # closed taker: allow / object, then counter / give up
    s = ENV.step(ENV.refresh(S0.replace(**base)), jnp.int32(A_TAKE_DISCARD))
    assert int(s.contest_stage) == 1 and int(s.current_player) == 0
    s = ENV.step(s, jnp.int32(A_BLOCK))
    assert int(s.contest_stage) == 2 and bool(s.legal_action_mask[A_COUNTER]) and int(s.barrier) == 101
    # opened taker objected to: only give up
    set7 = _find_meld([6, 19, 32])
    so = ENV.refresh(S0.replace(**base, opened=jnp.array([False, True, False]),
                                meld_ids=S0.meld_ids.at[1, 0].set(set7), meld_count=jnp.array([0, 1, 0])))
    so = ENV.step(ENV.step(so, jnp.int32(A_TAKE_DISCARD)), jnp.int32(A_BLOCK))
    m = so.legal_action_mask
    assert bool(m[A_DECLINE]) and not bool(m[A_COUNTER]) and int(m.sum()) == 1
    print("  ok: objection: counter for closed takers, give-up only for opened; no taking a double's card")


def test_contest_heuristics():
    def stage2(cards):
        h1 = _vec(*[(k, 1) for k in cards])
        return ENV.refresh(S0.replace(
            hands=S0.hands.at[1].set(h1), to_act=jnp.int32(1), phase=jnp.int32(0),
            discard=S0.discard.at[0].set(35), discard_owner=S0.discard_owner.at[0].set(0),
            discard_len=jnp.int32(1), last_discarder=jnp.int32(0), is_double=jnp.array([True, False, False]),
            contest_stage=jnp.int32(2), contest_taker=jnp.int32(1), contest_discarder=jnp.int32(0)))
    s = stage2([3, 5, 7, 8, 14, 15, 25, 25, 28, 29, 31, 35, 44, 51])
    gd, od = baselines.greedy_double_action, baselines.opportunistic_double_action
    assert int(gd(s, s.legal_action_mask)) == A_COUNTER
    assert int(od(s, s.legal_action_mask)) == A_DECLINE
    s = stage2([3, 3, 5, 5, 25, 25, 14, 15, 28, 29, 31, 35, 44, 51])
    assert int(od(s, s.legal_action_mask)) == A_COUNTER
    print("  ok: greedy-double counters for the pair; opportunistic only if going double anyway")


def test_illegal_action_never_applied():
    s = ENV.init(jax.random.PRNGKey(3))                 # starter, table phase
    seat = int(s.to_act)
    n0, stock0 = int(s.hands[seat].sum()), int(s.stock_top)
    s2 = ENV.step(s, jnp.int32(A_DRAW))
    assert int(s2.stock_top) == stock0 and int(s2.hands[seat].sum()) <= n0
    print("  ok: an illegal draw in the table phase is never applied")


def test_policy_never_sees_privileged():
    dims = obs_mod.obs_dims(3)
    params = net.init_params(jax.random.PRNGKey(0), dims, (64, 64), (64,), 32)
    o = ENV.observe(S0, S0.current_player)
    assert o.shape[0] == dims["base"] + dims["cand"] + dims["priv"]
    o2 = o.at[dims["base"] + dims["cand"]:].set(7.0)                  # scramble the privileged block
    l1, v1 = net.forward(params, o)
    l2, v2 = net.forward(params, o2)
    assert bool(jnp.allclose(l1, l2)) and not bool(jnp.allclose(v1, v2))
    other = (int(S0.to_act) + 1) % 3
    oc = ENV.observe(S0, other)[dims["base"]:dims["base"] + dims["cand"]]
    assert not bool(oc.any()), "another seat never sees the acting seat's candidates"
    print("  ok: the policy ignores the privileged block; candidates are only the actor's")


def test_conservation_all_branches():
    lo, hi = make_conservation_check(ENV, 200)(jax.random.PRNGKey(11), 1024)
    assert int(lo) == int(hi) == 106, f"conservation broke: [{int(lo)}, {int(hi)}]"
    print("  ok: 106-card conservation over 1024 random games x 200 steps")


def _make_invariant_check(env, batch, steps):
    """Random + every heuristic (per seat): no illegal actions; per-seat hand + laid == 14
    (15 on the clock in the table phase); known cards are in hand."""
    fns = list(baselines.HEURISTICS.values())
    vdeal, vtrans, vref = jax.vmap(env._deal), jax.vmap(env._transition), env.batch_refresh
    vrand = jax.vmap(baselines.random_action)
    vheur = [jax.vmap(f) for f in fns]
    P = env.P

    @jax.jit
    def run(key):
        k1, k2, key = jax.random.split(key, 3)
        s = vref(vdeal(jax.random.split(k1, batch)))
        seat_type = jax.random.randint(k2, (batch, P), 0, len(fns) + 1)
        B = jnp.arange(batch)

        def body(c, k):
            s, laid = c
            ak, rk = jax.random.split(k)
            a_all = jnp.stack([vrand(jax.random.split(ak, batch), s.legal_action_mask)]
                              + [vh(s, s.legal_action_mask) for vh in vheur], 0)
            a = a_all[seat_type[B, s.current_player], B]
            illegal = (~s.legal_action_mask[B, a]).sum()
            to = s.to_act
            s2 = vtrans(s, a)
            lay = (a >= PLAY_BASE) & (a < DISCARD_BASE)
            dh = s.hands[B, to].sum(-1) - s2.hands[B, to].sum(-1)
            laid = laid.at[B, to].add(jnp.where(lay, dh, 0))
            onc = ((jnp.arange(P)[None] == s2.to_act[:, None]) & (s2.phase == 1)[:, None]
                   & (s2.contest_stage == 0)[:, None] & ~s2.terminated[:, None])
            bad = ((s2.hands.sum(-1) + laid) != 14 + onc).any(-1).sum()
            bad = bad + (s2.known > s2.hands).any((1, 2)).sum()
            laid = jnp.where(s2.terminated[:, None], 0, laid)
            s3 = vref(reset_terminated(s2, vdeal(jax.random.split(rk, batch))))
            return (s3, laid), (illegal, bad, s2.terminated.sum(), lay.sum())

        _, (ill, bad, fin, plays) = jax.lax.scan(body, (s, jnp.zeros((batch, P), jnp.int32)),
                                                 jax.random.split(key, steps))
        return ill.sum(), bad.sum(), fin.sum(), plays.sum()
    return run


def test_policies_legal_and_14_cards():
    ill, bad, fin, plays = _make_invariant_check(ENV, 512, 300)(jax.random.PRNGKey(5))
    assert int(ill) == 0, f"policies emitted {int(ill)} illegal actions"
    assert int(bad) == 0, f"14-card / known-in-hand rule broken on {int(bad)} lane-steps"
    print(f"  ok: random + all heuristics: 0 illegal, 14-card rule + known-in-hand held "
          f"({int(fin)} hands, {int(plays)} laydowns/lay-offs)")


def test_full_aa_run():
    # S A..K + the second S A + H K: lay the 14-card A-2-...-K-A run (96 points), discard H K
    hand = _vec(*[(k, 1) for k in range(13)], (0, 1), (25, 1))
    s = _state(hand)
    v = _valid_slots(s)
    sizes = {int(MS[int(m)]) for i in v for m in np.asarray(s.cand_melds[i]) if int(m) >= 0}
    assert 14 in sizes, f"the full A..A run must be offered, got sizes {sizes}"
    aa = [int(m) for i in v for m in np.asarray(s.cand_melds[i]) if int(m) >= 0 and MS[int(m)] == 14][0]
    assert int(tables.MELD_VALUE_NP[aa]) == 96
    assert all(F(s, 4)[i] > 0.5 for i in v), "option (b): only go-outs"
    # one ace + a joker on the high-ace cell also makes it
    s2 = _state(_vec(*[(k, 1) for k in range(13)], (JOKER, 1), (25, 1)))
    assert any(MS[int(m)] == 14 for i in _valid_slots(s2) for m in np.asarray(s2.cand_melds[i]) if int(m) >= 0)
    print("  ok: the full A..A run (14 cards, 96 points), also with a joker as the second ace")


def test_swap_after_stock_draw():
    # a revealed double may swap the gösterge in even after drawing from the stock
    g = int(S0.gosterge)
    hand = _vec((g, 1), (3, 2), (17, 2), (30, 2), (44, 2), (9, 1), (22, 1), (35, 1), (48, 1), (12, 1))
    s = _state(hand, is_double=jnp.array([True, False, False]), gosterge_revealed=jnp.array([True, False, False]),
               drew_stock_ever=jnp.array([True, False, False]))
    assert bool(s.legal_action_mask[A_REVEAL_GOSTERGE]), "swap stays available after a stock draw once shown"
    s3 = _state(hand, is_double=jnp.array([True, False, False]), drew_stock_ever=jnp.array([True, False, False]),
                phase=jnp.int32(0))
    assert not bool(s3.legal_action_mask[A_REVEAL_GOSTERGE]), "showing is only before the first stock draw"
    print("  ok: shown gösterge can be swapped in after a stock draw; showing needs no stock draw yet")


def test_exact_goout_layoff_chain():
    # opened P0 holds S8 S9 (chain onto its S5-S7), C Q (completes a set of queens) + D K to discard
    ids = S0.meld_ids.at[0, 0].set(_find_meld([4, 5, 6])).at[0, 1].set(_find_meld([11, 24, 37]))
    s = _state(_vec((7, 1), (8, 1), (50, 1), (38, 1)), meld_ids=ids, meld_count=S0.meld_count.at[0].set(2),
               opened=jnp.array([True, False, False]))
    assert bool(s.cand_valid[0]) and F(s, 4)[0] > 0.5 and bool(s.cand_layoff[0]), "slot 0 = exact go-out"
    s2 = ENV.step(s, jnp.int32(PLAY_BASE))
    assert int(s2.hands[0].sum()) == 1 and int(s2.hands[0, 38]) == 1, "only D K left to discard"
    print("  ok: exact go-out through a lay-off chain (S8 then S9) + a set completion")


# --------------------------------------------------------------------------- #
# joker swaps / joker lay-offs / işlek / doubles' one lay-off
# --------------------------------------------------------------------------- #
def _run_id(suit, start, length, jokers=()):
    w = int(np.nonzero((tables.WIN_SUIT_NP == suit) & (tables.WIN_START_NP == start)
                       & (tables.WIN_LEN_NP == length))[0][0])
    j = sorted(jokers) + [0, 0]
    return int(tables.PAT_ID_NP[w, j[0], j[1]])


def _set_id(kinds, jokers=0):
    want = np.zeros(53, np.int8)
    want[list(kinds)] = 1
    want[JOKER] = jokers
    return next(int(m) for m in tables.SET_IDS_NP if np.array_equal(tables.MELD_CARDS_NP[m], want))


def _opened_p0(hand, melds1=(), pairs1=None, **kw):
    ids = S0.meld_ids.at[0].set(-1).at[1].set(-1).at[2].set(-1)
    ids = ids.at[0, 0].set(_find_meld([30, 31, 32]))                    # P0 has opened (D5-D7)
    for j, m in enumerate(melds1):
        ids = ids.at[1, j].set(m)
    pc = S0.pair_cards * 0
    if pairs1 is not None:
        pc = pc.at[1].set(pairs1)
    base = dict(meld_ids=ids, meld_count=jnp.array([1, len(melds1), 0]), pair_cards=pc,
                opened=jnp.array([True, True, False]))
    base.update(kw)
    return _state(hand, **base)


def test_joker_swaps():
    # P1's run H2 H3 JK(as H4): P0 lays off H4 and takes the joker; the run becomes natural
    s = _opened_p0(_vec((16, 1), (5, 1), (9, 1), (47, 1)), melds1=[_run_id(1, 2, 3, (4,))])
    assert bool(s.legal_action_mask[LAYOFF_BASE + 16]), "H4 swaps the run's joker"
    s2 = ENV.step(s, jnp.int32(LAYOFF_BASE + 16))
    assert int(s2.hands[0, JOKER]) == 1 and int(s2.hands[0, 16]) == 0
    assert int(s2.meld_ids[1, 0]) == _find_meld([14, 15, 16]), "the run is natural now"
    # joker pair S7+JK of a double: S7 swaps it out; the pair becomes S7 S7
    pc = S0.pair_cards[1] * 0
    pc = pc.at[6].set(1).at[JOKER].set(1)
    s = _opened_p0(_vec((6, 1), (9, 1), (47, 1)), pairs1=pc, is_double=jnp.array([False, True, False]))
    s2 = ENV.step(s, jnp.int32(LAYOFF_BASE + 6))
    assert int(s2.hands[0, JOKER]) == 1 and int(s2.pair_cards[1, 6]) == 2 and int(s2.pair_cards[1, JOKER]) == 0
    # triplet S7 H7 JK: D7 grows it to a quad, no joker back; quad S7 H7 D7 JK: C7 swaps the joker
    s = _opened_p0(_vec((32, 1), (9, 1), (47, 1)), melds1=[_set_id([6, 19], 1)])
    s2 = ENV.step(s, jnp.int32(LAYOFF_BASE + 32))
    assert int(s2.hands[0, JOKER]) == 0 and int(s2.meld_ids[1, 0]) == _set_id([6, 19, 32], 1)
    s = _opened_p0(_vec((45, 1), (9, 1), (47, 1)), melds1=[_set_id([6, 19, 32], 1)])
    s2 = ENV.step(s, jnp.int32(LAYOFF_BASE + 45))
    assert int(s2.hands[0, JOKER]) == 1 and int(s2.meld_ids[1, 0]) == _set_id([6, 19, 32, 45], 0)
    print("  ok: joker swaps from a run, a joker pair and a quad; a triplet just grows")


def test_joker_layoff_end_choice():
    # P0 holds JK + S9; P1's run S5-S7: the joker goes on the high end (S8) so S9 can follow
    s = _opened_p0(_vec((JOKER, 1), (8, 1), (47, 1), (12, 1)), melds1=[_find_meld([4, 5, 6])])
    assert bool(s.legal_action_mask[LAYOFF_BASE + JOKER])
    s2 = ENV.refresh(ENV._transition(s, jnp.int32(LAYOFF_BASE + JOKER)))
    assert int(s2.meld_ids[1, 0]) == _run_id(0, 5, 4, (8,)), "joker placed as S8"
    assert bool(s2.legal_action_mask[LAYOFF_BASE + 8]), "S9 now extends the run"
    print("  ok: a joker lay-off picks the end the hand can follow up on")


def test_islek_discard_and_fine():
    # opened P0 holding H10 (fits P1's H7-H9): H10 may not be discarded
    s = _opened_p0(_vec((22, 1), (9, 1), (47, 1), (12, 1)), melds1=[_find_meld([19, 20, 21])])
    assert not bool(s.legal_action_mask[DISCARD_BASE + 22]), "nobody throws an işlek card"
    assert bool(s.legal_action_mask[DISCARD_BASE + 9])
    # every card işlek (a double that already laid off): the ban is waived, no penalty
    s = _opened_p0(_vec((22, 1), (18, 1)), melds1=[_find_meld([19, 20, 21])],
                   is_double=jnp.array([True, False, False]), laid_off_this_turn=jnp.bool_(True))
    m = s.legal_action_mask
    assert bool(m[DISCARD_BASE + 22]) and bool(m[DISCARD_BASE + 18])
    c = 22 if bool(m[DISCARD_BASE + 22]) else 18
    s2 = ENV.step(s, jnp.int32(DISCARD_BASE + c))
    assert int(s2.score[0]) == int(s.score[0]), "no penalty"
    print("  ok: islek cards cant be discarded; waived (no penalty) when every card is islek")


def test_double_lays_off_once():
    # an opened double with two cards that fit the table: one lay-off this turn, not two
    s = _opened_p0(_vec((22, 1), (18, 1), (47, 1), (9, 1)), melds1=[_find_meld([19, 20, 21])],
                   is_double=jnp.array([True, False, False]))
    assert bool(s.legal_action_mask[LAYOFF_BASE + 22]) and bool(s.legal_action_mask[LAYOFF_BASE + 18])
    s2 = ENV.step(s, jnp.int32(LAYOFF_BASE + 22))
    assert not bool(s2.legal_action_mask[LAYOFF_BASE:DISCARD_BASE].any()), "one lay-off per turn"
    # the go-out search respects it: two lay-offs + a card to discard is no go-out for a double
    s3 = _opened_p0(_vec((22, 1), (18, 1), (47, 1)), melds1=[_find_meld([19, 20, 21])],
                    is_double=jnp.array([True, False, False]))
    assert not bool(s3.cand_valid[0] & (F(s3, 4)[0] > 0.5)), "a double can't lay off twice to go out"
    s4 = _opened_p0(_vec((22, 1), (18, 1), (47, 1)), melds1=[_find_meld([19, 20, 21])])
    assert bool(s4.cand_valid[0]) and F(s4, 4)[0] > 0.5, "a normal player can (lay off H6 and H10)"
    print("  ok: a double lays off once per turn (also inside the go-out search)")


def test_goout_with_swap():
    # opened P0: H4 swaps P1's joker (H2 H3 JK), then C5 C6 + that joker make a meld, D K is discarded
    s = _opened_p0(_vec((16, 1), (43, 1), (44, 1), (38, 1)), melds1=[_run_id(1, 2, 3, (4,))])
    assert bool(s.cand_valid[0]) and F(s, 4)[0] > 0.5, "the go-out uses the swapped-in joker"
    s2 = ENV.step(s, jnp.int32(PLAY_BASE))
    assert int(s2.hands[0].sum()) == 1 and int(s2.hands[0, 38]) == 1
    assert int(s2.meld_ids[1, 0]) == _find_meld([14, 15, 16])
    print("  ok: the exact go-out finds a go-out through a joker swap")



def test_double_fewer_pairs():
    # a closed double with six natural pairs: it may lay all six, or just the minimum five
    pairs = [0, 14, 28, 42, 9, 23]                       # SA H2 D3 C4 S10 HJ
    h = _vec(*[(k, 2) for k in pairs], (5, 1), (19, 1), (33, 1))
    s = _state(h, is_double=jnp.array([True, False, False]))
    v = _valid_slots(s)
    np_ = {i: round(F(s, 12)[i] * 7) for i in v}
    assert 6 in np_.values() and 5 in np_.values(), f"6-pair and 5-pair openings offered: {np_}"
    i5 = next(i for i in v if np_[i] == 5)
    laid = [k for k in pairs if int(s.cand_pairs[i5, k]) == 2]
    kept = [k for k in pairs if k not in laid]
    pen = tables.PENALTY_NP if hasattr(tables, "PENALTY_NP") else np.asarray(cand.PENALTY)
    assert len(kept) == 1 and all(pen[kept[0]] <= pen[k] for k in laid), "keeps the cheapest pair back"
    s2 = ENV.step(s, jnp.int32(PLAY_BASE + i5))
    assert int(s2.pair_count[0]) == 5 and int(s2.hands[0, kept[0]]) == 2
    print("  ok: a double may open with fewer pairs than it holds (the minimum, cheapest pair kept)")


def test_no_layoff_onto_fresh_meld():
    # an opened P0 holding H10: P1's H7-H9 takes it -- unless that meld is P0's own, laid this turn
    h79 = _find_meld([19, 20, 21])
    s = _opened_p0(_vec((22, 1), (1, 1), (47, 1)), melds1=[h79])
    assert bool(s.legal_action_mask[LAYOFF_BASE + 22]), "H10 onto someone's older meld"
    ids = s.meld_ids.at[1, 0].set(-1).at[0, 1].set(h79)
    fresh = jnp.zeros_like(s.meld_fresh).at[0, 1].set(True)
    s2 = ENV.refresh(s.replace(meld_ids=ids, meld_count=jnp.array([2, 0, 0]), meld_fresh=fresh))
    assert not bool(s2.legal_action_mask[LAYOFF_BASE + 22]), "not onto my own meld laid this turn"
    assert not bool(s2.legal_action_mask[DISCARD_BASE + 22]), "H10 is still işlek (can't be thrown)"
    s3 = ENV.refresh(s2.replace(meld_fresh=jnp.zeros_like(fresh)))
    assert bool(s3.legal_action_mask[LAYOFF_BASE + 22]), "one turn later it is fine"
    # the go-out search respects it: H10 + S2 with a fresh H7-H9 is no go-out
    s4 = ENV.refresh(s2.replace(hands=s2.hands.at[0].set(_vec((22, 1), (1, 1)))))
    assert not (bool(s4.cand_valid[0]) and F(s4, 4)[0] > 0.5), "no go-out through a fresh meld"
    s5 = ENV.refresh(s4.replace(meld_fresh=jnp.zeros_like(fresh)))
    assert bool(s5.cand_valid[0]) and F(s5, 4)[0] > 0.5, "...but next turn there is"
    # playing a laydown marks its melds fresh; the next turn clears it
    s6 = _opened_p0(_vec((19, 1), (20, 1), (21, 1), (22, 1), (1, 1), (47, 1), (9, 1)))
    i = next(i for i in _valid_slots(s6) if int(s6.cand_melds[i, 0]) >= 0)
    s7 = ENV.step(s6, jnp.int32(PLAY_BASE + i))
    assert bool(s7.meld_fresh[0, 1]) and not bool(s7.legal_action_mask[LAYOFF_BASE:DISCARD_BASE].any())
    d = next(c for c in range(K) if bool(s7.legal_action_mask[DISCARD_BASE + c]))
    s8 = ENV.step(s7, jnp.int32(DISCARD_BASE + d))
    assert not bool(s8.meld_fresh.any())
    print("  ok: no lay-offs onto a meld laid this turn (also inside the go-out search)")


def test_joker_last_goout_preferred():
    # 14 naturals in melds + a joker, closed: only the x4 go-outs (joker kept for the last
    # discard) are offered -- the same finish with the joker burned in a meld would pay x2
    h = _vec((4, 1), (5, 1), (6, 1), (7, 1), (17, 1), (18, 1), (19, 1), (38, 1), (51, 1), (12, 1),
             (40, 1), (41, 1), (42, 1), (43, 1), (JOKER, 1))
    s = _state(h)
    v = _valid_slots(s)
    assert v and all(F(s, 4)[i] > 0.5 and F(s, 5)[i] > 0.5 for i in v), "only joker-last go-outs"
    s2 = ENV.step(s, jnp.int32(PLAY_BASE + v[0]))
    assert int(s2.hands[0].sum()) == 1 and int(s2.hands[0, JOKER]) == 1
    s3 = ENV.step(s2, jnp.int32(DISCARD_BASE + JOKER))
    assert int(s3.finish_type) == 2 and list(map(int, s3.score)) == [0, 400, 400]
    # no joker-last go-out possible (D9 spare): the x2 joker-in-meld go-outs stay offered
    h2 = _vec((4, 1), (5, 1), (6, 1), (7, 1), (17, 1), (18, 1), (19, 1), (38, 1), (51, 1), (40, 1),
              (41, 1), (42, 1), (43, 1), (34, 1), (JOKER, 1))
    v2 = _valid_slots(_state(h2))
    assert v2, "the x2 go-out is still offered when x4 is impossible"
    # tur-ready (two jokers): the immediate finish keeps a joker (x4), and tur stays declarable
    h3 = _vec((4, 1), (5, 1), (6, 1), (7, 1), (17, 1), (18, 1), (19, 1), (38, 1), (51, 1), (40, 1),
              (41, 1), (42, 1), (43, 1), (JOKER, 2))
    s4 = _state(h3)
    v3 = _valid_slots(s4)
    assert v3 and all(F(s4, 5)[i] > 0.5 for i in v3) and bool(s4.legal_action_mask[A_DECLARE_TUR])
    print(f"  ok: {len(v)} joker-last go-outs only (x4 = 400 each); x2 kept when x4 impossible; tur ok")


def test_special_deal():
    from ellibir_jax.env import DECK_BASE
    from ellibir_jax.train import special_deal as sd
    B = 256
    fn = jax.jit(jax.vmap(sd.make_special_deck(ENV, frac=1.0, p_learner=0.0, dist_p=(1.0, 0.0, 0.0))))
    dealer = jax.random.randint(jax.random.PRNGKey(3), (B,), 0, 3)
    deck, use, route, seat = fn(jax.random.split(jax.random.PRNGKey(1), B), dealer, jnp.zeros(B, jnp.int32))
    base = np.sort(np.asarray(DECK_BASE))
    assert all((np.sort(np.asarray(deck[i])) == base).all() for i in range(B)), "106 cards conserved"
    st = ENV.batch_refresh(jax.jit(jax.vmap(lambda k, d, dk: ENV._deal(k, d, deck=dk)))(
        jax.random.split(jax.random.PRNGKey(2), B), dealer, deck))
    assert int(np.asarray(st.hands).max()) <= 2
    starter = (np.asarray(dealer) + 1) % 3
    m = np.asarray(use) & (np.asarray(seat) == starter)
    r = np.asarray(route)
    can = np.asarray(st.look[:, 8]) > 0.5
    jl = (np.asarray(st.cand_valid) & (np.asarray(st.cand_feat)[:, :, K + 5] > 0.5)).any(-1)
    assert can[m & (r == 0)].all() and jl[m & (r == 1)].all() and np.asarray(st.tur_ok)[m & (r == 2)].all()
    print(f"  ok: {B} special decks are permutations; distance-0 starters finish "
          f"(elden / joker-last / tur-ready all 100%)")


def test_match_potential():
    """The per-hand match-placement potential telescopes to the hard end-of-match placement."""
    from ellibir_jax.train.mixed_match import soft_placement
    from ellibir_jax.train.match import _placement
    rng = np.random.default_rng(0)
    B, P, N = 256, 3, 11
    ms = jnp.zeros((B, P))
    phi_prev = soft_placement(ms, jnp.zeros(B, jnp.int32), N, 100.0)
    assert np.allclose(np.asarray(phi_prev), 0.0)
    total = jnp.zeros((B, P))
    for h in range(N):
        pen = rng.choice([0, 0, 20, 45, 80, 100, 200, 400], size=(B, P)).astype(np.float32)
        ms = ms + pen
        phi = soft_placement(ms, jnp.full(B, h + 1, jnp.int32), N, 100.0)
        assert np.all(np.abs(np.asarray(phi)) <= 1.0 + 1e-6)
        total = total + (phi - phi_prev)
        phi_prev = phi
    assert np.allclose(np.asarray(total), np.asarray(_placement(ms)), atol=1e-5)
    # mid-match: the leader's potential is positive, symmetric pair sums to zero over seats
    mid = soft_placement(jnp.array([[0.0, 100.0, 200.0]]), jnp.array([5]), N, 100.0)
    assert float(mid[0, 0]) > 0 > float(mid[0, 2]) and abs(float(mid.sum())) < 1e-5


def test_logit_var_penalty():
    """The legal-logit variance penalty ignores illegal actions, is shift-invariant and keeps a
    gradient at a saturated policy (where the entropy gradient has vanished)."""
    from ellibir_jax.train.ppo import _legal_logit_var
    from ellibir_jax.train import network as net
    lg = jnp.array([200.0, 0.0, 3.0, -1e4])
    m = jnp.array([True, True, True, False])
    v = _legal_logit_var(lg, m)
    assert np.isclose(float(v), float(np.var([200.0, 0.0, 3.0])), rtol=1e-5)
    assert np.isclose(float(_legal_logit_var(lg + 37.0, m)), float(v), rtol=1e-5)
    g_var = jax.grad(lambda x: _legal_logit_var(x, m))(lg)
    g_ent = jax.grad(lambda x: net.entropy(x, m))(lg)
    assert float(g_var[0]) > 10.0 and float(g_var[3]) == 0.0
    assert abs(float(g_ent[0])) < 1e-30


def test_chase_rule_kick():
    """The chase rule: its mask is a subset of the legal actions, keeps go-outs, never
    allows a normal opening / double / discard pickup, and fires only for a closed seat while no
    opponent has opened. The kickstart loss keeps a gradient on a saturated policy."""
    from ellibir_jax.env import EllibirEnv
    from ellibir_jax.train import chase_rule
    from ellibir_jax.train.ppo import _kick
    from ellibir_jax.action import (A_DECLARE_DOUBLE, A_TAKE_DISCARD, PLAY_BASE, LAYOFF_BASE)
    env = EllibirEnv(3)
    rows = chase_rule.RULES["combo"]
    loose_rows = ((1, 0, 0, 99, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),)          # fires on any closed hand
    fired = 0
    for seed in range(6):
        s = env.refresh(env._deal(jax.random.PRNGKey(seed)))
        for _ in range(12):
            a = int(s.current_player)
            for rr in (rows, loose_rows):
                fire, m = chase_rule.rule_mask(s, s.current_player, rr)
                mask = np.asarray(s.legal_action_mask)
                m = np.asarray(m)
                assert not (m & ~mask).any(), "rule allows an illegal action"
                if bool(fire):
                    fired += 1
                    go = np.asarray(s.cand_feat[:, K + 4] > 0.5)
                    play = m[PLAY_BASE:LAYOFF_BASE]
                    assert not (play & ~go).any(), "rule allows a normal opening"
                    assert (play | ~(mask[PLAY_BASE:LAYOFF_BASE] & go)).all(), "rule removed a go-out"
                    assert not m[A_DECLARE_DOUBLE] and not m[A_TAKE_DISCARD]
                    assert not bool(s.opened[a]) and not bool(s.is_double[a])
                    assert not bool((s.opened & (np.arange(3) != a)).any())
            legal = np.flatnonzero(np.asarray(s.legal_action_mask))
            s = env.refresh(env._transition(s, jnp.int32(legal[seed % len(legal)])))
            if bool(s.terminated):
                break
    assert fired > 0, "the loose rule never fired"
    # kick loss on a saturated policy: opening logit 160 above the rule's choices
    logits = jnp.array([[160.0, 0.0, 0.5, -3.0]])
    mask = jnp.array([[True, True, True, False]])
    rmask = jnp.array([[False, True, True, False]])
    fire = jnp.array([True])
    nll, agree, frac = _kick(logits, mask, rmask, fire)
    assert float(nll) > 150 and float(agree) < 1e-60 and float(frac) == 1.0
    g = jax.grad(lambda x: _kick(x, mask, rmask, fire)[0])(logits)
    assert float(g[0, 0]) > 0.99 and float(g[0, 1] + g[0, 2]) < -0.99 and float(g[0, 3]) == 0.0


def test_stopping_decisions():
    """Stop-or-hold decisions: STOP / HOLD sets are legal, disjoint and non-empty; an upgrade
    deal (complete x2 hand, joker in a meld) gives a G decision and a tur deal a T decision;
    the exploration floor keeps a gradient at saturation and switches off above the floor."""
    from ellibir_jax.env import EllibirEnv
    from ellibir_jax.train import stopping, special_deal
    from ellibir_jax.train.ppo import _floor
    env = EllibirEnv(3)
    seen = set()
    for seed in range(5):
        s = env.refresh(env._deal(jax.random.PRNGKey(40 + seed)))
        for t in range(40):
            a = s.current_player
            typ, stop, hold, f = stopping.decision(s, a)
            typ = int(typ)
            mask = np.asarray(s.legal_action_mask)
            stop, hold, f = np.asarray(stop), np.asarray(hold), np.asarray(f)
            assert np.isfinite(f).all() and f.shape == (stopping.NF,)
            if typ > 0:
                seen.add(typ)
                assert not (stop & ~mask).any() and not (hold & ~mask).any()
                assert stop.any() and hold.any() and not (stop & hold).any(), (typ, seed, t)
            legal = np.flatnonzero(mask)
            s = env.refresh(env._transition(s, jnp.int32(legal[(seed + t) % len(legal)])))
            if bool(s.terminated):
                break
    assert 1 in seen, "no open-or-build decision met in random play"
    for route, want in ((4, 2), (2, 3)):
        w = [0.0] * 5
        w[route] = 1.0
        mk = special_deal.make_special_deck(env, frac=1.0, weights=tuple(w), dist_p=(1.0,), p_learner=1.0)
        hits = 0
        for seed in range(6):
            dealer = jnp.int32(seed % 3)
            starter = (dealer + 1) % 3
            deck, use, r, seat = mk(jax.random.PRNGKey(70 + seed), dealer, starter)
            s = env.refresh(env._deal(jax.random.PRNGKey(80 + seed), dealer, deck=deck))
            if int(s.current_player) != int(starter) or not bool(use):
                continue
            typ, stop, hold, f = stopping.decision(s, s.current_player)
            hits += int(typ) == want
        assert hits >= 3, (route, hits)
    logits = jnp.array([[160.0, 0.0, 0.5, -3.0]])
    mask = jnp.array([[True, True, True, False]])
    hold = jnp.array([[False, True, True, False]])
    hinge, p = _floor(logits, mask, hold, 0.02)
    assert float(hinge[0]) > 150 and float(p[0]) < 1e-60
    g = jax.grad(lambda x: _floor(x, mask, hold, 0.02)[0].sum())(logits)
    assert float(g[0, 0]) > 0.99 and float(g[0, 1] + g[0, 2]) < -0.99
    soft = jnp.array([[1.0, 0.0, 0.5, -3.0]])
    hinge2, p2 = _floor(soft, mask, hold, 0.02)
    assert float(p2[0]) > 0.02 and float(hinge2[0]) == 0.0
    g2 = jax.grad(lambda x: _floor(x, mask, hold, 0.02)[0].sum())(soft)
    assert float(jnp.abs(g2).max()) == 0.0


def main():
    for fn in (test_structural_joker_runs, test_layoff, test_one_shot_opening,
               test_goout_only_when_possible, test_taken_card_must_be_used,
               test_double_opening_keeps_pairs, test_gosterge_reveal_and_swap,
               test_last_stock_card_is_gosterge, test_tur, test_objection_rules,
               test_contest_heuristics, test_illegal_action_never_applied,
               test_policy_never_sees_privileged, test_conservation_all_branches,
               test_policies_legal_and_14_cards, test_full_aa_run, test_swap_after_stock_draw,
               test_exact_goout_layoff_chain, test_joker_swaps, test_joker_layoff_end_choice,
               test_islek_discard_and_fine, test_double_lays_off_once, test_goout_with_swap,
               test_double_fewer_pairs, test_no_layoff_onto_fresh_meld,
               test_joker_last_goout_preferred, test_special_deal, test_match_potential,
               test_logit_var_penalty, test_chase_rule_kick,
               test_stopping_decisions):
        print(fn.__name__)
        fn()
    print("\nAll JAX scenario tests passed.")


if __name__ == "__main__":
    main()
