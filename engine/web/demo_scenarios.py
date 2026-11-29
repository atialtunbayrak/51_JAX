"""Feature-demo positions for the JAX engine: each one sets up a rule / engine feature so it can
be tried in one click (all hands visible, you drive whichever seat is on the clock).

Positions are built card-consistently: the cards named for hands / melds / pairs / discards
are taken out of the 106-card deck, the remaining cards fill the other hands and the stock
(the gösterge is the stock's bottom card), so the 106-card invariant holds.
"""

from __future__ import annotations

import numpy as np
import jax
import jax.numpy as jnp

from ellibir_jax import tables
from ellibir_jax.state import MAX_MELDS

K, JOKER = 53, 52
_SUIT = {"S": 0, "H": 1, "D": 2, "C": 3}
_RANK = {"A": 1, "J": 11, "Q": 12, "K": 13}


def card(c: str) -> int:
    """'S5' -> ♠5, 'HA' -> ♥A, 'D10', 'CK', 'JK' (joker)."""
    if c == "JK":
        return JOKER
    s, r = _SUIT[c[0]], c[1:]
    return s * 13 + (_RANK[r] if r in _RANK else int(r)) - 1


def cards(spec: str) -> list[int]:
    return [card(x) for x in spec.split()]


def run(suit: str, start: int, length: int, jokers=()) -> int:
    """Structural run meld id (`jokers` = cell values held by jokers, e.g. (7,))."""
    s = _SUIT[suit]
    w = np.nonzero((tables.WIN_SUIT_NP == s) & (tables.WIN_START_NP == start)
                   & (tables.WIN_LEN_NP == length))[0][0]
    j = sorted(jokers) + [0, 0]
    return int(tables.PAT_ID_NP[w, j[0], j[1]])


def set_(spec: str, jokers: int = 0) -> int:
    want = np.zeros(K, np.int8)
    for k in cards(spec):
        want[k] += 1
    want[JOKER] = jokers
    for m in tables.SET_IDS_NP:
        if np.array_equal(tables.MELD_CARDS_NP[m], want):
            return int(m)
    raise ValueError(spec)


def build(env, *, hands=None, melds=None, pairs=None, discard=(), gosterge=None, to_act=0,
          phase=1, opened=(), double=(), barrier=51, revealed=(), drew=(), stock_n=None,
          stock_top=None, seed=0, **extra):
    """A consistent State. hands {seat: 'S5 S6 ...'}; melds {seat: [meld ids]}; pairs
    {seat: 'D9 D9 ...'}; discard [(card, owner)] bottom->top; unspecified seats get 14 cards
    minus what they have laid."""
    P = env.P
    rng = np.random.default_rng(seed)
    H = np.zeros((P, K), np.int32)
    for p, spec in (hands or {}).items():
        for k in cards(spec):
            H[p, k] += 1
    ids = np.full((P, MAX_MELDS), -1, np.int32)
    laid = np.zeros(P, np.int32)
    used = H.sum(0)
    for p, lst in (melds or {}).items():
        for j, m in enumerate(lst):
            ids[p, j] = m
            used = used + tables.MELD_CARDS_NP[m]
            laid[p] += tables.MELD_SIZE_NP[m]
    PC = np.zeros((P, K), np.int32)
    for p, spec in (pairs or {}).items():
        for k in cards(spec):
            PC[p, k] += 1
        laid[p] += PC[p].sum()
    used = used + PC.sum(0)
    disc = [(card(c), o) for c, o in discard]
    for k, _ in disc:
        used[k] += 1
    g = card(gosterge) if gosterge else None
    if g is not None:
        used[g] += 1
    left = 2 - used
    assert (left >= 0).all(), f"over-used cards: {[i for i in range(K) if left[i] < 0]}"
    pool = np.repeat(np.arange(K), left)
    rng.shuffle(pool)
    pool = list(pool)
    for p in range(P):
        if p not in (hands or {}):
            n = max(0, 14 - laid[p] - (1 if p == to_act and phase == 1 else 0) * 0)
            for _ in range(n):
                H[p, pool.pop()] += 1
    if g is None:
        g = pool.pop()
    stock = [g] + pool
    if stock_n is not None:                     # keep only stock_n cards in the stock: the rest go to
        extra_cards, stock = stock[stock_n:], stock[:stock_n]   # the discard pile (bottom), oldest first
        disc = [(k, (to_act + 1) % P) for k in extra_cards] + disc
    if stock_top is not None:
        t = card(stock_top)
        i = len(stock) - 1 - stock[::-1].index(t) if t in stock[1:] else None
        assert i is not None and i > 0, f"{stock_top} not available for the stock top"
        stock[i], stock[-1] = stock[-1], stock[i]
    s0 = env._deal(jax.random.PRNGKey(seed))
    deck = np.concatenate([np.array(stock, np.int32), np.zeros(106 - len(stock), np.int32)])
    dl = len(disc)
    dc = np.full(106, -1, np.int32)
    do = np.full(106, -1, np.int32)
    for i, (k, o) in enumerate(disc):
        dc[i], do[i] = k, o
    zP = np.zeros(P, bool)

    def flags(seats):
        a = zP.copy()
        a[list(seats)] = True
        return jnp.asarray(a)
    fields = dict(
        hands=jnp.asarray(H), known=jnp.zeros((P, K), jnp.int32), deck=jnp.asarray(deck),
        stock_top=jnp.int32(len(stock) - 1), gosterge=jnp.int32(g),
        gosterge_available=jnp.bool_(True), discard=jnp.asarray(dc), discard_owner=jnp.asarray(do),
        discard_len=jnp.int32(dl), last_discarder=jnp.int32(disc[-1][1] if disc else -1),
        meld_ids=jnp.asarray(ids), meld_count=jnp.asarray((ids >= 0).sum(1).astype(np.int32)),
        pair_cards=jnp.asarray(PC), pair_count=jnp.asarray((PC[:, :JOKER] >= 1).sum(1).astype(np.int32)),
        opened=flags(opened), is_double=flags(double), double_declared=jnp.bool_(bool(double)),
        gosterge_revealed=flags(revealed), drew_stock_ever=flags(drew), to_act=jnp.int32(to_act),
        phase=jnp.int32(phase), barrier=jnp.int32(barrier), go_table=jnp.full((P * MAX_MELDS,), -1, jnp.int32),
        turns=jnp.full((P,), 3, jnp.int32))
    fields.update(extra)
    return env.refresh(s0.replace(**fields))


# --------------------------------------------------------------------------- #
# the scenarios
# --------------------------------------------------------------------------- #
def _tur_frozen(env, top_card, seed):
    base = "S2 S3 S4 S5 H2 H3 H4 H5 D2 D3 D4 C2 C3"
    s = build(env, hands={0: base + " JK JK"}, seed=seed)             # complete + spare joker
    waits = s.tur_wait_cand
    return build(env, hands={0: base + " JK"}, discard=[("JK", 0), ("H9", 1), ("SK", 2)], phase=0,
                 stock_top=top_card, seed=seed, tur_declared=jnp.bool_(True), tur_player=jnp.int32(0),
                 tur_waits=waits, barrier=101, locked_discard_index=jnp.int32(0))


def _double_tur(env):
    base = "S3 S3 H6 H6 D9 D9 CJ CJ SQ SQ HK HK C5"
    s = build(env, hands={0: base + " JK JK"}, double=[0], seed=31)        # complete + spare joker
    waits = s.tur_wait_cand
    return build(env, hands={0: base + " JK"}, discard=[("JK", 0), ("H9", 1), ("SK", 2)], phase=0,
                 stock_top="C5", double=[0], seed=31, tur_declared=jnp.bool_(True), tur_player=jnp.int32(0),
                 tur_waits=waits, barrier=101, locked_discard_index=jnp.int32(0))


SCENARIOS = [
    # ---- going out ----------------------------------------------------------------
    dict(id="goout_layoff", group="Going out", title="Exact go-out incl. a lay-off onto an opponent",
         explain="P0 is closed and can lay down everything except one card this turn - four melds AND "
                 "laying ♥10 off onto P1's ♥7-♥8-♥9. The exact go-out search finds it (it is always "
                 "slot 0), and because P0 can go out, only go-out laydowns are offered (option b). "
                 "Discarding instead declines the win.",
         build=lambda env: build(env, hands={0: "S5 S6 S7 S10 SJ SQ SK D8 C8 H8 D2 D3 D4 H10 CK"},
                                 melds={1: [run("H", 7, 3)]}, opened=[1], seed=1)),
    dict(id="goout_opened", group="Going out", title="Opened player goes out by lay-offs only",
         explain="P0 has already opened. ♥10 fits P1's run, ♠8 and ♠9 extend P0's own ♠5-♠7, and ♣Q "
                 "completes the set of queens - so P0 can go out with no new meld at all. Slot 0 "
                 "lays off everything and leaves ♦K to discard (×1, P0 opened earlier).",
         build=lambda env: build(env, hands={0: "H10 S8 S9 CQ DK"},
                                 melds={0: [run("S", 5, 3), set_("HQ DQ SQ"), run("C", 2, 4)],
                                        1: [run("H", 7, 3)]}, opened=[0, 1], seed=2)),
    dict(id="elden_joker", group="Going out", title="Elden + joker discard (×4)",
         explain="A closed hand that is complete with a spare joker: lay everything down at once "
                 "(elden, ×2) and finish by discarding the joker (×4). The go-out search prefers "
                 "the joker as the last card.",
         build=lambda env: build(env, hands={0: "S2 S3 S4 S5 H7 H8 H9 H10 DJ DQ DK C5 D5 H5 JK"}, seed=3)),
    dict(id="aa_run", group="Melds", title="The full A-2-…-K-A run (14 cards, 96 points)",
         explain="Runs can be up to 14 cards: A-2-…-K-A uses both aces (low ace 1 point, high ace "
                 "11). P0 holds ♠A ♠A and ♠2-♠K, so laying it all down and discarding ♥K is an "
                 "elden finish. (K-A-2 wrap-arounds are still illegal.)",
         build=lambda env: build(env, hands={0: "SA S2 S3 S4 S5 S6 S7 S8 S9 S10 SJ SQ SK SA HK"}, seed=4)),
    dict(id="joker_place", group="Melds", title="Where the joker sits is a choice",
         explain="♠5 ♠6 + joker can be laid as 4-5-6 (15 points, open ends ♠3/♠7) or 5-6-7 (18 "
                 "points, ends ♠4/♠8). Both appear as different laydowns - compare the points.",
         build=lambda env: build(env, hands={0: "S5 S6 JK HJ HQ HK D10 C10 S10 C2 C3 C4 D7 C9 H2"}, seed=5)),
    dict(id="baraj", group="Melds", title="The baraj ratchets up",
         explain="The baraj (opening threshold) is 51. When a normal player opens, it rises to their "
                 "opening's points + 1 for everyone still closed. Open with the strongest laydown "
                 "here and watch the baraj in the status bar jump.",
         build=lambda env: build(env, hands={0: "SJ SQ SK HJ HQ HK D10 C10 S10 C2 C3 C4 D7 C9 H2"}, seed=6)),
    # ---- the discard --------------------------------------------------------------
    dict(id="taken_card", group="Discards & objections", title="A taken discard must be used",
         explain="P2 just threw ♥8, which completes P0's ♥6-♥7. Take it: P2 (closed) may object "
                 "first - play P2's 'Allow'. Then every opening P0 is offered uses ♥8 (a closed "
                 "taker must open WITH it), or P0 can declare double instead.",
         build=lambda env: build(env, hands={0: "H6 H7 SJ SQ SK DJ DQ DK C3 C7 S2 D5 H2 CA"},
                                 discard=[("C9", 1), ("H8", 2)], phase=0, seed=7)),
    dict(id="double_discard", group="Discards & objections", title="Normals never take a double's discard",
         explain="P2 has declared double and discarded ♣9. P0 plays normal, so 'Take the top "
                 "discard' is not offered - only doubles may pick up a double's card.",
         build=lambda env: build(env, hands={0: "C7 C8 SJ SQ SK DJ DQ DK C3 S7 S2 D5 H2 CA"},
                                 discard=[("H4", 1), ("C9", 2)], double=[2], phase=0, seed=8)),
    dict(id="objection", group="Discards & objections", title="Objection → counter-double",
         explain="P0 asks for P2's ♦9. P2 (closed) can object by declaring double. P0 can then "
                 "counter - declare double too and take the card anyway - or give it up and draw "
                 "from the stock. P0 holds plenty of pairs, so the counter is tempting.",
         build=lambda env: build(env, hands={0: "D9 S4 S4 H7 H7 CJ CJ DQ DQ S2 H10 C5 SK HA"},
                                 discard=[("C3", 1), ("D9", 2)], phase=0, seed=9)),
    dict(id="objection_opened", group="Discards & objections", title="Objection against an opened player",
         explain="P0 has opened and asks for P2's ♥10 (it extends P0's ♥7-♥9). P2 can still object; an "
                 "opened player can't go double, so P0 can only give it up and draw from the stock.",
         build=lambda env: build(env, hands={0: "S2 S9 C4 DK CA"},
                                 melds={0: [run("H", 7, 3), set_("SJ HJ DJ"), run("C", 6, 3)]},
                                 discard=[("D3", 1), ("H10", 2)], opened=[0], phase=0, seed=10)),
    dict(id="isler", group="Discards & objections", title="İşler atma: closed players can't throw playable cards",
         explain="P0 is closed and holds ♥10, which would fit P1's ♥7-♥9 run on the table. A closed "
                 "player may not discard a card that works on the table (unless nothing else is "
                 "left), so ♥10 is missing from the discard options.",
         build=lambda env: build(env, hands={0: "H10 S2 S5 S9 C4 C8 DK DA H3 H6 CQ SJ D6 D10 C2"},
                                 melds={1: [run("H", 7, 3)]}, opened=[1], seed=11)),
    # ---- doubles -------------------------------------------------------------------
    dict(id="double_5pairs", group="Doubles", title="Double opening with ≥ 5 pairs (pairs only)",
         explain="P0 has declared double and holds exactly five pairs - the minimum. A closed double opens with ≥ 5 pairs "
                 "(no meld) or ≥ 4 pairs + one 3-4 card meld; points don't matter.",
         build=lambda env: build(env, hands={0: "S3 S3 H6 H6 D9 D9 CJ CJ SQ SQ C2 D5 S7 H10 CA"},
                                 double=[0], seed=12)),
    dict(id="double_elden", group="Doubles", title="Double elden: open and go out at once (x2, x2)",
         explain="P0 is a closed double holding seven pairs and one loose card. Laying all seven pairs and "
                 "discarding the last card opens and finishes in one turn: elden x2, and a double finisher "
                 "deals x2 more - each closed opponent pays 100 x2 x2 = 400.",
         build=lambda env: build(env, hands={0: "S3 S3 H6 H6 D9 D9 CJ CJ SQ SQ HK HK C5 C5 D2"},
                                 double=[0], seed=29)),
    dict(id="double_elden_joker", group="Doubles", title="Double elden + joker discard (x4, x2)",
         explain="P0 is a closed double with seven natural pairs and a joker. Laying the pairs and finishing "
                 "on the joker is elden + joker (x4), doubled again for a double finisher: 100 x4 x2 = 800 "
                 "from each closed opponent.",
         build=lambda env: build(env, hands={0: "S3 S3 H6 H6 D9 D9 CJ CJ SQ SQ HK HK C5 C5 JK"},
                                 double=[0], seed=30)),
    dict(id="double_tur", group="Doubles", title="Double tur: the joker freed by a pair (x8, x2)",
         explain="P0 is a closed double who declared tur: six natural pairs + ♣5 paired with a joker, the "
                 "spare joker thrown. Its only wait is the second ♣5. Draw it: the pair goes natural, P0 lays "
                 "everything and discards the joker - tur x8, x2 for a double: 1,600 per closed opponent.",
         build=lambda env: _double_tur(env)),
    dict(id="double_meld", group="Doubles", title="Double opening: 4 pairs + one meld",
         explain="Four pairs plus the run ♣5-♣6-♣7 is also a legal double opening (at most one meld "
                 "for a double, ever).",
         build=lambda env: build(env, hands={0: "S3 S3 H6 H6 D9 D9 CJ CJ C5 C6 C7 D2 SK H10 SA"},
                                 double=[0], seed=13)),
    dict(id="double_two_melds", group="Doubles", title="Double opening: choose which meld",
         explain="P0 (double) has four pairs and two possible melds: the run ♣5-♣6-♣7 and the set "
                 "♠K-♥K-♦K. A double lays only one meld, so both openings are offered - pick the one "
                 "you want down; the other cards stay in hand.",
         build=lambda env: build(env, hands={0: "S3 S3 H6 H6 D9 D9 CJ CJ C5 C6 C7 SK HK DK S2"},
                                 double=[0], seed=32)),
    dict(id="double_fewer", group="Doubles", title="Double opening with fewer pairs than you hold",
         explain="P0 (double) holds six pairs. It may lay all six, or open with just the minimum five "
                 "and keep a pair in hand (the cheapest one stays back).",
         build=lambda env: build(env, hands={0: "S3 S3 H6 H6 D9 D9 CJ CJ SQ SQ HK HK C2 D5 S7"},
                                 double=[0], seed=33)),
    dict(id="gosterge_show", group="Gösterge", title="Showing the gösterge",
         explain="P0 holds a duplicate of the gösterge (the stock's bottom card, ♦9) and hasn't drawn "
                 "from the stock yet this hand, so 'Show the gösterge' is legal now. After a stock "
                 "draw it no longer is.",
         build=lambda env: build(env, hands={0: "D9 S4 S4 H7 H7 CJ CJ DQ S2 H10 C5 SK HA C8"},
                                 discard=[("C3", 2)], gosterge="D9", phase=0, seed=14)),
    dict(id="gosterge_swap", group="Gösterge", title="Swapping the gösterge (you pick the card)",
         explain="P0 is a double who showed the gösterge (♦9) and holds its twin. 'Swap the gösterge' "
                 "takes the ♦9 into hand; then pick the card that goes into the gösterge slot (it stays "
                 "the stock's last card, marked 'swapped by P0'). The turn goes on - now with five pairs "
                 "to open with - and ends with a normal discard.",
         build=lambda env: build(env, hands={0: "D9 S4 S4 H7 H7 CJ CJ DQ DQ S2 H10 C5 SK HA C8"},
                                 gosterge="D9", double=[0], revealed=[0], seed=15)),
    # ---- tur -----------------------------------------------------------------------
    dict(id="tur_declare", group="Tur", title="Declaring tur",
         explain="P0 is closed with a complete hand using one joker (♣2-♣3-JK) and a spare joker. "
                 "'Declare tur' discards the spare joker; from then on the hand is frozen and only a "
                 "card that frees the joker (here ♣A or ♣4) finishes - for ×8.",
         build=lambda env: build(env, hands={0: "S2 S3 S4 S5 H2 H3 H4 H5 D2 D3 D4 C2 C3 JK JK"}, seed=16)),
    dict(id="tur_throwback", group="Tur", title="Tur: frozen hand throws back a non-wait",
         explain="P0 declared tur earlier. Draw from the stock: the card (♦7) doesn't free the joker, "
                 "so the only legal move is to throw it straight back.",
         build=lambda env: _tur_frozen(env, "D7", 17)),
    dict(id="tur_win", group="Tur", title="Tur: a wait finishes ×8",
         explain="P0 declared tur earlier. Draw: ♣4 frees the joker (♣2-♣3-♣4), so P0 lays the hand "
                 "down and discards the joker - a tur finish, ×8 (800 per closed opponent).",
         build=lambda env: _tur_frozen(env, "C4", 18)),
    dict(id="tur_take", group="Tur", title="Tur: only a freeing discard can be taken",
         explain="P0 declared tur earlier and P2 just threw ♣A, one of P0's waits - so P0 may take it "
                 "and go out. Any other discard could not be taken.",
         build=lambda env: build(env, hands={0: "S2 S3 S4 S5 H2 H3 H4 H5 D2 D3 D4 C2 C3 JK"},
                                 discard=[("JK", 0), ("H9", 1), ("CA", 2)], phase=0, seed=19, barrier=101,
                                 tur_declared=jnp.bool_(True), tur_player=jnp.int32(0),
                                 tur_waits=jnp.zeros(K, bool).at[jnp.array([card("CA"), card("C4")])].set(True),
                                 locked_discard_index=jnp.int32(0))),
    dict(id="fresh_meld", group="Jokers & işlek", title="No lay-offs onto a meld laid this turn",
         explain="P0 laid ♥7-♥9 this turn. ♥10 fits it, but nobody may lay off onto a meld laid the same "
                 "turn - one turn later it is fine. ♠8 can still go onto P1's older ♠5-♠7. (♥10 is işlek, "
                 "so it can't be thrown either.)",
         build=lambda env: build(env, hands={0: "H10 S8 C2 DK"},
                                 melds={0: [run("D", 2, 4), run("H", 7, 3)], 1: [run("S", 5, 3)]},
                                 opened=[0, 1], seed=34, opened_this_turn=jnp.bool_(True),
                                 meld_fresh=jnp.zeros((env.P, MAX_MELDS), bool).at[0, :2].set(True))),
    # ---- jokers & işlek --------------------------------------------------------------
    dict(id="swap_run", group="Jokers & işlek", title="Swap a joker out of a run, then use it",
         explain="P1's run ♥2-♥3-JK has the joker standing in for ♥4. P0 (opened) lays off ♥4 and takes "
                 "the joker back into hand - it is a lay-off. The joker can be used the same turn: "
                 "♣5-♣6 + the joker go down and P0 goes out with ♦K. The go-out (slot 0) plans exactly that.",
         build=lambda env: build(env, hands={0: "H4 C5 C6 DK"}, melds={0: [run("D", 5, 3)], 1: [run("H", 2, 3, (4,))]},
                                 opened=[0, 1], seed=21)),
    dict(id="swap_pair", group="Jokers & işlek", title="Swap a joker out of a double's joker pair",
         explain="P1 (double) laid ♠7 + joker as a pair. That makes ♠7 işlek: nobody may throw it, and "
                 "an opened player holding ♠7 can lay it off into the pair and take the joker.",
         build=lambda env: build(env, hands={0: "S7 S9 C2 DK"}, melds={0: [run("D", 5, 3)]},
                                 pairs={1: "S7 JK H3 H3 C9 C9 D4 D4 SQ SQ"}, opened=[0, 1], double=[1], seed=22)),
    dict(id="swap_quad", group="Jokers & işlek", title="Triplet vs quad with a joker",
         explain="P1 has ♠8 ♥8 JK (a triplet with a joker) and ♠7 ♥7 ♦7 JK (a quad with a joker). "
                 "Laying ♦8 onto the triplet only grows it to a quad - no joker back. Laying ♣7 onto the "
                 "quad (its one missing suit) swaps the joker out to P0.",
         build=lambda env: build(env, hands={0: "D8 C7 S2 HK"}, melds={0: [run("D", 2, 3)],
                                                                       1: [set_("S8 H8", 1), set_("S7 H7 D7", 1)]},
                                 opened=[0, 1], seed=23)),
    dict(id="two_joker_set", group="Jokers & işlek", title="A two-joker triplet",
         explain="P1 has ♠9 JK JK. Every other nine is işlek: laying ♥9 makes a two-joker quad and gives "
                 "nothing back; then ♦9 (a missing suit of that quad) swaps one joker out.",
         build=lambda env: build(env, hands={0: "H9 D9 S2 CK"}, melds={0: [run("D", 2, 3)], 1: [set_("S9", 2)]},
                                 opened=[0, 1], seed=24)),
    dict(id="joker_chain", group="Jokers & işlek", title="Lay a joker off to bridge a run",
         explain="P0 (opened) holds a joker and ♠9; P1 has ♠5-♠7. The joker goes on the high end as ♠8 - the "
                 "engine picks the end the hand can follow up on - then ♠9 follows and P0 goes out. "
                 "(An opened player finishing on a joker gets no multiplier.)",
         build=lambda env: build(env, hands={0: "JK S9 DK"}, melds={0: [run("D", 5, 3), run("C", 2, 3)],
                                                                     1: [run("S", 5, 3)]},
                                 opened=[0, 1], seed=25)),
    dict(id="islek_ban", group="Jokers & işlek", title="Nobody throws an işlek card",
         explain="P0 has opened and holds ♥10, which fits P1's ♥7-♥9. An işlek card may never be "
                 "discarded (only laid off) unless it is the finishing discard - ♥10 is missing from the "
                 "discard options; lay it off instead.",
         build=lambda env: build(env, hands={0: "H10 S2 C8 DK"}, melds={0: [run("D", 2, 3)], 1: [run("H", 7, 3)]},
                                 opened=[0, 1], seed=26)),
    dict(id="islek_fine", group="Jokers & işlek", title="Every card işlek: the ban is waived",
         explain="P0 is an opened double that already laid off this turn, and both cards left (♥6, ♥10) "
                 "fit P1's ♥7-♥9. It may not lay off again, so the işlek ban is waived for this discard "
                 "- either card may go, with no penalty.",
         build=lambda env: build(env, hands={0: "H6 H10"}, pairs={0: "S3 S3 D9 D9 CJ CJ SQ SQ HK HK C5 C5"},
                                 melds={1: [run("H", 7, 3)]}, opened=[0, 1], double=[0], seed=27,
                                 laid_off_this_turn=jnp.bool_(True))),
    dict(id="double_once", group="Jokers & işlek", title="A double lays off once per turn",
         explain="P0 is an opened double holding ♥6 and ♥10, both fitting P1's ♥7-♥9. It may lay off one "
                 "of them this turn - after that, no more lay-offs (swaps and joker lay-offs count too).",
         build=lambda env: build(env, hands={0: "H6 H10 S2 CK"}, pairs={0: "S3 S3 D9 D9 CJ CJ SQ SQ HK HK"},
                                 melds={1: [run("H", 7, 3)]}, opened=[0, 1], double=[0], seed=28)),
    # ---- the stock -----------------------------------------------------------------
    dict(id="stock_out", group="Stock", title="The last stock card is the gösterge",
         explain="Only one card is left in the stock - the gösterge (♥Q). P0 draws it (that spends "
                 "the gösterge), discards, and since the stock is empty the hand ends: closed players "
                 "pay 100, opened players their hand's points.",
         build=lambda env: build(env, hands={0: "S2 S9 C4 DK CA H5 H6 D3 D8 C10 SJ S6 C7 HA"},
                                 gosterge="HQ", stock_n=1, phase=0, seed=20)),
]


def by_id(sid: str) -> dict:
    return next(s for s in SCENARIOS if s["id"] == sid)
