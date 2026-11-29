# How 51 is played

51 (Elli Bir, Turkish for "fifty-one") is a rummy game from Turkey. Players draw and discard,
build melds, and try to empty their hand first. It is a penalty game: whoever is left holding
cards pays for them, and the lowest total after a match of 11 hands wins. This project plays it
with 3 or 4 players.

This page covers the rules as they are implemented in the environment. House rules for 51 vary
from table to table.

## Cards

The deck is two standard 52-card decks plus 2 jokers, 106 cards in total, so every card exists
twice.

| Card | Points |
|---|---|
| 2 to 10 | face value |
| J, Q, K | 10 |
| Ace | 11 (1 when it is the low end of a run, A-2-3) |
| Joker | 25 when caught in hand; inside a meld it counts as the card it stands for |

## The deal

Every player gets 14 cards. The player after the dealer (the starter) gets a 15th card face up
and plays the first turn without drawing. The remaining cards form the face-down stock: 63
cards with 3 players, 49 with 4.

The bottom card of the stock is turned face up. It is called the **gösterge** ("indicator"). It
stays public for the whole hand and is the last card anyone can draw. If the gösterge is a
joker, the dealer takes it face up in place of their 14th card, and that hand has no gösterge.

## A turn

1. Draw the top card of the stock, or take the top card of the discard pile.
2. Lay down cards if you can and want to.
3. Discard one card.

You never lay your hand down to zero. Going out means laying down everything except one card
and discarding that last card.

## Melds

* **Run:** 3 or more consecutive cards of one suit, from A-2-3 up to Q-K-A. The full
  A-2-...-K-A run is allowed; wrapping around (K-A-2) is not.
* **Set:** 3 or 4 cards of the same rank in different suits.

A joker can stand in for any card. Where it sits matters: ♠5 ♠6 + joker can be 4-5-6 or 5-6-7.

## Opening and the baraj

Before you lay anything down you must **open**: lay down melds worth at least the **baraj**
("barrier"), all in one go. The baraj starts at 51, which is where the game's name comes from.
Each opening raises it to one point more than that opening, so the next player has to beat it.

Once you have opened, you can lay down more melds and **lay off** single cards onto any meld on
the table, yours or an opponent's.

## Going double

Instead of opening with points, a closed player can **go double** (the Turkish word is
**çift**, "pair") and open with pairs of identical cards: at least 5 pairs, or 4 pairs and one
meld. Going double raises the baraj to at least 101 for everyone who is still closed. A double
player pays twice when they lose and makes everyone else pay twice when they win (see
[Scoring](#scoring)). A double may lay off only once per turn.

## Taking a discard

You may take the top discard instead of drawing, but you have to use it that turn:

* a closed player must open with it (inside a meld) or go double;
* an opened player must lay it down (in a meld, a pair or as a lay-off).

A normal player can never take a double player's discard.

**Objections.** When you ask for a discard, the player who threw it may object by going double,
if they are still closed and not double. You can then go double as well and take the card
anyway (a counter), or give it up and draw from the stock. An opened player cannot go double,
so if they are objected to they draw from the stock.

## Jokers on the table

* An opened player can swap a joker out of a meld: lay off the real card it stands for and take
  the joker into hand. A 3-card set never gives its joker back.
* A joker can be laid off onto any spot where a real card could go.

A card that some meld on the table would accept is **işlek** ("workable"). Nobody may discard
an işlek card unless it is their last card, or every card they could discard is işlek.

## Showing and swapping the gösterge

If you hold the twin of the gösterge you may show it, but only before your first draw from the
stock that hand. A double player who has shown it may later swap it into their hand while it is
still at the bottom of the stock, which gives them a free pair.

## Finishing

| Finish | When | Multiplier |
|---|---|---|
| Normal | you opened on an earlier turn | x1 |
| **Elden** ("from the hand") | you open and go out in the same turn, laying the whole hand down as your own melds or pairs | x2 |
| Elden with a joker last | an elden whose final discard is a joker | x4 |
| **Tur** | see below | x8 |

An elden needs no baraj. If you also lay off onto other players' melds in that turn, the finish
counts as normal (x1).

**Tur** (literally "round") is the biggest finish. A closed player whose hand is complete using
one joker, and who holds the second joker spare, can declare tur by discarding that spare joker.
Declaring raises the baraj to at least 101. From then on their hand is frozen: each turn they
throw back the card they drew, unless that card lets the whole hand go down with the joker as
the last discard. Then they lay down and discard the joker for x8.

## Scoring

When a hand ends, the finisher scores 0 and every other player pays:

```
base    = cards left in hand (points table above)   if the player had opened
          100                                       if the player never opened
penalty = base x finish multiplier
               x 2 if the finisher is double
               x 2 if this player is double
```

If the stock runs out before anyone goes out, everyone pays as if it were a normal finish with
no finisher. Example: a double player goes out elden with a joker last. A closed normal opponent
pays 100 x 4 x 2 = 800, and a closed double opponent pays 1,600.

A match is 11 hands with the dealer moving one seat each hand. The lowest total wins.

## 3 and 4 players

The rules are the same. With 4 players the stock is smaller (49 cards), so far more hands end
with the stock running out.

## Terms

| Term | Meaning |
|---|---|
| Elli Bir | "fifty-one", the game |
| baraj | the minimum points needed to open; starts at 51 |
| çift / double | a pair of identical cards; going double means opening with pairs |
| elden | going out in the same turn you open (x2) |
| gösterge | the face-up bottom card of the stock |
| işlek | a card that a meld on the table would accept |
| tur | a frozen hand waiting for the card that frees its joker (x8) |
