# How sealed_lab Works

When you paste a Sealed pool into `sealed_lab` and click **Build best decks**, the app shows up to five decks with estimated win rates, scores from 0 to 100, and per-card values. This page explains in plain language where those numbers come from, how the builder picks cards and lands, what the app refuses to claim, and how every model change is tested before it ships.

No statistics background is needed. Any technical term is explained in one line.

---

## 1. Where the data comes from

Everything `sealed_lab` learns about a set starts from the public datasets published by [17Lands](https://www.17lands.com/public_datasets), recorded by MTG Arena players using the 17Lands tracker. Card costs, types, and mana symbols come from [Scryfall](https://scryfall.com).

17Lands publishes three kinds of files per set:

- **Game files** record Draft (Premier Draft, Traditional Draft) and Sealed (Best-of-1 Sealed, Best-of-3 Traditional Sealed) games: each deck, sideboard, play or draw, mulligans, the pilot's 17Lands win-rate tier, opponent colors, and who won.
- **Pick files** record draft picks from Premier and Traditional Draft: each pack, the card taken, whether it made the main deck, and the run's record.
- **Replay files** record turn-by-turn detail for a subset of games, including the first seven-card opening hand shown before any mulligan decision and what lands and spells were played each turn. Not every set has replay files on 17Lands (ECL and FRA do not).

Three terms have fixed meanings in the app:

- **Pool:** all the cards you opened in your Sealed packs (excluding unlimited basic lands).
- **Deck:** one 40-card main-deck build registered for a game. Rebuilding mid-event changes your deck while your pool stays the same.
- **Run:** one complete Arena event (such as 5–3 in Bo1 Sealed or 2–1 in Bo3 Sealed). In Bo3, a run's main deck is its registered game-1 deck, not the sideboarded builds from games 2 and 3.

---

## 2. How games become card values

Most stats sites headline raw win rates, such as game-in-hand win rate. `sealed_lab` does **not** use raw win rates to value cards. Raw win rates mix three things together: how good the card is, how strong the *rest* of the deck is, and how skilled the players running it are. A filler common in the best color pair often posts a higher raw win rate than a bomb stuck in a weak color pair.

Instead, `sealed_lab` estimates how much adding one copy of a card changes a deck's chance of winning a game, **holding the rest of the deck and the pilot fixed**.

### Why a card's value depends on the deck it is in

Cards do not win games alone; the shape of your 40 cards matters too. Alongside individual cards, the model measures:

- **Lands:** land count and how far it sits from 17.
- **Creatures and mana curve:** creature and non-creature counts, spell counts from mana value 1 or less through 6+, and average spell cost.
- **Colors and splashes:** main colors, splash cards, and splash mana symbols.
- **Mana consistency:** simulated screw, flood, color screw, mulligans, and uncastable cards.

Because these deck-shape terms are fitted alongside the cards, a cheap two-drop creature helps both through its own value and by smoothing your curve, while a fourth six-drop pays a curve penalty even if it looks strong alone.

### Pilot skill and learning in stages

Strong players win more with almost any deck. To avoid confusing "good players play this card" with "this card wins games," the model adjusts every game for the pilot's overall 17Lands win-rate tier, play or draw, both players' mulligans, opponent colors, and when in the format the game was played.

Sealed also has far fewer 17Lands games than Draft, and Bo3 Sealed has fewer still. Learning Bo3 from scratch would leave most rares noisy. So `sealed_lab` learns in three stages, each starting from the one before it:

1. **Draft** goes first, using the largest game volume to set baseline card values. (For sets with fewer than 40,000 Draft games, early draft picks 1–5 give the Draft stage a starting hint.)
2. **Best-of-1 Sealed** starts from the Draft values (scaled to how well Draft translates to Sealed in that set) and adjusts wherever Sealed games show a real difference.
3. **Best-of-3 Sealed** starts from Best-of-1 Sealed and adjusts again where Bo3 data is strong enough.

Cards with fewer than 2,000 card-games of exposure in the target format lean heavily on the earlier stage and carry a yellow **low data** badge.

---

## 3. How uncertain the numbers are

Even tens of thousands of games leave estimation noise: a slightly different sample of runs would nudge every card value and flip close choices.

To measure that uncertainty, `sealed_lab` refits the Sealed stages **16 extra times** on resampled versions of the set's Sealed runs (whole runs drawn with replacement, while the Draft starting point is varied within its own uncertainty). These are called **bootstrap refits**, or **draws** in the app. Each draw is one plausible version of the model given the data.

Those 16 draws power three parts of the app:

- **Win-rate and score intervals** show an 80% range across the 16 draws — *model uncertainty*, not game-to-game luck.
- **`P(better)` and `P(best)`** count how many of the 16 draws prefer a swap or a deck family, stepping in increments of 1/16 (about 6%).
- **Pool trainer grading** reports lines like **"Model #1 beats your deck in 11 of 16 draws."**

Read that line carefully:

- **What it means:** 11 of the 16 model refits rank Model #1 above your build and 5 rank your build ahead (or tied). A split like 10–6 or 11–5 means the builds are close enough that estimation noise explains much of the gap.
- **What it does not mean:** It is **not** a head-to-head match win rate (it does not mean Model #1 wins 11 of 16 games against you). It also slightly favors Model #1, which was discovered by searching under those same 16 draws.

That is why Pool trainer's **Tricky** mode splits the 16 draws in half: it chooses Model #1 using only the 8 even draws, then checks whether that deck still beats the 17Lands pilot on at least **7 of the 8 odd draws** it never saw during the search.

---

## 4. How the builder builds a deck

A Sealed pool of around 84 cards has far too many legal 40-card combinations to check exhaustively. The builder searches in four steps.

### Choosing colors and splashes

The builder lists sensible color configurations: mono-color decks, two-color pairs, pairs splashing a third color (up to three splash cards), and three-color decks when the pool has fixing. It tests land counts from 15 to 18 (kept to counts played in at least 2% of real games) and keeps creature counts within the middle 96% of real decks so it avoids untested extremes.

### Picking cards and the land count

For each promising color configuration and land count, a fast optimizer generates strong starting 40-card lists using the additive parts of the model (card values, curve, creatures, and splash counts). The builder then scores the top candidates with the **full model** — mana simulation included — and polishes them with local search: 1-for-1 swaps, ±1 land changes, basic-land splits, nonbasic swaps, and occasional 2-for-2 swaps until no move improves the score.

### Castability and the mana simulation

Every candidate deck is tested by a Monte Carlo **mana simulator** that deals thousands of random opening hands and draws through the early turns using a keep/mulligan rule calibrated to real 17Lands play. Bo1 models Arena's opening-hand smoother, which favors hands near the deck's average land count; Bo3 uses plain shuffles.

The simulator measures five deck-wide metrics (mana screw, flood, color screw, mana spent on turns 1–7, and mulligan rate) plus **per-card castability**: how often you can cast each spell on time in *this* deck. When castability is active, each spell's value scales down by its on-time castability, and the uncastable share adds a **dead cards** penalty.

**Worked example (SOS):** **Colorstorm Stallion** is a 3-mana Blue-Red rare worth about **+3.5 percentage points** in SOS Bo1 when castable on curve. In a Blue-Red deck with plenty of sources, it is castable nearly every game and earns its full value. Try to splash it in a White-Black deck with only two Blue and two Red sources, and its castability drops sharply — the Deck builder flags cards under 80% castability with a warning chip, and the model's value for it shrinks with that castability, so without real fixing a splash like this rarely pays off.

### Deck families: several good decks, not one

Showing one "best" list hides how often two different color pairs are nearly tied. The builder searches under the full-data model *and* all 16 bootstrap draws, polishes top alternative color pairs under every draw, and groups similar builds into **deck families** (builds sharing main colors and differing by only a few spells merge together).

The app shows up to **5 families** the data cannot cleanly separate — #1, plus any family winning at least one draw, sitting within 1 percentage point of #1, or having an 80% gap interval reaching zero. If one build dominates, you get one tab. Cards appearing in 90%+ of a family's refits are **core**; the rest are marked **flex** with the alternatives the refits chose instead.

---

## 5. What the app does not claim

Several panels show **observed player behavior**, not estimates of what wins games.

- **Opening-hand keep and mulligan rates (Report tab):** From replay data, the Report tab lists nonland cards (at least 200 opening hands) most often kept and most often mulliganed in the initial seven-card hand, with 95% intervals — with no win rates and no labels like "mulligan-saver" or "trap," since keeping depends on all seven cards. **Worked example (SOS):** **Potioner's Trove** was kept in **94.5%** of SOS Bo1 opening hands (364 hands, third highest among nonlands) despite a **−2.2 point** model value, because a 3-mana artifact that taps for any color makes a hand *feel* keepable without winning more games. Conversely, **Practiced Offense** is worth **+2.7 points** in SOS Bo1 yet had the highest mulligan rate in SOS Bo3 (**37.7%** across 228 hands).
- **Bo3 sideboarding (Deck search):** Swaps are ranked by how often strong players (60%+ win rate) make them, not by post-board win rate, which is confounded by game-1 results and game-3 selection after 1–1 splits. Post-board win rates appear only with game count and a 95% interval.
- **Rebuilds (Deck search):** Rebuilds compare the model score before and after rebuilding rather than before-and-after win rates, since runs picked for a 0–2 start naturally rebound by chance.
- **The `rarely played` note (Deck builder):** Nonland cards opened in at least 50 in-color Sealed pools and played in under 15% of them get a `rarely played` marker and a plain count — for **The Ten Rings** in **MSH**: *"Played in 8% of the 505 Sealed pools that opened it in its colors."* It never calls a card a trap or lowers its value; on real Bo1 hold-out games, decks holding rarely played cards won about **2.3 points more** than predicted.

---

## 6. How new ideas are tested before they change anything

Many appealing ideas add noise rather than accuracy. Any change that alters card values, win-rate predictions, or builder choices must pass a strict **shipping rule**:

1. **Rule written first:** The method and pass/fail bar are written and committed *before* any test numbers are computed, so criteria cannot move after peeking.
2. **Hold-out confirmation:** Each set trains on earlier events and is scored on the latest 25% of Sealed events it never saw, split into an earlier half (Half A) and a later half (Half B) and pooled across sets. A change ships only if it improves predictions across sets, confirms in both halves, and does not hurt the other format.

Recent tests and what they mean for players:

| Test | Outcome | What it means for a player |
| --- | --- | --- |
| **Cold-start pick prior** (`< 40,000` Draft games) | **Shipped** (better in Bo1, not worse in Bo3) | Early in a new set, draft picks 1–5 improve Bo1 Sealed card values; mature sets are unchanged. |
| **Pick-file provisional model** (no game data yet) | **Passed in Bo1** (neither in Bo3; coming in 0.1.10) | New sets can get a rough, usable model from Premier Draft pick files before game files arrive. |
| **Play-rate prior** (`play_prior`) | **Failed** (neither in Bo1 or Bo3) | Penalizing rarely played cards did not improve predictions, so they keep game-based values plus a factual `rarely played` note. |
| **Rank bias from matchmaking** (diagnostic) | **Real, but small** (~0.13 pp typical shift) | High-rank drafters face tougher opponents at the same win-rate tier, slightly understating their favorite cards, but too slightly to move most picks. |
| **Platinum+ Draft stage** | **Worse** (worse in Bo1, neither in Bo3) | Dropping lower-rank Draft games loses roughly half the data and hurts accuracy more than filtering helps. |
| **Rank-corrected Draft stage** | **Inconclusive, then failed on new sets** | Adjusting Draft for Arena rank looked promising on five sets, failed to repeat on five fresh sets, and was not shipped. |

Other tested ideas left out include per-archetype creature windows (failed on held-out decks), pre-game Bo3 opponent-color adjustments (no reliable pre-game gain), and pilot-skill shrinkage (worse in every set).

---

## 7. New sets: the provisional pick-file model (coming in 0.1.10)

When a new set releases, 17Lands often publishes Premier Draft **pick files** days before Sealed **game files**. Through 0.1.9, `sealed_lab` had to wait for a game file before calculating a set.

Coming in **0.1.10**, `sealed_lab` will be able to build a **provisional model** from Premier Draft pick files whenever a set has no game files yet. It rebuilds each run's main deck and win–loss record from the pick file, fits a Draft-stage model, scales those card values to Sealed using the average transfer from recent sets, and borrows deck-shape and baseline terms from recent sets.

Tested on the first 12 days of five sets, this clearly beats having no card values in Bo1 Sealed (card-value correlation 0.87–0.95 with the full model). Bo3 uses the same card values; there the test leaned the same way but did not confirm, so treat provisional Bo3 numbers with extra caution. Two more limits:

- **Rougher values and decks:** Without Sealed games or per-game detail (play/draw, mulligans, exact basics), provisional builds trail a full model by roughly **1 to 5.5 percentage points** by the full model's judgement.
- **Win rates read high:** Borrowing another set's baseline caused provisional win rates to read up to about **4.5 percentage points too high**. That shifts the headline number up, though it does not change which deck in your pool ranks ahead of another.

Every screen will label provisional models as **provisional (from pick data)** with approximate win rates, and replace them automatically once real game files arrive.
