# How Limited Lab works

When you paste a Sealed pool into Limited Lab and click **Build best decks**, the app shows up to five decks with estimated win rates, scores from 0 to 100, and per-card values. Sections 1 to 7 cover Sealed; section 8 covers Draft. This page explains in plain language where those numbers come from, how the builder picks cards and lands, what the app refuses to claim, and how every model change is tested before it ships.

No statistics background is needed. Any technical term is explained in one line.

---

## 1. Where the data comes from

Everything Limited Lab learns about a set starts from the public datasets published by [17Lands](https://www.17lands.com/public_datasets), recorded by MTG Arena players using the 17Lands tracker. Card costs, types, and mana symbols come from [Scryfall](https://scryfall.com).

17Lands publishes three kinds of files per set:

- **Game files** record Draft (Premier Draft, Traditional Draft) and Sealed (Best-of-1 Sealed, Best-of-3 Traditional Sealed) games: each deck, sideboard, play or draw, mulligans, the pilot's 17Lands win-rate tier, opponent colors, and who won.
- **Pick files** record draft picks from Premier and Traditional Draft: each pack, the card taken, whether it made the main deck, and the run's record.
- **Replay files** record turn-by-turn detail for a subset of games, including the first seven-card opening hand shown before any mulligan decision and what lands and spells were played each turn. Not every set has replay files on 17Lands: FRA and ECL have none, and TRK has them for drafts only.

Two kinds of Sealed games are kept out of every model:

- **Themed Sealed events.** Some Best-of-1 Sealed events used themed packs or pools (SOS, TDM and ECL had one). How a pool is built changes what a card does, so these games are used nowhere, and those sets have no Best-of-1 Sealed model.
- **Arena Direct and Qualifier Play-In Sealed.** Stronger players enter these events. Adding their games to the Best-of-1 model did not improve its predictions, so they stay out of it. In sets with at least 20,000 of these Best-of-1 games they get **a model of their own**, which predicted held-out games of these events better than the Best-of-1 Sealed model in both sets that have enough (TRK and FRA). Cards are worth about the same there, but good and bad ones are further apart, and Arena deals opening hands as in Premier Draft. **Its decks were not shown to win more:** on 240 real pools they came out 0.7 points of win rate ahead, with a 95% range from −0.3 to +1.6 (FRA +1.5, TRK −0.2); the games are too few to tell. The Deck Builder offers it as **Event: Arena Direct / Qualifier**; Deck Search and Format Discovery show these events separately.

Three terms have fixed meanings in the app:

- **Pool:** all the cards you opened in your Sealed packs (excluding unlimited basic lands).
- **Deck:** one 40-card main-deck build registered for a game. Rebuilding mid-event changes your deck while your pool stays the same.
- **Run:** one complete Arena event (such as 5–3 in Bo1 Sealed or 2–1 in Bo3 Sealed). In Bo3, a run's main deck is its registered game-1 deck, not the sideboarded builds from games 2 and 3.

---

## 2. How games become card values

Most stats sites headline raw win rates, such as game-in-hand win rate. Limited Lab does **not** use raw win rates to value cards. Raw win rates mix three things together: how good the card is, how strong the *rest* of the deck is, and how skilled the players running it are. A filler common in the best color pair often posts a higher raw win rate than a bomb stuck in a weak color pair.

Instead, Limited Lab estimates how much adding one copy of a card changes a deck's chance of winning a game, **holding the rest of the deck and the pilot fixed**.

### Why a card's value depends on the deck it is in

Cards do not win games alone; the shape of your 40 cards matters too. Alongside individual cards, the model measures:

- **Lands:** land count and how far it sits from 17.
- **Creatures and mana curve:** creature and non-creature counts, spell counts from mana value 1 or less through 6+, and average spell cost.
- **Colors and splashes:** main colors, splash cards, and splash mana symbols.
- **Mana consistency:** simulated screw, flood, color screw, mulligans, and uncastable cards.

Because these deck-shape terms are fitted alongside the cards, a cheap two-drop creature helps both through its own value and by smoothing your curve, while a fourth six-drop pays a curve penalty even if it looks strong alone.

**Deck themes (drafted decks only).** Some cards count on others: "Artifact creatures you control get +1/+1" is worth little beside three artifact creatures and a lot beside twelve. Trying every pair of cards never found anything reliable, because there are tens of thousands of pairs. So the app reads the card texts instead: which card names a kind of card (a creature type, artifacts, noncreature spells, cards that gain life...), and which cards of the set are of that kind. That leaves 30 to 65 links per set, each with one number: how much the card's worth changes for every 5 more cards of its kind. The numbers share a common average, and a card with few games stays close to it. The deck's usual count is the zero point, so a theme card's own value keeps its meaning: its worth in the usual deck that plays it.

The rule of the test was written before any win rate was read. Draft passed on every line. Sealed did not (its later half was not above zero on its own), so Sealed decks are valued without it. In a set's calculation the term must also pass that set's own hold-out, like every other part of the model; the text under the **Theme cards** list says whether it does.

### Pilot skill and learning in stages

Strong players win more with almost any deck. To avoid confusing "good players play this card" with "this card wins games," the model adjusts every game for the pilot's overall 17Lands win-rate tier, play or draw, both players' mulligans, opponent colors, and when in the format the game was played.

Sealed also has far fewer 17Lands games than Draft, and Bo3 Sealed has fewer still. Learning Bo3 from scratch would leave most rares noisy. So Limited Lab learns in three stages, each starting from the one before it:

1. **Draft** goes first, using the largest game volume to set baseline card values. (For sets with fewer than 40,000 Draft games, early draft picks 1–5 give the Draft stage a starting hint.)
2. **Best-of-1 Sealed** starts from the Draft values (scaled to how well Draft translates to Sealed in that set) and adjusts wherever Sealed games show a real difference.
3. **Best-of-3 Sealed** starts from Best-of-1 Sealed and adjusts again where Bo3 data is strong enough.

Cards with fewer than 2,000 card-games of exposure in the target format lean heavily on the earlier stage and carry a yellow **low data** badge.

---

## 3. How uncertain the numbers are

Even tens of thousands of games leave estimation noise: a slightly different sample of runs would nudge every card value and flip close choices.

To measure that uncertainty, Limited Lab refits the Sealed stages **16 extra times** on resampled versions of the set's Sealed runs (whole runs drawn with replacement, while the Draft starting point is varied within its own uncertainty). These are called **bootstrap refits**, or **draws** in the app. Each draw is one plausible version of the model given the data.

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

Every candidate deck is tested by a Monte Carlo **mana simulator** that deals thousands of random opening hands, mulligans the ones with fewer than two or more than five lands, and plays through the first seven turns.

Arena's Best-of-1 queues do not shuffle plainly: they favor opening hands near the deck's average land count. The simulator in use does not copy that, so in Bo1 its screw, flood and mulligan levels read a little high. Compare decks with each other rather than reading the levels as forecasts. A second version of the simulator does copy it, along with players' real keep decisions, both measured from 17Lands replays. Every full calculation tests that version, and it is used only if it predicts held-out games better. So far it has not in any set. (**Sample hand…** does deal with Arena's smoother.)

The simulator measures five deck-wide metrics (mana screw, flood, color screw, mana spent on turns 1–7, and mulligan rate) plus **per-card castability**: how often you can cast each spell on time in *this* deck. When castability is active, each spell's value scales down by its on-time castability, and the uncastable share adds a **dead cards** penalty.

**How the cards fit together (drafted decks only).** Themes come from card texts. This part comes from what players do. For every card, the app looks at the players who had it in their pool and could cast it, and learns which other cards of the deck go with it being played and which with it being left out, beyond how often it is played in those colors. Each event counts once. A deck's fit is how welcome its cards are in each other's company, compared with the company they usually have.

Players' habits alone do not decide anything: **the games decide how much they count**, with one number per set. On top of it, some cards are worth more in a fast deck and others in a slow one; that is measured from the games too. What the themes and the fit both measure is counted once.

Every step had its rule written first. Of two drafted decks with the same card values, the one whose cards fit better won more, in the five newest sets and in six older ones. Better players might simply build better fitting decks, so the same was asked of the cards drawn in a game, where only the shuffler decides: the fit held in full, deck speed to 57%, and that is what the app counts. At last the builder itself was tested: with 600 real drafted pools of the five newest sets, built from half of the events and judged by the other half, its decks were **0.49 points of win rate** better (95% range 0.40 to 0.59), in all five sets, with 2.5 cards changed per deck. Counting each part only as much as the most careful reading allows, it is still 0.25. That is small, about one game in 200, and it is the model's estimate: nobody has played those decks.

**Sealed did not pass**: it points the same way, but there are 8 to 10 times fewer games and the test could not tell it from luck. Sealed decks are valued without it. The Deck Builder shows the players' side of it there as information.

**Worked example (SOS):** **Colorstorm Stallion** is a 3-mana Blue-Red rare worth about **+3.5 percentage points** in SOS Bo1 when castable on curve. In a Blue-Red deck with plenty of sources, it is castable nearly every game and earns its full value. Try to splash it in a White-Black deck with only two Blue and two Red sources, and its castability drops sharply — the Deck builder flags cards under 80% castability with a warning chip, and the model's value for it shrinks with that castability, so without real fixing a splash like this rarely pays off.

### Little-known cards count for less (Sealed)

A card with few games has a wide range around its value. Looking for the best of thousands of builds means looking for the highest values, and among little-known cards the highest ones are often just lucky. So in Sealed the builder compares decks with every **nonland card at the low end of its 95% range** (value minus `1.96 × SE`), the same idea as Live pick's order in a close call. A card known from many games loses almost nothing; a common that has been out for weeks and still has few games has to be clearly better than its replacement to get in. Lands are not touched.

**Only the comparison changes.** The value on each card and the win rates stay the plain estimates. So deck #2 can show a slightly higher win rate than deck #1; a line above the tabs then says that it leans more on cards with few games. The order of the tabs, `P(best)`, the gap to #1, suggested swaps (a swap that is no better at the low end is not suggested), the efficiency line, the score and Pool trainer all follow the same comparison.

**How it was tested.** The rule was written before any result. For 600 real Sealed pools of the five newest sets, the builder made its decks from half of the games, and the other half judged the cards that changed. Counting low won by **+0.89 points of game win rate per deck** (95%: +0.48 to +1.29), and was better in all five sets. Two milder versions (half that caution; leaving little-known commons and uncommons out) won too, by less. Little-known commons and uncommons went from 1.0 per deck to 0.4. With all of a set's games the values are better known, so the gain in the app is probably smaller. Players' own decks agree: at the same estimate, decks with more uncertain cards win less. Drafted decks have not been tested and are compared by the plain estimates, as are sets built from draft pick files.

### Cards left out of decks that do not suit them

A card has one value, measured mostly in the decks that play it. *Cloak and Phaser* costs 1 less for every different land you control; nearly three of four games in which it was drawn came from decks with 7 or more, so its value said
little about a deck with two basic lands. The builder suggested it there all the same.

**The limit.** From [When to play it](#5-what-the-app-does-not-claim), for every card whose text counts on something: if at least two of three players leave it out of the decks with the least of it, and at least three of four
play it with the most, the card gets a minimum, the number from which most of them play it. No suggested deck or swap holds a card below its minimum, in Sealed or in Draft. A locked card is exempt. Card values do not change.

A text that names a few cards is counted by exactly those: *Dragonstorm Forecaster* finds *Dragonstorm Globe* or *Boulderborn Dragon* and needs 2 of them, however many other Dragons there are; *H.M.S. Bounty* finds a Whale and needs 1.

**When the win rates disagree.** What players do is not proof. *Class-F Shuttlecraft* is left out of decks with few different lands and wins more in decks with many, but so do all the other cards of those decks: against them it is level at
every number of lands. So a limit is dropped when a card's own games say, with at least 90% certainty, that below its minimum it does better than the three weakest cards of the deck. With few games to go by the limit stays. In a test
with half of the events deciding and the other half judging, a card's own win rates did tell something about its limit.

**The less clear the reason, the more proof.** The text of *Class-F Shuttlecraft* does not count lands; the app only concludes that a card making mana of any color likes them. For such a conclusion, for a kind of card without a reason in the
text, and for specific partner cards found from the decks alone, there is a limit only when the card's own games say, with at least 90% certainty and starting from doubt, that below the minimum it is worse than the three weakest cards of the
deck. *Final Frontier* (6 different lands) and *Support Mission* (3 Doctors) pass; *Class-F Shuttlecraft* does not and has no limit. In a test on 12 sets, limits proven by one half of the events were 1.7 points worse in the other half too
(95% range 1.2 to 2.2).

**How it was tested.** The rule was written before any win rate was seen. In the five newest sets (58 cards with a minimum), such a card drawn in a deck below its minimum did **1.89 points of win rate worse** than the three weakest
other cards of the same deck (95% range 1.49 to 2.24), the kind of card that takes its place. From the minimum on it did 1.74 points better than those. Seven other sets gave the same picture (1.24 worse, 1.99 better). *Cloak and Phaser* alone has too few
games in unsuitable decks to tell; its minimum rests on what players do and on the other cards. By the builder's own values the new decks look up to 3 points weaker: that is the part of the value those cards do not have there.

### Deck families: several good decks, not one

Showing one "best" list hides how often two different color pairs are nearly tied. The builder searches under the full-data model *and* all 16 bootstrap draws, polishes top alternative color pairs under every draw, and groups similar builds into **deck families** (builds sharing main colors and differing by only a few spells merge together).

The app shows up to **5 families** the data cannot cleanly separate — #1, plus any family winning at least one draw, sitting within 1 percentage point of #1, or having an 80% gap interval reaching zero. If one build dominates, you get one tab. Cards appearing in 90%+ of a family's refits are **core**; the rest are marked **flex** with the alternatives the refits chose instead.

### What the score compares with

The game win rate is the estimate; the **score** (0–100) only says where it stands. It is the average of two shares:

1. **Players' decks:** how many of the decks 17Lands players registered in this set and format it beats (measured on 1,200 of them).
2. **The best decks of other pools:** how many of the best decks the app builds from 60 real pools of the set it beats.

The first share alone said too little. The builder looks for the best of thousands of builds, so the best deck of an ordinary pool already beats about 95% of players' decks, and good and great decks all
showed 90 or more. The second share compares like with like. In Sealed both shares count every nonland card at the low end of its range, as the builder does: of two decks with the same win rate, the one that leans less on little-known cards has the better score, and deck #1 always has the best score of its pool. In Draft the plain win rates are compared.

**Card quality** ranks the average value of the deck's nonland cards the same way. It is a part of the win rate already, so it is shown beside the score and not added to it a second time.

The best decks of other pools are worked out once per model, when a set is calculated; ready-made sets bring them along. For a set calculated before version 1.6.0 they are worked out again in the background, once, after the first drafted deck you build (about 5 minutes).

---

## 5. What the app does not claim

Several panels show **observed player behavior**, not estimates of what wins games.

- **Fast or slow deck (Deck Builder):** every card gets a number for how much longer or shorter a game lasts with one more copy of it, from all Sealed and Draft games of the set, with the queue and who started taken out; a deck's sum says how fast it is. *Fast*, *medium-speed* and *slow* are the thirds of the format's games. What playing first is worth is measured on first games, where the starter is drawn by lot, as a straight line of the deck's speed; it is shown only when it is known to within about 6 points. Both are checked on events that did not make the card numbers. In the five newest sets, the slowest third of decks played about 1 turn longer than the fastest third, and playing first was worth 3 to 5 points more to the fast ones in Draft. The deck list explains only 2 to 6% of the length of a single game. The line itself changes nothing; that some cards are better in a fast or a slow deck is part of a drafted deck's estimate (section 2). The idea comes from [MTG-Win-Pred](https://github.com/Pyroraptor/MTG-Win-Pred).
- **How the cards fit together (Deck Builder):** *played by 71% (usually 53%)* means: of the players with this card in their pool, a deck in these colors usually plays it 53% of the time, and the other cards of your deck raise that to 71%. It is an estimate of what players do, not of what wins. *Nearest real decks* are those sharing most different spells with yours, one per event; the record is the whole event's.
- **When to play it (Format Discovery):** For every card, the decks that played it are compared with the decks that had it in their colors and left it in the sideboard: kinds of cards, keywords, mana values, number and kinds of land. Colors, Draft or Sealed, and the value of the other cards are held fixed. A reason must be found in one half of the events and again in the other. The card's text then says what kind of reason it is. Only two kinds are shown: the text counts on it (*Artifact creatures you control get +1/+0*), or the deck already has enough cards like it. The test's rule was written first and decided on seven sets nobody had looked at: 80% of the reasons repeated, no card got one by chance (0 of 1,080), and a card gained 0.55 points of win rate when drawn (95% range about 0.4 to 0.7) for every typical step toward its reason, more than the set's other cards did, in all seven sets. Two kinds are left out: cards that only share a type with the deck did not clearly win more, and reasons the text does not explain are often side effects (the strongest are under *To check*, with what the wins say). **Specific cards** are found without any text: a single other card whose presence makes players play this one by at least 15 points more, in both halves of the events and on top of the reasons already found. No card value or score uses it; the Deck Builder takes from it [which cards it leaves out of a deck](#cards-left-out-of-decks-that-do-not-suit-them).
- **Theme cards (Format Discovery):** the same measure as the deck themes above, from all Draft and Sealed games of the set, for reading. The bold ones are more than luck for that card alone; the others lean on the common average.
- **Ask (Format Discovery):** the question is read by a fixed grammar on your computer (`ask.py`) and counted from the set's games (`ask_data.py`).
  Win rates are plain shares of games won. The 95% range counts the games of one event as belonging together, so it is wider than games alone would give. Shares and
  averages of decks count each event once, with the deck it played most. *At equal player skill* takes from every game what players of the same 17Lands win rate and
  number of games win on average, on the play or on the draw. In a list of best cards, a card with few games is placed nearer to the average.
- **Cards by color pair, Sealed vs Draft and Pair specialists (Format Discovery):** These pages show how a card's games went, with player skill, play or draw and mulligans taken out. Cards with few games are pulled toward zero. The **Certainty** column allows for hundreds of cards being compared at once, and only 95% or more is marked **clear**. No model or builder uses them: a card has one value per format, not one per color pair, because values per color pair have not improved held-out predictions in any set calculated so far.
- **Format Discovery's meta map, archetype profiles, card relations and weekly trends:** described in [format_discovery/METHODS.md](format_discovery/METHODS.md). They describe 17Lands games and are not used by the model, the builder or the pick advice (Live pick uses only the plain win rates by color pair). Matchups between archetypes are not shown: 17Lands records only the colors an opponent showed, which depends on how long the game lasted.
- **Pool luck (Report tab, Sealed, information only):** Measures how much opening a stronger Sealed pool affects win rate, without touching card values, the Deck Builder or Live pick. Events are split into five folds; card points for each fold are fitted strictly on the other four folds (never on a pool's own games, and separate from the app's full-data card values). Each pool's strength is the sum of its best 23 nonland cards in its best three colors (lands excluded, colorless spells counted, multiple copies counted up to 23). Pools with at least 70 cards are split into five equal fifths from weakest to strongest, and the best-minus-worst fifth difference is adjusted for player skill with a 95% range clustered by event. Shown only when the format has at least 2,000 Sealed events (excluding Arena Direct / Qualifier and themed Sealed); when the 95% range crosses zero, the section states there is no clear difference. When at least 1,000 events come from players with 100 or more games, one comparison line reports the best-minus-worst fifth gap across those players, noting that a player's skill level includes those same games so the skill figure is probably a little too big.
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
| **Pick-file provisional model** (no game data yet) | **Passed in Bo1** (not confirmed in Bo3; shipped in 0.1.10) | New sets can get a rough, usable model from Premier Draft pick files before game files arrive. |
| **Play-rate prior** (`play_prior`) | **Failed** (neither in Bo1 or Bo3) | Penalizing rarely played cards did not improve predictions, so they keep game-based values plus a factual `rarely played` note. |
| **Rank bias from matchmaking** (diagnostic) | **Real, but small** (~0.13 pp typical shift) | High-rank drafters face tougher opponents at the same win-rate tier, slightly understating their favorite cards, but too slightly to move most picks. |
| **Platinum+ Draft stage** | **Worse** (worse in Bo1, neither in Bo3) | Dropping lower-rank Draft games loses roughly half the data and hurts accuracy more than filtering helps. |
| **Rank-corrected Draft stage** | **Inconclusive, then failed on new sets** | Adjusting Draft for Arena rank looked promising on five sets, failed to repeat on five fresh sets, and was not shipped. |
| **Deck themes** (cards whose text counts on a kind of card) | **Draft: pass on every line. Sealed: not confirmed** | +0.7 points of win rate per 5 more cards of the kind on average, in 1.8 million games of five sets. Used for drafted decks where the set's own hold-out agrees; shown as information (**Theme cards**) for all. |
| **When to play a card** (from played and benched decks) | **Passed** (better in all seven sets) | +0.55 points of win rate when drawn for every typical step toward what the card goes with. Shown as **When to play it**; card values do not use it. |
| **Cards left out of decks that do not suit them** (Deck Builder) | **Passed** (in all five sets) | Below the number most players ask for, such cards did 1.9 points worse when drawn than the three weakest cards of the same deck. The builder no longer suggests them there. |
| **Cards that belong together** (found from the decks alone) | **Passed** (12 sets) | 215 cards have such partners, none by chance (0 of 2,078). They gain 1.0 point more when drawn in decks with a partner. Shown as **Specific cards** in When to play it; they limit the Deck Builder only where the win rates prove it. |
| **Close call: safest score first** (Live pick) | **Passed** (better in all five sets) | When the first cards are too close to separate, the one with the highest low end of its range comes first (section 8). |
| **Win rate in your colors** (Live pick, once they are clear) | **Passed** (better in five of six sets) | +0.36 points of win rate per draft over the score; cards that fit your two colors are ordered by their win rate in that pair (section 8). |
| **Win rate by color pair in the Deck Builder** | **Inconclusive** (drafted and Sealed pools) | No reliable gain, so the builder keeps one value per card. |
| **Little-known cards at the low end** (Deck Builder, Sealed) | **Passed** (better in all five sets) | +0.89 points of win rate per deck; commons and uncommons with few games rarely get in on luck (section 4). |

Other tested ideas left out include per-archetype creature windows (failed on held-out decks), pre-game Bo3 opponent-color adjustments (no reliable pre-game gain), and pilot-skill shrinkage (worse in every set).

---

## 7. New sets: the provisional pick-file model

When a new set releases, 17Lands often publishes Premier Draft **pick files** days before Sealed **game files**. Since 0.1.10, Limited Lab can build a **provisional model** from Premier Draft pick files whenever a set has no game files yet. It rebuilds each run's main deck and win–loss record from the pick file, fits a Draft-stage model, scales those card values to Sealed using the average transfer from recent sets, and borrows deck-shape and baseline terms from recent sets.

Tested on the first 12 days of five sets, this clearly beats having no card values in Bo1 Sealed (card-value correlation 0.87–0.95 with the full model). Bo3 uses the same card values; there the test leaned the same way but did not confirm, so treat provisional Bo3 numbers with extra caution. Two more limits:

- **Rougher values and decks:** Without Sealed games or per-game detail (play/draw, mulligans, exact basics), provisional builds trail a full model by roughly **1 to 5.5 percentage points** by the full model's judgement.
- **Win rates read high:** Borrowing another set's baseline caused provisional win rates to read up to about **4.5 percentage points too high**. That shifts the headline number up, though it does not change which deck in your pool ranks ahead of another.

Every screen labels provisional models as **provisional (from pick data)** with approximate win rates, and replaces them automatically once real game files arrive.

---

## 8. Draft: what changes, how it is tested, and what the Draft Assistant is

Sections 1 to 7 describe Sealed. Draft reuses the same ideas (card values that hold the rest of the deck and the pilot fixed, a mana simulator, a builder that searches deck families), but three things differ: where the pool comes from, which games the models learn from, and how much the app is willing to claim.

### What changes between Sealed and Draft

| | Sealed | Draft |
| --- | --- | --- |
| **Pool** | The six packs you opened | The cards you picked (basic lands excluded, as in Sealed) |
| **Bo1 model** | Arena Sealed games | Premier Draft games (`dbo1`) |
| **Bo3 model** | Traditional Sealed games | Traditional Draft games (`dbo3`) |
| **Sample hands** | Bo1 with Arena's smoother, Bo3 a plain shuffle | The same: `dbo1` as Bo1, `dbo3` as Bo3 |
| **Deck themes** (section 2) | Not used | Used where the set's own hold-out agrees |
| **How the cards fit together** (section 2) | Shown, not counted | Counted in sets with 10,000 draft events or more |

- A draft number is never comparable with a Sealed number. They come from different models and different players.
- Draft models leave out some optional parts used for Sealed (matchup and archetype-conditional terms, for example), and sideboard and play/draw advice is not offered for Draft.

### How you turn the draft models on

The ready-made sets come with their draft models, and an update keeps them. For a set you add yourself they are **optional and off by default**: in the **Sets** tab, tick **Also build draft models** for a set, then click **Update** in its row (or **More > Calculate again**).

- **Off:** Draft mode in the Deck builder still works. It says so, and scores your draft pool with the Sealed model of the same Bo1 or Bo3 queue.
- **On:** an update also fits the two draft models, and the Deck builder then offers **Draft (Bo1)** and **Draft (Bo3)**. Calculation takes about 18% longer (22 minutes against 26 minutes in total over five sets). Sealed results do not change: the test checked that every Sealed result was identical with the switch on and off in all five sets.
- **A set with pick data only** (section 7) cannot use it: the box is greyed out, because draft models need game data.

### How the draft models are fitted

Each draft model is fitted on the games of its own event type, with the same ingredients as Sealed: card values, deck shape, pilot skill, 16 bootstrap draws and a mana simulator. Traditional Draft learns in two stages, starting from the Premier Draft values, just as Bo3 Sealed starts from Bo1 Sealed.

### How the draft models were tested

The rule was written before any number was computed, as in section 6. The question: does a deck built with the draft model beat the deck built with the Sealed model, when both are judged on draft games?

The test used five sets (FRA, HOB, MSH, SOS and TMT, the newest with game data at the time) and 200 held-out draft pools. Each pool was searched twice, once per half of the draft events, and each deck was scored by the **other** half's model, so a model cannot flatter its own pick. There were two bars, then two guardrails.

| Check | What it asked | Result |
| --- | --- | --- |
| **Primary bar** | Do draft-built decks win more than Sealed-built decks, pooled? | **+0.12 points** [+0.01, +0.22]: **pass**, narrowly |
| **No format harmed** | Is either format clearly worse? | **Pass** in both formats |
| **Deviation cost** | Does swapping away from the model's cards cost about what the model says? | **Pass** (details below) |
| **Sealed unchanged** | Are Sealed results identical with the switch on? | **Pass** in all five sets |

The gain is not the same in the two formats:

| Format | Gain over the Sealed-built deck [95% interval] |
| --- | --- |
| Premier Draft (`dbo1`) | +0.02 points [−0.12, +0.15] (about zero) |
| Traditional Draft (`dbo3`) | **+0.22 points** [+0.06, +0.39] |

In plain terms:

- **The gain is small.** In Traditional Draft it is about a fifth of a percentage point of game win rate. In Premier Draft it is about nothing.
- **The decks do differ.** The draft-built and Sealed-built decks differed in 96% of pools, with about the same creature and land counts (13.3 and 13.4 creatures; 16.5 lands in both).
- **It repeats an earlier test.** A first test on different pools gave +0.14 overall (Traditional +0.26, Premier +0.02) but was blocked by the deviation-cost check, which had too few events to be precise. The second test used about six times more events, and both formats cleared the bar.
- **Traditional Draft passed the deviation-cost check narrowly.** The measured slopes were −0.91 (Premier) and −0.77 (Traditional) against the model's expected −1. The bar was an interval upper end of −0.5 or lower; Traditional's was −0.53.

The verdict was **pass**, so the draft models shipped as an option. Since version 1.1.0 the ready-made sets include them, because only the draft models can use deck themes (section 2). That is still not a claim that they are much better than the Sealed model.

### New sets: the provisional pick-only model

The provisional model of section 7 fits card values from Premier Draft pick files, before any game file exists. Beyond what section 7 says:

- **It is tested for Bo1 only.** On the first 12 days of each of five sets it predicted held-out Sealed games better than having no card values at all in Bo1 (pooled gain +17.7e-4 in log loss per game, interval +4.95e-4 to +30.5e-4). In Bo3 the whole hold-out was above zero but the earlier half was not, so the test did not confirm it.
- **It is rougher than a normal model.** Its decks score 1 to 5.5 points lower than a normal model's decks, judged by the normal model, and none of its decks was identical to a normal model's.
- **Its win rates read high** by up to about 4.5 points, which is why screens label them as approximate.
- **One tested improvement was not shipped.** Using how often each card is played as an extra prior for pick-only sets did not help. The pooled gain over the shipped provisional model was −6.3e-4 in Bo1 [−16.2, +3.6] and −0.7e-4 in Bo3 [−7.5, +6.2], so neither passed.
- **Replacement is automatic.** When game files arrive, the next update replaces the provisional model completely.

### The Draft Assistant: what Live pick is, and what it is not

The **Draft Assistant** tab has two parts: **Live pick** and **Colors so far** beside it.

**Live pick** ranks the cards in your current pack. It reads Arena's log, or a pack you paste. It uses three things:

1. **Plain card value:** the same model value as elsewhere, in percentage points, with its 95% interval.
2. **Color fit with your picks so far:** read from the colored mana a card costs to cast (hybrid and Phyrexian costs included). A card is **on-color**, **partial / splash**, **off-color**, or **colorless / land** (a colorless spell or utility land, which fits any colors). Your colors are the two where your picks hold the most card value above a typical deck's weakest spell. Until your picks show two colors, a card is judged in the best color pair still open to you.
3. **Mana and curve help:** what a card usually does for the rest of a deck: fixing colors, casting spells on time, filling the curve. One fixed number per card and format. It is the average over up to 60 real decks with the card in their main colors: one copy is swapped for another spell of that deck (a land for a basic), and the help is the change of the whole-deck score beyond the two cards' own values. Cards seen in few decks are pulled toward 0. A card's own value does not include this help, so mana creatures used to rank too low.

**The Score** (the default order until your two colors are clear, below) gives each card one number: its value plus its mana and curve help, minus a color penalty. The penalty grows evenly over your first 14 picks, up to 4 points for an off-color card and 2 for a partial one. So early picks follow value, and later an off-color card comes first only when it is much better. (The older "color fit first, then value" order, the default before 0.2.13, left the box in 1.0: the default already puts on-color cards first unless an off-color card is much better.)

**How the color penalty was chosen.** The rule was written before any result. Fourteen versions were compared on 200 simulated drafts, and only the best one went on to 1,000 fresh drafts of the five newest sets. Each order made its own picks from the packs real drafters saw; the decks were built from the picks and scored by a model fitted on the other half of the data. The new order's decks were 0.18 points better on average than those of the old default [+0.12, +0.24], and better in four of the five sets (slightly worse in FRA, within chance). Limits: the other drafters do not react to the simulated picks, and the model scored the decks, not real games.

**How the mana and curve help was tested.** Again the rule came first. Four versions were compared on 200 simulated drafts, and the best one went on to 1,000 fresh drafts. Its decks were 0.63 points better on average than without the help [+0.56, +0.69], and better in all five sets. The model that scored the decks has the same structure as the one that made the help, so real games were checked too: in 1.1 million Premier Draft games, decks whose cards had more help won more than their card values alone explain, in all five sets. That check is about whole decks, not about following this order pick by pick.

**Once your colors are clear, the default order goes by win rate in your colors.** The score has one number per card, the same in every color pair, so it cannot see that a card does well in White-Black and poorly in Black-Red. From the 15th pick on, when your nonland picks hold at least 4 cards of each of your two colors and no other color has more than half as many as the weaker one, the cards that fit both colors come first, ordered by how often decks of exactly that pair won with the card in the opening hand or drawn (Premier and Traditional Draft; as if each card had 200 average games more). All other cards follow by score.

The rule was written before any result and tested on six sets never used for this question (TMT, ECL, TLA, EOE, FIN, TDM), with win rates from one half of the days and results from the other, both ways. What a card is really worth was read from the shuffler, as for close calls below: games of decks of that pair in which it was drawn against games in which it was not. Over the 15 or so picks per draft with clear colors, this order was 0.36 points better than the score [+0.16, +0.57] (97.5% interval), better in five of the six sets and in both halves. The gain is uneven: about 1 point in TMT and ECL, close to none in the other four. Adding only the card's lead in the pair to its score passed too, with a smaller gain (+0.14). The win rate over all decks did as well as the pair's own on these six sets (+0.36), and less well on the five newest, where the idea came from (+0.56 against +0.71). Limits: every compared card is taken to make the deck, only the first card was tested, and earlier picks were not. The same idea in the Deck Builder brought no reliable gain, for drafted or Sealed pools, so the builder does not use it.

**The win rates under the cards do not change the score.** Live pick also shows each card's plain win rate when drawn, over all decks and by deck colors. Every copy in the opening hand or drawn later counts once, as in 17Lands' "games in hand" win rate. The numbers come from 17Lands' public files (Premier Draft for Best of 1, Traditional Draft for Best of 3). The website counts more games, so its numbers differ a little. A plain win rate mixes the card with the decks and players that use it. The card value tries to separate them, and that is why the default order uses the value. You can also sort by win rate. That order ignores your colors, pulls cards with few games toward the average, and has not been tested.

**Will it come back? (picks 1 to 6, information only).** In a 14-card, 8-seat draft, a pack you see at picks 1 to 6 comes back 8 picks later (at picks 9 to 14). For each pick `k` from 1 to 6, the app counts from 17Lands Premier Draft pick files what share of packs holding a card at pick `k` still held it at pick `k + 8`, capped at 100%, and leaves it blank when the card was seen fewer than 200 times at that pick. Checked out of sample on the five sets (counted on the first 60% of drafts, checked on the last 40%), the numbers were off by about 1 percentage point on average. Because the chance depends strongly on which pick you are on, the Report's **Wheel %** (pick 9 / pick 1) is never reused for later picks. Nothing is shown at picks 7 and later, for packs that did not start with 14 cards, in Quick Draft (bots) or Pick-Two Draft, for pasted packs, or when a set has no pick data. It never changes the card order.

**Open colors in packs 2 and 3 (two-color nonland cards only, information only).** When cards of two colors came back more (or less) often than usual in earlier packs of the same draft, two-color spells of that pair come back more (or less) often later. For each pick `k` = 1 to 6 of earlier packs that was also seen 8 picks later, every single-copy card you did not take whose baseline come-back rate is known contributes `returned (1 or 0) - usual rate` to its two-color `gold[pair]` or one-color `mono[color]` sum (lands, colorless, and 3+ color cards are excluded). In pack 2 or 3, provided at least 4 of the 6 return pairs of the pack just before were seen, a two-color nonland card's odds shift by `lane = a * gold[pair] + b * (mono[c1] + mono[c2])` on the log-odds scale (fixed weights `a, b = 0.45, 0.14` in pack 2 and `0.40, 0.10` in pack 3, fitted on four sets and checked out of sample on the fifth for every set, beating the plain average in all five sets). When `lane >= 0.4` the card notes the pair as **open**; when `lane <= -0.4` as **taken**; hover text states the usual rate and notes that fewer or more drafters near you probably play those colors. Pack 1, lands, colorless, one-color, and three-color cards keep the plain average, and card order never changes.

**Close call and score uncertainty (only while the order is by Score).** On Live pick tiles, each card's Score (or plain Value) shows its `±` 95% half-width (`1.96 × SE` of the card's value only, not mana/curve help or color penalty), and the right panel shows the full `Score range` in Score order. There, each card is compared with the card that has the best score by `z = score difference / hypot(se1, se2)` using unrounded scores and model standard errors. When models fitted on separate halves of the games were compared on the five sets, they agreed on the better of the top two cards only 58% of the time when `z < 1` (close to a coin flip), against 85% otherwise. To keep low-data cards with wide ranges from diluting real close calls without inventing an arbitrary game-count cutoff, Live pick also checks, against the card shown first, `z_typ = |s1 - s2| / hypot(min(se1, typical_se), min(se2, typical_se))`, where `typical_se` is the median model standard error across all nonbasic valued cards in that set and format. Close cards with `z_typ < 1` are **firm close calls** (thin mark and close-call sentence); close cards with `z_typ >= 1` are **too few games to judge** (no mark, score line in the warning tone, named in the top line with their 95% score range — or flagging the first card itself when its own SE exceeds `typical_se` and capping it alone pushes `z >= 1`). A well-known card that was close only to a little-known one with the best score, and is clearly behind the card shown first, gets neither. These marks are information only.

**In a close call the safest score comes first.** A card with few games is pulled toward the average, so a weak card that hardly anybody plays can end up level with cards that are known well. In the Score order, the cards with `z < 1` against the highest score therefore trade places by the low end of their range, `score - 1.96 × SE`; every other card keeps its place and no score changes. The rule was written before any real result and tested on the five newest sets, with scores from one half of the days and results from the other, both ways. A card's real worth was read from the shuffler: games in which it was drawn against games in which it was not, with the same number of copies in the deck and of cards seen, so neither the player nor the rest of the deck can explain the difference. Over picks 1 to 8 of pack 1 this order was 0.46 points better than score alone [+0.34, +0.58] (sum of the eight picks, 97.5% interval), and better in all five sets and in both halves. With scores from the first half of a format and results from the second, the gain was 0.27 [+0.10, +0.43]. The cause was visible too: cards whose range is more than 1.5 times the usual one were worth 0.6 points less than their score. Limits: only the first card of the order was tested, only in pack 1, and a few cards carry much of the gain.

**Live pick is a guide, not a rule.** Apart from the first card in a close call and the order by win rate in your colors (above), nobody has shown in real games that following its order wins more, and it does not see your own curve or synergies: the help is an average over other people's decks. A lower-ranked card may be the right pick for your curve, your synergies or a deliberate color choice. The pick-by-pick review in My Events uses the same yardstick, so a pick it ranks below the top card is a difference from this ranking, not a proven mistake.

**Lands are ranked a little lower.** A nonbasic land's value is measured against the basic it replaces, while a spell's value is measured against the average played spell. A spell that makes your deck pushes out your weakest spell, so comparing the two raw ranks lands too high. Lands are therefore ranked lower, by half the median value of a deck's weakest spell (the full value is about −0.8 to −2.0 points in the five sets tested). In 750 simulated drafts, when this put a land first and the full adjustment did not, taking the land gave a deck 0.21 points better [+0.13, +0.29] on average. It was better in four of the five sets and worse in one, SOS. Ranking lands with no adjustment at all did not pass the test. The value shown does not change; hovering it shows the adjustment.

The rule was written first. The change could not lower agreement with real picks by more than 1 point in any set, and it had to cut the share of picks where the top suggestion is a land the player did not take. It passed:

- Agreement with the player's pick moved by at most 0.5 points either way, and stayed at about 42% to 51%.
- A land on top that the player did not take fell from about 5% of picks to about 0.5%.

Agreement with players is not proof of a better pick. It only shows the change does not pull Live pick away from what drafters do.

### Draft statistics: observed, not effects

The Report's Draft sections come from 17Lands pick files. They are **descriptive**: they count what drafters did. They do not claim any of it causes wins, and they never change a model or the builder.

| Column | What it counts |
| --- | --- |
| **ATA** | Average pick position of the card (average taken at) |
| **Taken when seen** (hover a card) | How often the card is taken when it is in the pack |
| **Wheel %** (sets with pick data only) | How often a card seen at a pack's first pick is still there when that pack comes back at pick 9 (first pick only) |
| **Drafted later / earlier than value** | The card's model value compared with the value its pick position would predict, within its rarity |

A card is flagged as drafted later or earlier than its value only when the gap is at least 1 point and has the same sign in two random halves of the data.

What the descriptive analysis found on the same five sets (Premier Draft pick files):

- **Better cards are picked earlier.** The rank correlation between value and pick position is −0.23 to −0.84 in every set and rarity, so drafters are broadly right.
- **41 robust "sleepers" and 98 robustly overdrafted cards** out of 1,207 eligible, with typical gaps of 1 to 3.5 points. Mythics, artifacts and expensive cards tend to be overrated by pick position. Gold cards, cheap spells and lands tend to be underrated.
- **The crowd learns slowly.** Early sleepers were picked only about 0.2 positions earlier later in the format.
- **Diamond+ panel:** it compares how often Diamond+ drafters take each card with Bronze to Gold drafters. The differences are real and stable (a card's odds of being taken typically differ by 20 to 30%). Diamond+ drafters take flashy rares and mythics about 1 to 1.3 picks later, take fewer 3-4 drop creatures and more nonbasic lands and fixing. But their preferences do **not** point at undervalued cards (correlation +0.04 with the model value left unexplained by overall pick rate), so the panel shows how people draft, not which cards win.
- **Card pairs:** no positive pair effect replicated in any set. The only two that did were negative. Pair effects exist but are too small and spread too thin to name single "combos", so the app makes no combo claims.

A "drafted later than its value" label is a hint that a card may be underpicked. It is **observed behavior**, not an estimate that picking it earlier would win more.
