# Getting started with Limited Lab

Limited Lab is a desktop app for Magic: The Gathering Arena **Limited** (Sealed and Draft). It learns from
[17Lands](https://www.17lands.com/public_datasets) public data so you can see what wins in a set, build strong decks from a pool,
get a second opinion while you draft, search real decks, and review your own events.

Not installed yet? Follow **Install** in [README.md](README.md) first. Every detail of every setting is in [GUIDE.md](GUIDE.md).

> The pictures below use the app's built-in example: an invented set called **TST** with colored placeholder cards and a sample
> folder path (`C:\Users\you\Documents\17lands`). With a real set you see real card names and card art.

---

## What's new lately

- **Format Explorer** (new tab) holds Deck Search and three new pages: **Cards by color pair**, **Sealed vs Draft** and **Pair
  specialists**.
- **Live pick** shows the pack as pictures, most recommended first, with each card's win rate overall and by color pair. Its new order
  weighs a card's value against your colors, and it shows the cards the other drafters took when a pack comes back to you.
- **My Events** finds the results of events that ended in an older Arena session, or that you finished on your phone.
- **Panels and table columns can be resized**, and the app remembers the sizes.

Coming from **sealed_lab**? Nothing is lost: your sets, models, data folder and settings carry over as they are. Every change is
listed in [CHANGELOG.md](CHANGELOG.md).

---

## Three words used throughout the app

- **Bo1 / Bo3:** *Best of 1* (one game per match, no sideboarding) and *Best of 3* / Traditional (matches of up to three games,
  with sideboarding between games).
- **Pool:** all the cards you can build your 40-card deck from (the 6 packs you opened in Sealed, or the cards you drafted in Draft).
- **Pick:** choosing one card from a pack during a draft. *Pick data* is 17Lands' record of what drafters took from each pack.

---

## The Sealed | Draft switch and the six tabs

At the top left of the window sits the **Sealed | Draft** switch. The app remembers your choice. It controls two tabs:

- **Report** switches between the Sealed sections and the Draft sections.
- **Deck Builder** switches between Sealed formats and Draft formats (a small badge next to its title shows which mode is active).

**Format Explorer**'s card chart starts on the mode you are in, and its **Format** box changes it. The other three tabs stay the same:
**Sets** covers both formats, **Draft Assistant** is always for drafts, and **My Events** shows both with its own filter.

| Tab | What it is for |
|---|---|
| **Sets** | Add a set or update it: one button downloads its 17Lands data and calculates its model. |
| **Report** | Plain-language breakdown of what wins in the set, plus a table of every card. Follows Sealed \| Draft. |
| **Deck Builder** | Paste or import a pool, get the best decks, edit them live, test opening hands, or practice in Pool trainer. Follows Sealed \| Draft. |
| **Draft Assistant** | While you draft: **Live pick** pack ranker, full set **Pick list**, and **Colors so far**. |
| **Format Explorer** | Four pages: **Cards by color pair**, **Deck Search**, **Sealed vs Draft** and **Pair specialists**. |
| **My Events** | Your own Sealed and Draft events from Arena's log, saved in a local journal, with a pick-by-pick draft review. |

**Tips**

- Hover over any number in the app to see what it means and how sure the app is.
- Drag the line with three small dots between two panels to resize them; double-click it to go back.
- Drag the border between two column names to resize a table's columns; double-click it to fit the text. Right-click the column
  names for **Reset column widths**.

---

## Your first 15 minutes

1. **Install** the app using the steps in [README.md](README.md) (`run_windows.bat` on Windows, `bash run_linux.sh` on Ubuntu).
2. **Check Ready-made sets first.** The newest sets ship already calculated and show **Ready** on the **Sets** tab.
   For those sets you have nothing to download or calculate — jump straight to **Report** or **Deck Builder**.
3. **Data folder.** When you do download a set yourself, the app stores 17Lands files in the data folder shown at the top of the
   **Sets** tab. Leave the default folder unless you want to store large files on another drive.
4. **Your first set.** On **Sets**, open **Show N more sets**, find the set and click **Add**. The app downloads it and calculates it
   by itself. Meanwhile you can keep using any set that is already ready.

---

## 1. Sets tab — get data and calculate models

**What it is for:** managing which sets are on your computer, downloading 17Lands files, and building models from them.

**Typical use:** click **Add** for a set that is not ready-made, or **Update** when a set has newer data. One click does everything.

**1.1 Pick a set.** Each set has one row with its name, its state in plain words and at most one action. Sets that 17Lands publishes but
you do not have yet are under **Show N more sets**, marked *Not added*, like *TST* below. Click **Add**; when the download size is
known, the button shows it.

![Sets tab at first start: TST is not added yet and has an Add button](guide_images/01_sets_first_start.png)

**1.2 It downloads, then calculates.** The row shows the step it is on. Files are often a few hundred MB, and the calculation takes
several minutes, depending on the set and your computer. You can click **Add** or **Update** on more sets: they wait in line.

![TST being downloaded, with the step in its row and a Cancel button](guide_images/02_sets_downloading.png)

**Cancel** works at any step. Files already downloaded are kept, and a set that was ready stays usable as it was.

![TST being calculated, with its progress](guide_images/03_sets_calculating.png)

**1.3 Ready.** When the state turns green (*Ready*), the set works across the whole app. The right-hand panel shows its game counts,
dates and best cards; the hold-out checks and the file list are under **Technical details**.

![TST ready: game counts per format, best cards, and the Draft models option](guide_images/04_sets_ready.png)

**1.4 Newer data.** When 17Lands publishes fresher data, a line appears at the top of the window and the set's row says *Update
available*. Click **Update** in either place. You can also look for it with **Data > Check for new 17lands data**.

![New data for TST: the line at the top and the Update button of the set](guide_images/05_sets_update.png)

**Also build draft models (optional).** On the right panel there is a tick box, **Also build draft models** (off by default):
- **Off:** only the Sealed model is built. Draft mode in the Deck Builder still works — it tells you there are no draft
  models yet and scores your draft pool with the Sealed model.
- **On:** models are also fitted on Premier Draft and Traditional Draft games. Calculation takes about **18% longer**, and
  Sealed results do not change.
- **What to expect:** in tests on five sets (`docs/draft_mode2/RESULT.md`), the draft model improved deck choices in **Traditional
  Draft** by about **+0.22 points** of game win rate, while in **Premier Draft** the difference was **about zero**.

**Brand-new sets with pick data only.** 17Lands often releases a new set's draft pick file a few days before its game files. When
only pick data is available, **Add** or **Update** builds a **Provisional (pick data)** model in about a minute. The Deck Builder, Deck
Search (over rebuilt draft decks), and Draft pick statistics work right away with clear provisional banners. Once game files arrive,
the next **Update** replaces the provisional model completely.

**Themed Sealed events are left out.** Some Best of 1 Sealed events did not use normal packs (SOS, TDM and ECL had one). Their games are
not used, and the Sets tab says so. Those sets have Sealed Best of 3 and Draft only.

---

## 2. Report tab — learn what wins (Sealed & Draft)

**What it is for:** a plain-language guide to the set, with every claim backed by numbers and uncertainty intervals. It follows the
**Sealed | Draft** switch.

**Typical use:** read the Summary before your first Sealed or Draft event, jump into sections from the left-hand list, or look up a
card's value in every format.

### Sealed mode

In **Sealed** mode, the **Summary** comes first: headlines, misjudged cards, and winning deck shape. Below it sit *For your pool*
(whenever you have a pool loaded in Deck Builder, marking your cards with ★), *Set at a glance*, *Color pairs* (including named
3-color decks and splashes), *Cards*, *Archetypes*, *How they win*, *Deck shape*, *Splash fixers*, *Opening hands*, *Format
changes*, *Bo1 vs Bo3*, and *About the numbers*.

- Switch between **Best of 1** and **Best of 3** at the top.
- Hover any sentence in the Summary to inspect the numbers behind it, or click it to jump to that section.
- Open **More** at the top right: **Cheat sheet…** for a one-page summary, **Archetype dossier…** for a printable page per color pair.

![Report tab in Sealed mode showing the written Summary, left navigation list, and For your pool](guide_images/09_report.png)

To look up one card, expand **More detail: all cards** in the *Cards* section and type its name. You see its play rate, value in
Bo1 and Bo3, how sure the model is (*How sure?*), and how often it is splashed.

![Report all-cards table filtered to one card](guide_images/10_report_card.png)

### Draft mode

Flip the top-left switch to **Draft** to see the Draft sections:
- **Draft: value** — cards drafted later or earlier than their value suggests, plus early-vs-late pick drift.
- **Draft: colors** — how quickly drafters settle into two colors across picks 1–42.
- **Draft: Diamond+** — cards taken noticeably earlier or later by Diamond+ drafters than by Bronze–Gold drafters.

Sets with pick data only show their provisional pick statistics here too. **Cheat sheet…**, **Archetype dossier…**, and **Export…**
are Sealed-only and are hidden in Draft mode.

![Report tab in Draft mode showing value vs pick position and early-vs-late pick drift](guide_images/14_report_draft.png)

---

## 3. Deck Builder tab — build, edit, and practice

**What it is for:** finding the strongest 40-card decks from a Sealed or Draft pool, testing edits live, dealing sample opening
hands, and practicing on real pools. It follows the **Sealed | Draft** switch.

**Typical use:** paste or import a pool, click **Build best decks**, inspect the top families, and adjust cards or lands while
watching the numbers update.

### Sealed mode

**3.1 Load your pool.** Export your pool from Arena and paste it into the box, or click **Import from Arena log**. Turn on
**Watch Arena for new Sealed pools** to pull in new Sealed pools automatically while Arena runs. The app detects the set from card
names and lists guessed names in a yellow box: click **These are right**, or choose another name. Pick **Bo1** or **Bo3**, then
click **Build best decks**.

![Deck Builder in Sealed mode with a pasted pool, set detected, and Bo3 selected](guide_images/06_builder_pool.png)

**3.2 Inspect and edit.** You get one tab per deck family the data cannot separate, best first. For example,
`#1 WU+r · 57.3% · P(best) 56%` means White-Blue splashing Red, 57.3% expected game win rate for an average player, and top choice
in 56% of the model's re-checks.

- The **deck** is on top; the rest of your pool (**Sideboard**) is below. Drag, double-click, or right-click any card to move it.
- Each card badge shows its value in points vs an average card (yellow means little data). **⚠ 60%** warns of mana trouble;
  **flex** marks a replaceable slot.
- Adjust basic lands with the colored strip or the **Basics − +** buttons. Use **Undo**, **Reset to build**, or **Copy Arena
  export** when ready.

![Visual Deck Builder showing the top deck, sideboard, basic land strip, and live win-rate metrics](guide_images/07_builder_best_deck.png)

**3.3 Check the math.** Open **Details (as generated)** for every card's value and castability, the simulated mana screw/flood and
mulligan rates, and the breakdown of win rate into cards, curve/structure, and mana.

![Details tab showing per-card values, castability, mana simulation, and win-rate breakdown](guide_images/08_builder_details.png)

**Already built your own deck?** Paste an Arena export that includes both *Deck* and *Sideboard*. Your build opens in its own tab
next to the model's best deck, or click **More > Score only** to rate it without searching.

### Draft mode

Flip the switch to **Draft** to build from a drafted pool.

- **Without draft models:** if **Also build draft models** was off when the set was calculated, the Deck Builder tells you clearly
  in the pool panel — and, once a deck is built and the pool panel hides, shows **Sealed model (no draft models for this set)** on
  the top strip — while scoring your draft pool with the Sealed model of the same Bo1/Bo3 queue.

![Deck Builder in Draft mode for a set without draft models, showing the fallback note](guide_images/12_builder_draft_no_model.png)

- **With draft models:** once draft models are built, the tab offers **Draft Bo1** and **Draft Bo3** and builds directly with the
  draft model.

![Deck Builder in Draft mode with draft models built, showing the Draft badge and Draft Bo3 build](guide_images/13_builder_draft.png)

### Pool trainer and Opening hands

- **Pool trainer:** click **More > Pool trainer** to get a real Sealed pool opened by a strong 17Lands player. You build blind (all values
  hidden), then click **Reveal & grade** to compare your build against the model's best deck and the original player's deck. Turn
  on **Tricky** for pools where the best colors differ from what the player built.
- **Opening hands (`Sample hand…`, or `Ctrl+H`):** inside any built deck tab, click **Sample hand…** in the right-hand mana panel
  to deal random 7-card opening hands from your deck exactly as it stands (using Arena's Bo1 hand smoother in Bo1, or a plain
  shuffle in Bo3). Practice London mulligans and draw turn by turn up to turn 10 to feel how the mana plays.

---

## 4. Draft Assistant tab — Live pick, Pick list, and Colors so far

**What it is for:** helping you weigh cards during a draft without leaving the app. Choose a set and **Best of 1 / Best of 3** at
the top; all three sub-tabs share that choice. When the app reads your draft from Arena it picks the format for you: Best of 3 for a
Traditional Draft, Best of 1 for the others. You can still click the other one.

**Typical use:** read your active pack from Arena (or paste a pack to test), glance at **Colors so far** to track your pool, and
check **Pick list** to see what wheels.

- **Live pick:** click **Read Arena log** or tick **Auto-watch Player.log** to follow your live Arena draft automatically (needs
  Detailed Logs on). You can also open **Paste pack / test manually** to paste a pack and optional picks without Arena running.
- **The cards are pictures, most recommended first.** Under each one: its win rate when drawn (in all decks, and in decks of your
  colors), its score with its range (**Score +0.12 ±1.36**: a large ± means few games, so its place is a guess) and its color fit. At picks 1 to 6 of a 14-card human draft pack (when the set has pick data), an extra line
  **Comes back** shows how often that card came back 8 picks later in 17Lands drafts. Rest the mouse on a card for its details and its
  win rate in every color pair. **Picture size** makes the cards larger or smaller.
- **Close call:** in **Score (recommended)**, if the top cards are too close to separate within model uncertainty, Live pick shows a
  one-line close-call note above the pictures and marks those cards in border and text so you can choose what your deck needs. A card
  that is only close because it has too few games is named apart, with its range, and its score is shown in amber. Both
  **Comes back** and **Close call** are information only — they never change the order of the cards.
- **The order** comes from the **Score**: the card's value, less a penalty when it does not fit your colors. The penalty grows over your
  first 14 picks, so early on the best card usually wins, and later an off-color card must be much better to come first. Nonbasic
  lands are also ranked a little lower, because their value is measured against a basic land. **Order** offers three more ways to sort
  the pack, such as by win rate; the app remembers your choice.

![Draft Assistant Live pick sub-tab ranking a pasted 8-card pack with 4 picks so far](guide_images/15_draft_live_pick.png)

- **When a pack comes back (pick 9 and later):** Live pick also shows the cards the other drafters took from it, best first, and counts
  them by color. It is a hint of which colors are being drafted around you, not advice. It needs Arena's log.

![Live pick at pick 9, showing the seven cards taken from the pack since pick 1 above the ranking](guide_images/22_draft_wheel.png)

- **Colors so far:** summarizes the cards you have picked so far — counts, colored pips, pip share, total and average value per
  color, and the list of your picks.

![Draft Assistant Colors so far sub-tab showing color counts, pips, values, and picks made so far](guide_images/16_draft_colors_so_far.png)

- **When the draft is over**, click **Open in Deck Builder** at the top: it takes your picks and starts building the best decks.
  **Copy pool**, beside it, copies your picks as text. Both also work in the middle of a draft (the Deck Builder then waits for you to
  press **Build best decks**).
- **Pick list:** every card in the set in one searchable, filterable table — model value, average pick (**ATA**), taken-when-seen
  in early, mid, and late picks (**P1–5**, **P6–9**, **P10–14**), **Wheel %** (seen at a pack's first pick), and whether players draft it later or earlier than
  its value suggests.

![Draft Assistant Pick list sub-tab showing values, ATA, TWS bands, wheel rates, and Value vs Pick flags](guide_images/17_draft_pick_list.png)

---

## 5. Format Explorer tab — cards and real decks

**What it is for:** looking at the 17Lands games themselves: how a card did in each color pair, how it did in Sealed next to Draft,
and the real decks that played it.

**Typical use:** find a card on the chart, click it to read its numbers, then press **Find decks with this card**.

The four buttons at the top switch pages. These pages describe the games; the model, the Deck Builder and the pick advice do not use
them.

### Cards by color pair

Choose a color pair. Each card is drawn where its results put it:

- **Higher** means better than the pair's average card. **Further right** means better in this pair than in its other pairs.
- **Four zones:** good everywhere, pair specialist, best here but below average, better elsewhere.
- **Click** a card to pin it and read its numbers. **Ctrl+click** up to 4 cards to compare them in every pair.

![Cards by color pair: the White-Red chart with its four zones, two cards being compared and one pinned](guide_images/19_explorer_pairs.png)

### Deck Search

Type a card name, narrow by **All / Sealed / Draft**, date, rank or colors, and click a run to see its deck. Copy it to Arena or send
it to the Deck Builder.

- **Advanced search** filters by colors (exact or including), splash, land count, pilot rank and skill, trophy runs, excluded cards,
  or cards left in the sideboard.
- Sort by **Model score** to rank decks by the score the Deck Builder uses (already computed for ready-made sets).
- **Corpus insights** sums up the matching decks by color pair; click a pair to filter to it. With replay data, it also shows how
  often the card was cast and on which turn.
- The views at the top right are **Similar pools** (real Sealed pools close to yours), **Rebuilds** (decks changed during an event)
  and **Bo3 sideboarding**.

![Deck Search showing All / Sealed / Draft buttons, Corpus insights, matching decks, and the selected deck](guide_images/11_deck_search.png)

### Sealed vs Draft

For each card: its results in Sealed, its results in Draft, and the **likely difference** once luck is taken into account. **Clear**
means 95% certain or more. Rest the mouse on a row to see the card with a small chart.

![Sealed vs Draft table with the hover card of one card showing both values and their error bars](guide_images/20_explorer_sealed_vs_draft.png)

### Pair specialists

Single-color and colorless cards that do better in some color pairs than in others: the best pair, the gap over the other pairs, the
weakest pair and the certainty. Pair results need many games, so Draft finds more of them than Sealed.

![Pair specialists table with the hover card of one card showing a line per color pair](guide_images/21_explorer_pair_specialists.png)

---

## 6. My Events tab — your journal and draft pick review

**What it is for:** keeping a history of your own Sealed and Draft events from Arena, with records, deck scores, and a pick-by-pick
draft review.

**Typical use:** press **Refresh from Arena log** during or right after an event, inspect your deck or send it to the Deck Builder
(**Open in Deck Builder**), and open **Picks** on any draft to review your choices.

- Use **Show** (**All / Sealed / Draft**) to filter your event list.
- **Your local journal:** Arena deletes its logs after a few days. Each time Limited Lab reads them, it saves your events (cards,
  event names, records, and draft picks) in its own journal so they stay available later. Open this tab at least every few days. If
  the 17Lands client runs on your computer, its log is read too and goes back about a week.
- **Played on your phone?** The result arrives the next time you start Arena on this computer. The picks of a draft made on the
  phone do not.
- **"End unknown" or "Result unknown"** means the event is over, but no log on this computer shows how it ended.
- **Pick review (`Picks`):** for a draft, lists every pick with the card you took, its value, the highest-value card in that pack,
  your pick's rank in the pack, and its color fit with your earlier picks.

![My Events tab showing the events journal and the pick-by-pick review of a Premier Draft](guide_images/18_my_events.png)

---

> ### Arena's Detailed Logs (needed for Live pick, My Events, and Arena import)
>
> Three features read MTG Arena's log files (`Player.log` and the older sessions Arena keeps):
> **Live pick**, **My Events**, and **Import from Arena log** in the Deck Builder.
>
> 1. In MTG Arena, open **Options > Account**.
> 2. Tick **Detailed Logs (Plugin Support)**.
> 3. **Restart Arena** so it starts writing detailed logs.
>
> Keep in mind: **Arena keeps its logs for a few days only.** Open **My Events** every few days so it can save your events and draft
> picks in its journal before Arena deletes them. The logs are read on your computer; your events and picks are sent nowhere. Card
> names for brand-new sets are read from Arena's local card database on your computer, even offline.

---

> ### What the numbers mean
>
> - **Card value (points / pp):** how many percentage points of game win rate a copy adds compared with an average card, for an
>   average player (for example, `+1.5 pp` means roughly 1.5 percentage points higher game win rate per copy). Each card has one
>   value per format, not one per color pair; **Format Explorer** shows how it did in each pair.
> - **Intervals (95% CI or 80% range):** how sure the estimate is. Narrow intervals mean plenty of data; wide intervals mean more
>   uncertainty. If an interval crosses zero, the difference is not clear.
> - **Descriptive, not causal:** Report sections — color pair win rates, splash fixers, opening hands, color commitment, and
>   Diamond+ picking — and the Format Explorer pages describe what happened in 17Lands games and drafts. They do not prove cause and
>   effect, and the Deck Builder does not use those descriptive tables.
> - **Live pick and Pick review are a guide, not a rule:** both rank cards by one score: value, plus the card's usual help with
>   mana and curve, less a penalty for cards outside your colors. That order built better decks in simulated drafts, scored by the model;
>   the order itself was not tested in real games. A lower-ranked pick can easily be the right call for your own curve or synergy.

---

## Where to go next

- Hover over any number or badge in the app for its tooltip.
- Read [GUIDE.md](GUIDE.md) for full reference documentation of every tab and option.
- Read [How it works](docs/HOW_IT_WORKS.md) for a plain-language look at how the models and builder are built and tested.
- Check for app updates anytime under **Help > Check for updates…** — updates never touch your data folder or settings.
