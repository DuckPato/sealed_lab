# Limited Lab: the full guide

The full tour of every tab, setting and number. New here? Start with the [README](../README.md) and
[Getting started](GETTING_STARTED.md).

**Contents**

1. [Sets tab](#1-sets-tab)
2. [Calculating a set](#2-calculating-a-set)
3. [Deck Builder tab](#3-deck-builder-tab)
4. [Report tab](#4-report-tab)
5. [Format Discovery tab (Meta map, Archetypes, Card relations, Over time, Sealed vs Draft, Deck Search, Ask)](#5-format-discovery-tab)
6. [Draft Assistant tab](#6-draft-assistant-tab)
7. [My Events tab](#7-my-events-tab)
8. [What the numbers mean](#8-what-the-numbers-mean)
9. [Layout](#9-layout)
10. [Install, updates and troubleshooting](#10-install-updates-and-troubleshooting)

---

**Shared set and format:** the shared **set picker** (newest first) and **Bo1 | Bo3** toggle sit at the top right. The Report, Deck Builder and Format Discovery each have a **Sealed / Draft** dropdown next to their title; the choice is shared, so picking Draft in one shows Draft in the others. Report, Draft Assistant, Format Discovery (including Cards by color pair, Pair specialists, and Sealed vs Draft), Pool trainer, and Deck Search's starting set all follow them, and your choice is remembered between sessions. When you follow a live draft in Arena or open an event from My Events or Arena's log, the shared set, mode and Bo1/Bo3 follow that event automatically (never while another set is calculating).

**Day or night:** the half-filled circle at the top right of the menu bar switches between light and dark colors and remembers your choice. **View > Theme > Same as
the system** follows your computer's own setting; that is how the app starts until you choose.

## 1. Sets tab

### Your data folder

The app follows **one data folder**. By default it is where your 17lands downloader saves, with one sub-folder per set code
(for example `TST\`). The folder sits on one quiet line at the top with a **Folder…** button: **Change folder…**, **Open folder**
and **Look for new files**.

- **Files it picks up:** any mix of `game_data_public.<SET>.<EVENT>.csv.gz`, `draft_data_…`, `replay_data_…` and `cards.csv`,
  for the sets added to the app.
- **When it looks:** at start, when the folder changes on disk, when you come back to the window, and on
  **Folder… > Look for new files**.
- **How files are handled:**
  - Files are read in place, never copied.
  - A newer file for the same set and event replaces the old one.
  - A file that disappears is flagged "missing" and stays registered; a model already built is not dropped.
- **A set's own folder:** under **More > Choose folder for this set…**, a set can use its own folder instead of
  `<data folder>\<SET>`. Dropping a folder on the window makes it that set's folder; dropping files registers them.

**Useful files per set:**

| File | Used for |
|---|---|
| Game data for **TradSealed** | the target format |
| Game data for **Sealed**, **PremierDraft**, **TradDraft** | priors |
| Replay data | calibrating the mana simulator |
| **PremierDraftCombined**, **SealedCombined** (TRK and later) | used in place of the plain Premier Draft and Sealed files, so no game counts twice |

**Games that are left out:**

- **Arena Direct and Qualifier Play-In Sealed:** their games are never mixed into the Sealed models. Sets with at least 20,000 of the
  Best of 1 ones get a model of their own, which the Deck Builder offers as **Event** (see *Pasting a pool*). Deck Search and Format Discovery show them as their own event.
- **Themed Sealed events:** some Best of 1 Sealed events on SOS, TDM and ECL used themed packs or pools. Their games are used nowhere;
  the Sets tab says what was left out. Those sets have Sealed Best of 3 and Draft only.

**"New data set aside"** on the set panel means a newly added file could not be read. The set is calculated without it (or with the
file's earlier version), and the app tries it again after its next update.

### Set status and one-click updates

One row per set, with its symbol, full name, code, plain-word state and one button:

| State | Meaning | Button |
|---|---|---|
| **Ready · Updated Dec 13** | the model fits the files on disk and nothing new is waiting on 17Lands (ready-made sets show **Ready** as they come: they hold all of 17Lands' data of that day) | none |
| **Update available** | new files on 17Lands, or new or changed files on disk not used yet | **Update** (with the download size if any) |
| **Not added** | known from your folder or 17Lands' list, hidden behind **Show N more sets** until expanded | **Add** (with the download size if any) |
| **Waiting** / **Downloading 43%** / **Calculating 43%** | in progress | **Cancel** |
| **Failed** | a step failed; **Details** opens the error and traceback on the right (also in `logs\errors.log`) | **Try again** and **Details** |

- **One click does everything:** **Update** and **Add** download what is missing (skipping brand-new optional draft pick files by
  default), take the files in and calculate the set until it shows **Ready**. Nothing downloads or calculates without a click, and
  the download size is shown first.
- **New 17lands data (top strip):** when new files are waiting on 17Lands, a one-sentence bar appears at the top of the window with
  **Update** (running the same one-click path), **Not now** and **Details** (the file checklist, including optional draft pick files
  and **Don't ask again for these**).
- **Ready-made sets** (the five newest, installed with the app) need no download and no calculation, and include the draft models. **Update** appears on one only when 17Lands has published something newer than
  the set was made from; it then downloads all files of that set, because calculating it on your computer needs every one of them.
  Updating the app brings newer ready-made sets too, except for a set you calculated yourself.
- **Update all** appears only when two or more added sets have updates.

### The set panel

The right-hand panel puts what most people want first:

- the set badge, status and **Open report**;
- any warnings or failure details in plain words;
- games, events and dates per format, replay games and number of cards;
- the best 5 cards per format;
- whether draft models are also built.

Model statistics (when it was updated, how long it took, log loss, calibration, hold-out verdict, optional components, castability,
deployed combination, draft → Sealed transfer λ and data signature) and the file list sit unchanged inside the closed
**Technical details** section.

---

## 2. Calculating a set

### Updates, the queue and More

- Click **Update** or **Add** on several sets (or click **Update all**): sets wait in line and run one after another.
- While a set is running, its row and progress line show the step ("Downloading 2 of 3 files", "Calculating") with a **Cancel**
  button. Cancelling or hitting an error keeps the set's previous model working and leaves finished downloads on disk, so
  **Try again** picks up from what is left.
- A set being calculated is blocked only for that set elsewhere in the app.
- After a calculation, and for the set you have chosen, the slow pages (the Draft report, Format Discovery) are prepared in the background
  at low priority. It stops for a calculation or for a page you open.
- **More** holds **Calculate again** (after changing Advanced settings), **Choose folder for this set…**, **Remove set…** (which
  asks first and explains what is deleted and what stays), **Advanced** and **Log**.

### Quick calculation

**Quick calculation** is ticked by default. It skips four hold-out tests that have never changed a model in any set so far:
mana simulator v2, recency weighting, the card-attribute prior and the extra draft events.

- It is about 40% faster, and the model comes out the same.
- While it is ticked those four settings are greyed out (your choices are kept). Untick it to run every test.
- A model built this way says "quick calculation" in its info line.

### Advanced settings

Each optional part of the model is tested on the hold-out and used only if it shows a significant gain.

| Setting | Default | What it does |
|---|---|---|
| **Recency weighting** | Auto | Tests whether weighting recent events more heavily predicts newer games better. The half-life is chosen on older data and confirmed on the hold-out. *On* forces it, *Off* skips the test. The report has a section on it either way. |
| **Card-attribute prior** (CLI `--attributes`) | Auto | Shrinks each card's value towards what its mana value, rarity, types, keywords and rules-text tags predict. |
| **Borrowed structure prior** (CLI `--crossset`) | Auto | Borrows structure from other sets' models, under the same rule. |
| **Mana simulator** (CLI `--manasim auto\|v2\|v1`) | Auto | Drives the screw / flood / color / mana-spent features. v2 is calibrated to real play: the hand and draws of each queue (including Arena's Bo1 hand smoother), the real keep rule, and extra cards from draw and land-search spells. In Auto the whole model is refitted on v2, and v2 is used only if it beats v1 on the hold-out. The report compares v1 and v2 with the replay data. |

### What a calculation does

1. Ingests the data (only new or changed files).
2. Fetches mana costs from Scryfall (cached; offline it falls back to `cards.csv`).
3. Fits the chain of priors: draft → Bo1 Sealed → Bo3 Sealed.
4. Runs the bootstrap and the held-out validation.
5. Writes `report.html` (**Open report**).

It uses all cores by default.

### Also build draft models (optional)

Ready-made sets come with their draft models, and an update keeps them. For a set you add yourself, **Also build draft models** on the
right-hand set panel is off by default:

- **Off:** only the Sealed model is built. Draft mode in the Deck Builder still works — it tells you there are no draft models yet (showing *Sealed model (no draft models for this set)* on the top strip) and scores your draft pool with the Sealed model of the same Bo1/Bo3 queue.
- **On:** models are also fitted on Premier Draft and Traditional Draft games. Calculation takes about **18% longer**, and Sealed results do not change.
- **What to expect:** in [tests on five sets](HOW_IT_WORKS.md#how-the-draft-models-were-tested), the draft model improved deck choices in **Traditional Draft** by about **+0.22 points** of game win rate, while in **Premier Draft** the difference was **about zero**.
- **Deck themes:** only the draft models know that some cards need the right deck (see [Theme cards](#theme-cards)). That part is newer than the test above.

### Brand-new sets with pick data only (provisional)

17Lands often releases a new set's draft pick file a few days before its game files. When only pick data is available, **Add** or **Update** builds a **Provisional (pick data)** model in about a minute. The Deck Builder, Deck Search (over rebuilt draft decks), and Draft pick statistics work right away with clear provisional banners. Once game files arrive, the next **Update** replaces the provisional model completely.

---

## 3. Deck Builder tab

### Starting

Before a result, the right side is a start page:

- **Open my latest pool from Arena** (in Draft mode: **Open my latest draft from Arena**) opens the newest pool My Events knows and
  sets the set and format from it, like My Events' **Open in Deck Builder**. When there is none yet, a line says why.
- **Recent pools**: up to 8 of your Sealed pools (or drafts, in Draft mode), newest first, with the date and record. One click opens one.

### Pasting a pool

**Or paste a pool**: paste the Arena export of the whole pool (deck and sideboard).

- **Set:** detected from the cards ("Set: HOB — detected (240/240 cards matched)"). A chooser of the sets with a model appears
  only when the cards do not tell. Detecting a pasted pool does not change the window's shared set; if the pool is from another set,
  one quiet line says so (for example "This pool is HOB").
- **Format:** follows the tab's **Sealed / Draft** dropdown and the shared **Bo1 | Bo3** switch. If the pool's set lacks that format (for example,
  a set without draft models or a themed Sealed Bo1 event left out), a note explains what is used instead without changing your shared choice.
- **Event:** in Best of 1 Sealed, sets with enough Arena Direct and Qualifier Play-In games (TRK and FRA) let you say which event the pool is for:
  **Sealed queue** or **Arena Direct / Qualifier**. The second uses a model made from those events' games alone, and its run ends at 7 wins or 2
  losses. A pool imported from Arena, or opened from My Events or Deck Search, selects its own event. Expect about 3 or 4 different cards. The model predicts
  those games better, but its decks were not shown to win more (the games are too few to tell), so take the difference as a suggestion. The Report
  and the other pages stay about the Sealed queue.
- **Card names to check:** lines that are not exact card names show in a yellow box ("Check 3 card names in your list"): what
  you pasted, and the card used for it, with the closest cards and "Leave it out" to choose from. Builds use the names shown;
  changing one marks the result out of date. **Use these names** writes your choices into the pasted list.

### Watching Arena for new pools

While the app runs it watches Arena's log (**Watch Arena for new sealed pools**, on by default; needs Detailed Logs in Arena).

- When a new Sealed pool is written, it is imported at once into an empty pool box.
- If the box already has text, the pool is offered in a bar at the very top of the tab with **Import** / **Dismiss**. Your text
  is never overwritten without the click.
- **On Linux** it looks for `Player.log` in the Steam/Proton prefixes (every Steam library), Lutris (`~/Games/*`), Bottles and
  `~/.wine`, and takes the one written last. Set `SEALED_LAB_ARENA_LOG_DIR` to the `MTGA` folder to point elsewhere.

### Your own deck

If the paste is an Arena **deck export with Deck and Sideboard sections**, the Deck is treated as your own build:

- a first tab **Your deck** (fully editable, compared with the best family) comes before the families;
- **More > Score only** scores it without searching (fast).
- **More > Import MTGO deck…** opens a deck saved by Magic Online (`.dek` or `.txt`): its deck and sideboard become the pool, and the deck is scored as your build. A `.dek` file pasted into the box works too.

### Deck families

The builder returns the **deck families** the model cannot tell apart: 1 to 5, one tab each ("#1 WU · 73.4% · P(best) 62%").

- The search runs under every bootstrap refit of the model, and similar decks are grouped.
- Each tab shows the family's best deck, **P(best)**, the gap to #1 with an 80% interval, its core cards and its flex slots
  (marked "flex" on the card, with the alternatives and how often they were chosen).
- A pool with one clear best deck shows one tab.
- **Little-known cards count for less (Sealed):** decks are compared with every nonland card at the low end of its 95% range, so a card with few
  games gets in only when it is clearly better. The values and win rates you see are still the plain estimates, so #2 can show a slightly
  higher win rate than #1; a line above the tabs then says why. [How it was tested](HOW_IT_WORKS.md#little-known-cards-count-for-less-sealed).
- **Cards left out of decks that do not suit them:** some cards are only played in one kind of deck. The builder never suggests such a card, in a deck or as a swap,
  where most players leave it out: *Cloak and Phaser* needs at least 4 different lands, *Assault Drone* 6 other artifact creatures, *H.M.S. Bounty* 1 Whale. A line above the tabs says which
  cards were left out and why. **Lock** a card to play it anyway; your own deck gets a note instead. The numbers come from
  [When to play it](#when-to-play-it); a limit that a card's own win rates clearly contradict is dropped, and one that the card's text does not plainly explain is used only when the win rates prove it (*Support Mission*: 3 Doctors). The first build of a set may take a minute or two longer while they are worked out.
  [How it was tested](HOW_IT_WORKS.md#cards-left-out-of-decks-that-do-not-suit-them).

### The visual deck builder

Every tab opens in the visual deck builder (MTGO style): card images in columns, the deck on top and the rest of the pool below.

- **View:** the deck and the sideboard each have their own **Sort** button, whose arrow chooses **Group by** (mana value / color /
  type / rarity) and **Then by** (the order inside a column), and a **Split creatures** box beside it (ticked: creatures in their
  own row; unticked: one group): for example the deck by mana value and the sideboard by color. Above the piles:
  resize the cards and toggle the value badge (pp of game win rate; yellow = little data).
- **Build with your colors:** press the color buttons (W U B R G) above the deck and then **Build**: the best deck of the pool with only those colors,
  without a splash of another one. None pressed: the best deck in any colors. Colorless cards are always considered, and a card with hybrid mana counts for
  each of its colors: *The Duras Sisters* (two black-or-red symbols) is a black card in black-green and a red card in white-red. Beside the button is the number
  of nonland cards the colors can play; with fewer than 21 there is nothing to build, so add a color. The result replaces the deck, and **Undo** brings the last one back.
  Right-click a card to **lock** it (always played) or **exclude** it (never played).
- **All color pairs:** the best deck of the pool in each of the ten color pairs, in a table at the top of the side panel: win rate, difference to the deck on
  the screen, and **Chance best**, how often the pair comes out on top of the ten when the model is fitted again on resampled games. Pairs that share it are too close to call.
  **Open** puts that deck on the screen, **Undo** brings the last one back. Two colors only, without a splash, so *Build best deck* may still find a better three-color deck.
  It takes about one or two minutes; the pairs appear as they are ready, and **Stop** keeps the ones that are done.

  ![All color pairs of a pool](showcase/color_pairs.png)
- **Moving cards:** double-click, drag and drop, or right-click. **Undo** / **Reset**. Drag a card to any column of its own pile,
  or to the empty space at the right for a new column; a card dragged from the other pile lands where you drop it. Cards you
  place stay there; a card that comes in some other way (double-click, Undo) joins the column of its group. **Sort** puts the
  pile back in order; changing a pile's Group by / Then by also sorts it, and so does opening another build.
- **Basic lands** (unlimited): a strip of the five basics sits beside the sideboard title. Double-click one or drag it into the
  deck; drag a deck basic onto the strip, or double-click it in the deck, to take it out. The "Basics: − ● n +" buttons above
  the deck add or remove each color. Every change is one Undo step.
- **Card preview:** the large preview under the pool list follows the mouse over the pasted list and the deck builder.
- **Set names and symbols** come from Scryfall once and are cached too; without internet a set shows its code in a small frame.
- **Card images** come from Scryfall once and are cached in `%LOCALAPPDATA%\sealed_lab\images` (on Linux: `~/.sealed_lab/images`).

### Live scoring

Every change is re-scored at once: game and match win rate, score, card quality, change against the generated build, curve, color pips against
sources, and the mana simulation.

- **Sample hand…** (in the mana simulation section) opens a window that deals 7-card hands from the deck as edited: Bo1 with
  Arena's hand smoother, Bo3 from a plain shuffle. It has London mulligans, draws up to turn 10 and a rough
  "castable now" line.
- **Copy Arena export** copies deck and sideboard.
- **Details (as generated)** keeps the list view of the build.
- **Pool trainer (`More > Pool trainer`):** loads a real Sealed pool opened by a strong 17Lands player so you can build blind (all values hidden), then click **Reveal & grade** to compare your build against the model's best deck and the original player's deck. Turn on **Tricky** for pools where the best colors differ from what the player built.

### Full-width view and shortcuts

When a result arrives the pool input hides itself, so the builder gets the full width. A one-line strip (set, format, card count,
**Edit pool**, and **More** with Copy pool, Import from Arena and Pool trainer) stands in for it, and a floating card preview follows the pointer over the cards.
"◀ Hide pool input" and dragging the divider still work.

| Keys | Action |
|---|---|
| Ctrl+Enter | build |
| Ctrl+Z / Ctrl+Y | undo / redo in the deck builder |
| Ctrl+Shift+C | copy the Arena export |
| Ctrl+H | deal a sample hand |

The window remembers its size and position.

### The side panel

The side panel scores whatever deck is being edited: score 0–100 with its interval, card quality 0–100,
game and match win rate, expected run wins, P(max wins), the run rule, efficiency against the best build, and warnings.

- The headline numbers are on top; the rest is in collapsible sections (open / closed is remembered; closed ones show a one-line
  summary).
- **Hover any number** for a plain-language explanation: what it is, how it is computed, how to read it.
- **Why this deck** goes step by step from the average real deck of the format to yours: the biggest cards, lands, curve, colors and mana, each
  as points of win rate. The steps add up exactly to the gap. A drafted deck is compared with the average deck of its own queue, and shows a
  **Deck themes** step when its cards support each other more (or less) than usual, and a **Cards that go together** step for how well they fit.
- **How the cards fit together** compares your deck with what players do:
  - *Go well with the rest*: cards that gain most from the other cards of the deck, and which ones.
  - *Most players leave these out of such a deck* and *Most players would play these from your sideboard*: worth a second look, not errors.
  - *Nearest real decks*: the five decks of other players that share most spells with yours, and how they did.

  Each line says how often players with such a deck play the card and how often they play it in these colors in general. Rest the mouse on any card for the same. In a
  drafted deck the win rate counts it, and the builder looks for decks whose cards fit; in Sealed it is information only, because it could not be shown to help there.
  [How it works](HOW_IT_WORKS.md#why-a-cards-value-depends-on-the-deck-it-is-in).

  ![How the cards fit together for a drafted Star Trek (TRK) White-Blue deck: cards that go well with the rest, two most players leave out, one from the sideboard, and the nearest real decks](showcase/deck_fit.png)

- **Fast or slow deck:** one line says how long games with these cards last and what playing first is worth, for example *"Slow deck: games last about 9.6 turns
  (average 9.1). Playing first is worth about +6 points."* It follows your changes.
  Playing first is worth more to a fast deck, but in the five newest sets even the slowest decks gained from it.
  [How it is measured](HOW_IT_WORKS.md#5-what-the-app-does-not-claim).
- **Once per set you calculated before version 1.6.0:** the first time you build a drafted deck of it, the app first works out how its cards go together, about a minute.
  Afterwards it works out the score's comparison decks again in the background, about 5 minutes; until then the score compares with players' decks only (its line says so).
  A set calculated before version 1.2.1 gets those and its deck speed when you open it here. Ready-made sets bring all of it along.
- A list that is not 40 cards is not compared with the best build; the panel says how many cards it has.
- A card whose mana struggles to cast it (castable on time < 80%) carries a "⚠ 62%" chip.
- A deck unlike real decks (odd land count, …) gets a "less reliable" caution next to the win rate.

**Extras** (each shows only what the data support):

| Section | What it shows | Shown when |
|---|---|---|
| **Archetype** | the nearest cluster of real decks, its observed shrunk win rate with interval, signature cards you do not play | the data support it |
| **Synergies** | card pairs that win more together | the sign is supported at P ≥ 90% and the pair is worth ≥ 0.25 pp |
| **Sideboard plan** (Bo3) | per opponent color pair, the swaps that raise the win rate against that opponent, with an "SB vs UB" chip on the sideboard cards concerned | the swap gains ≥ 0.5 pp with P ≥ 90% |

Pair synergies (`--synergy`), card values by archetype (`--archcond`) and opponent matchups (`--matchups`) are model components
tested on the hold-out like the others. When one does not show a significant gain it is not used, and the app says so instead of
marking anything.

---

## 4. Report tab

One page per set, or **All sets**.

### Summary and sections

- **The set at a glance** comes first: the main numbers as tiles (game length, playing first, mulligans, decks studied).
- Then the written **Summary**:
  - hover a sentence for the figures behind it;
  - click it to jump to the section that holds them (the section flashes; the click may switch Best of 1 / Best of 3 for you);
  - a card name in the text shows the card.
- Then the analysis in plain language: color pairs, cards where players misjudge, archetypes, winning deck
  shape, **Pool luck**, splash economics, opening-hand keep & mulligan rates, how the format changed, Best of 1 against Best of 3,
  and a note on the numbers.
- **Pool luck** (Sealed, information only) scores each Sealed pool by its best 23 nonland cards in its best three colors (measured on
  other players' games), splits pools into five fifths from weakest to strongest with their win rates and bars, and reports how much
  more the best 20% of pools win than the worst 20% for equally skilled players (with its 95% range). When enough 100+-game players
  are in the data, one extra line compares the best and weakest 20% of those players. Shown when the format has at least 2,000
  Sealed events; ready-made sets carry it when built with this version. It never changes card values, the Deck Builder, or Live pick.
- A list of sections on the left jumps to one (opening it) and follows the scrolling.
- The numbers come first; sections worked out from the pick files follow on their own, and each says while it is being worked out. A section that
  fails says so and is written to the error log.
- Each section folds: click its title. The tiles, the Summary and **For your pool** start open, the rest folded; what you open or
  fold stays so until the app closes.

### How sure?

Every estimate carries a **How sure?** badge: **Strong**, **Likely** or **Weak**. In the tables the Weak rows are dimmed and
folded under "Show N more with no clear difference". When every row is Weak, the three biggest effects stay visible.

### For your pool

When the Report is on the set of the pool pasted in the Deck Builder, a **For your pool** section follows the Summary:

- the color pairs your pool supports, with the whole-set result beside each, and the pair the builder's best deck uses;
- your cards that the report calls underrated, overrated or trap rares;
- your eight best cards.

Every card you own carries a star (hover it: "In your pool (2 copies)") in the Summary, the Cards section, the archetypes and
the all-cards table. Without a pool for that set, a line under the Summary says how to load one.

Card values there are points of win rate per copy (the model's log-odds effect × 25, as in the report). A pair's value adds up
your best 23 playable cards in its colors. The Deck Builder's **See in Report** link opens the color pair of the deck.

### Draft mode

Pick **Draft** in the Report's **Sealed / Draft** dropdown to see the Draft sections:

- **Draft: value** — cards drafted later or earlier than their value suggests, plus early-vs-late pick drift.
- **Draft: colors** — how quickly drafters settle into two colors across picks 1–42.
- **Draft: Diamond+** — cards taken noticeably earlier or later by Diamond+ drafters than by Bronze–Gold drafters.

Sets with pick data only show their provisional pick statistics here too. **Cheat sheet…**, **Archetype dossier…**, and **Export…** are Sealed-only and are hidden in Draft mode.

### Export, Archetype dossier, and Cheat sheet

All three are under the **More** button at the top right of the tab (Sealed mode).

- **Export…** saves the page as one HTML file.
- **Archetype dossier…** creates a printable breakdown page per color pair.
- **Cheat sheet…** saves one printable page and opens it in the browser: best color pairs, the best commons and uncommons of each
  color, the deck shape to aim for, play or draw, cards to pick up and traps to avoid. It needs no internet and fits one A4 or
  Letter sheet.

---

## 5. Format Discovery tab

Seven pages, switched at the top: **Meta map**, **Archetypes**, **Card relations** (with **Cards by color pair**, **Pair
specialists**, **When to play it** and **Theme cards** inside it), **Over time**, **Sealed vs Draft**, **Deck Search** and [**Ask**](#ask), where you type a question. All pages except Deck Search's own filters follow
the shared **set** and **Bo1 | Bo3** switches and the tab's **Sealed / Draft** dropdown, left of the pages (Draft means Premier Draft, and numbers of one format are
never mixed with another's; only **When to play it** and **Theme cards** use Draft and Sealed together). How every number is made: [format_discovery/METHODS.md](format_discovery/METHODS.md).

### Meta map

Each archetype (the ten color pairs and the most played three-color decks) is a circle: **left and right** is how much more often
its decks win than the format's average deck, for players of the same skill, with its 95% range as a bar; **up and down** is its
share of decks; **size** is its number of decks. A hollow circle means the effect could be chance. The side list sorts archetypes
into *popular and strong*, *popular but weak*, *niche and strong* and *niche and weak*, only when the range is clearly off the
average. Click a circle to open its profile.

There is no matchup table: 17Lands records only the colors an opponent showed, and short games show fewer colors, so such a table
would mostly measure game length.

### Archetypes

One archetype's profile: its effect next to its plain observed win rate (good players pick some archetypes more, which lifts the
plain number), its weekly share and effect, its deck structure against the format's average (creatures, spells, lands, curve and,
for the five newest sets, card roles such as removal or flyers), its core, signature and best cards, cards its decks play that lose
value, what decks with strong results do differently from decks with weak ones, how it wins (short or long games), and its
sub-archetypes when the data shows them clearly. **See real decks** opens Deck Search on those colors and format; the Report's
archetype blocks link here too.

### Card relations

Type a card: its effect in each color pair, the cards it is most often played with (a habit of players, not a sign that they work
well together) and **Pairs**, how games with both cards went beyond what each card is worth on its own, the deck's archetype and the
player's skill. A note above the list says whether any pair differs by more than chance would give; in the newest sets almost none
does, so read the list as "no clear pair effect" unless the note says otherwise.

### Over time

Each archetype's share or effect week by week (thin weeks are joined to the week before), with each week's mean player skill, a
rising / falling / steady verdict from the first half of the events against the second, and the cards whose play rate changed most.

> All Format Discovery pages describe 17Lands games. The model, the Deck Builder and the pick advice do not use them, with two exceptions: the
> effect behind [Theme cards](#theme-cards) is also part of the draft models, and Live pick's default order uses the plain win rates by color pair once your colors are clear. (Deck Search's **Model score** is the Deck Builder's own.)

### Cards by color pair

(**Card relations > Cards by color pair**.) A picture of each card, placed by how it did in one two-color pair. It follows the shared set, the **Sealed / Draft** dropdown and **Bo1 | Bo3**.

- **Up and down:** better or worse than the pair's average card, in win-rate points. The players' skill, play or draw and mulligans are taken out first.
- **Left and right:** better in this pair (right) or in the card's other pairs (left).
- **Four zones:** pair specialist (top right), good everywhere (top left), best here but below average (bottom right), better elsewhere (bottom left).
- **Card size** shows how many games the card has. Cards with few games are pulled toward 0, so they do not land in a corner by luck.
- A dashed amber outline marks a splash (a card outside the pair's colors).
- **Min games** and **Off-color splashes** hide cards with too few games. The rarity buttons filter C, U, R, M.
- Point at a card to read its numbers in the side panel; click to pin it. It stays pinned when you change the pair or format.
- **Compare cards:** Ctrl+click up to 4. The **Comparing** table shows each card's win rate against each pair's decks, best one
  underlined. **Clear** ends it.
- **How specialized** says how much the card's effect differs between the pairs it fits, with the luck taken out.
- **Deck shape** (Draft) lists what the winning decks of the pair have in common: how many creatures, removal spells, flyers and so on.
- **Arena Direct / Qualifier Sealed** appears as a checkbox beside the chart filters when the set has those games.
- **Find decks with this card** opens Deck Search for that card, in decks with exactly this pair's colors.
- A format with too few games shows a note: most cards sit near 0.
- A set with pick data only gets its Draft numbers from decks rebuilt from the picks. Differences then come out about half as large;
  a banner says so.

### Deck Search

Real 17Lands decks, searched by card. One row on top: the card name, **Set** and **Sort**. When the tab opens (and when the set
changes) it already shows the best decks of the set, with a grey line saying so.

- **Filters** opens the rest; its number counts the filters changed from their defaults, and **Reset filters** puts them all back.
  - **Date**: all, or the last 2 months, month, 2 weeks or week.
  - **Events**: two main boxes, **Sealed** and **Draft** (either or both). Under each, every event of the set with its number of
    runs and its own box: Sealed, Traditional Sealed and the competitive ones (Arena Direct, Qualifier Play-In, Qualifier Weekend);
    Premier, Traditional and the other drafts, then the competitive ones (Contender, Limited Championship Qualifier). Unticking
    Sealed or Draft leaves all its events out; one of the two stays on.
  - Colors (exact or including), splash, land count, pilot rank and skill, trophy runs, excluded cards, and cards left in the
    sideboard.
- Sorting by **Model score** uses the Deck Builder's score.
- **Corpus insights** sums the matches by color pair; click a pair to filter to it.
- **Show draft** (beside **Open in Deck Builder**) opens a window showing how that player drafted the selected deck, pick by pick:
  their rank, record and win-rate range, every pick beside Live pick's default choice (supporting Pick-Two drafts as well), and
  the full pack as pictures with both the card taken and Live pick's choice named in words. Press Up/Down to move through the
  picks. It reads the set's local 17Lands draft pick file (available on the Sets tab under optional files) and never downloads
  automatically. The window shows only that one player's packs and picks — the other players at the table are not in the data,
  and agreeing with Live pick is not proof of a good pick.
- The views at the top right are **Similar pools**, **Rebuilds** and **Bo3 sideboarding**.

### Sealed vs Draft

How each card's games went in Sealed next to Draft. **Best of 1** compares Sealed with Premier Draft, **Best of 3** compares
Traditional Sealed with Traditional Draft. Skill, play or draw and mulligans are taken out.

| Column | Meaning |
|---|---|
| **Sealed**, **Draft** | points against the same players' usual result with decks of the same colors |
| **Difference seen** | the plain difference, luck included |
| **Likely difference** | the difference once luck is taken into account |
| **Certainty** | how sure the direction is, allowing for hundreds of cards being compared at once; 95% or more is marked **clear** |

### Pair specialists

(**Card relations > Pair specialists**.) Single-color and colorless cards that do better in some color pairs than in others.

| Column | Meaning |
|---|---|
| **Best pair**, **In best pair** | where the card did best, and how it did there |
| **Gap vs its other pairs (±)** | how much better than in its other pairs, with the error |
| **Weakest pair** | where it did worst |
| **Certainty** | as above; **Clear only** hides the rest |

Pair results need many games, so Draft comes first. It has not been checked whether a pair difference seen in Draft holds in Sealed.

### When to play it

(**Card relations > When to play it**.) What the decks that play a card have, and the decks that leave it in the sideboard do not. It uses every Draft and
Sealed event of the set in which a player had the card in their deck's colors, whatever format you have chosen.

The pictures on top are the strongest reasons: *Assault Drone* is played by 2% of the decks with hardly any artifact creatures and by 98% of the decks
full of them. The table lists every card with a clear reason. **Search for any card** to look it up: one without a reason says so (*no clear reason*,
*nearly always played*, *hardly ever played* or *too few decks to tell*). You can also search for a kind of card, such as *different lands*.

**Show** chooses the list:

- **Every reason**: all cards with a clear reason.
- **Specific cards**: cards that players play when they have certain other cards. The app finds them from the decks alone, without reading any text: *Rules of Acquisition* is played by 11% of the decks without
  *Kobayashi Maru Scenario* and by 98% of those with it.
- **To check**: a short list of what the app is not sure it understands, widest difference first. Either it sees no reason in the text (sometimes there is one it cannot read, sometimes the card just sits in the same decks), or
  it only concludes one, or the win rates do not back the players. Each line says which, and whether the wins agree. Here **When drawn** says how the card does in decks with too few, against the three weakest other cards of the same
  decks: well below zero, players are right to leave it out; around zero or above, probably not.

| Column | Meaning |
|---|---|
| **Goes with** | what the card's text counts on (*artifact creatures*, *different lands*, or the very cards it names, such as *copies of Boulderborn Dragon or Dragonstorm Globe*), or *few other ...*: the card is one itself and is left out when the deck already has many, or *with ...*: specific cards that make players play it |
| **With few**, **With many** | how often the card is played by the fifth of the decks with the fewest and the most of that kind. The first number is how many they have, without the card itself and scaled to a deck of 23 spells |
| **Difference** | with many minus with few; the bold cards (**Strongest only**) are played by at most 25% of the decks at one end and by at least 75% at the other |
| **When drawn (±)** | how much more win rate drawing the card adds for every so many more (or fewer) of that kind, against what the same change does for the set's other cards, in points with the error. One card alone is uncertain |
| **Played**, **Decks** | how often all decks in its colors that have it play it, and how many decks that is |

Rest the mouse on a row or a picture to see how often the card is played by the exact number. *Cloak and Phaser*, for example, is played by 16% of the blue
decks with 2 different lands, 60% with 4 and 97% with 7 or 8. For lands this works both ways: players also add different lands because they have such a card.

It shows what players did, and in a test on seven other sets those cards also won more when drawn in the decks that suited them
([How it works](HOW_IT_WORKS.md#5-what-the-app-does-not-claim)). The Deck Builder
never suggests a card in a deck that most players leave it out of ([Cards left out of decks that do not suit them](#deck-families)); the pop-up says from how many on it does. Card values and
Live pick do not use it.

### Theme cards

(**Card relations > Theme cards**.) Cards that count on a kind of card (*Locutus, the One Who Speaks* on artifact creatures), and how their worth changes with the deck.

| Column | Meaning |
|---|---|
| **Counts on** | the kind of card its text names |
| **Worth it from** | how many of that kind the deck needs before the card is better than the set's average card; **always**: already with few, **never**: not even with many |
| **With few**, **With many** | a low and a high number of that kind (one deck in ten has as few, one in ten as many), and the points of win rate the card gains or loses there |
| **Usual** | how many the decks that play it have on average, without the card itself |
| **Per 5 more (±)** | points of win rate for every 5 more, with the error; bold means more than luck for this card alone |

It uses all Draft and Sealed games of the set. The Deck Builder counts it for drafted decks in the sets where it also holds in that set's own later games (the text under the list says whether it does), never for Sealed.

On Sealed vs Draft, Pair specialists, When to play it and Theme cards, rest the mouse on a row to see the card with a small chart of its numbers.

### Ask

Type a question in plain English and get a chart from the set's 17Lands games, for example *graph win rate of Conquest Mission against number of
artifacts in deck*. Everything happens on your computer: no account, no internet, nothing is sent.

- **Read as** repeats the question the way the app understood it. Words it did not understand are listed beside it and are not used.
- The bold line says what the chart shows, and whether it is more than luck. The band or line around a value is its 95% range. Rest the mouse on the
  chart for the games behind each point; **Numbers** has them all in a table.
- **Go on with** offers the next questions: at equal player skill, only the games where the card was drawn, split by play or draw, another format.
- **Recent** keeps your last 12 questions. When you change the set or the format, the question on the page is asked again for them.

| You can ask about | Words, for example |
|---|---|
| **What to measure** | *win rate*, *share of decks*, *average number of creatures*, *game length*, *mulligan rate* |
| **Along the axis** | *by number of lands*, *against number of artifacts*, *by number of 2-drops*, *by color pair*, *by rank*, *over time*, *by game length*, *by player skill*, *by average mana value* |
| **Which decks or games** | *with Conquest Mission*, *without a splash*, *with at least 8 artifacts*, *in UR decks*, *on the play*, *at mythic*, *in the first week* |
| **Comparisons** | *Locutus vs Borg Cube*, *with and without Locutus*, *16 vs 17 lands*, *split by play or draw* |
| **Lists of cards** | *best 10 red commons*, *worst rares in UR decks*, *most played uncommons* |
| **Format and set** | *in Premier Draft*, *in sealed bo3*, *in Traditional Draft*, *in The Hobbit*; without them, the set and format on top are used |

- Part of a card's name is enough (*Locutus*), and small typing errors are fine. When several cards share the word, buttons offer the others. Put a card in quotes when
  its name is mistaken for something else.
- It is a fixed grammar, not a chatbot: a question about something else gets "I found no card, kind of card or split" and suggestions. It
  knows every player's games on 17Lands, not your own events (My Events tab) and not draft picks (Report, Draft).
- The numbers show what happened, not why: better players or better cards can be behind a difference. **At equal player skill** takes the players out.
- One chart shows two splits at most. Player rank exists only for Draft games.

---

## 6. Draft Assistant tab

It follows the set and **Bo1 | Bo3** chosen at the top right. The whole tab is **Live pick**; **Colors so far** opens beside it
with its button.

> Live pick is a guide, not a rule: it knows card values, typical mana and curve help, and your colors, not your own curve or synergies.

### Live pick

**Reading the pack**

- **Watch Arena** is ticked from the start: each new pack appears by itself whenever Arena writes its log. A line beside it says
  whether the app is watching or cannot find Arena's log yet. Untick it to stop; the choice is remembered.
- **Read Arena log** reads it once. Both need Arena's Detailed Logs.
- Before a draft starts, the pack area says what will happen and where else to look (pasting a pack, or My Events for past drafts).
- **Paste pack / test manually** ranks a pasted pack, with optional picks so far.

**The pack in pictures**

The cards are shown as pictures, most recommended first; the number on each is its place. Until your colors are clear that is the best Score (in a close call, below, the safest one); after that, the best win rate in your colors. **Picture size** makes them larger or
smaller, and the size is remembered. Click a card to see it full size. Under each card:

| Line | Meaning |
|---|---|
| **All 57.2%** | its win rate when drawn, over all decks. Green or red: 1.5 points or more above or below the average card |
| **WR 55.7%** | the same in decks of your two colors (in bold, green or red once the order goes by it: then it is compared with the average card of those colors). Until you have two, or when it was not played there: in the colors it was drawn most |
| **Score +0.12 ±1.36** | what the default order ranks by until your colors are clear (with **Best win rate when drawn (all decks)** it shows **Value** without `±`). The `±` figure is the 95% range (`1.96 × SE`) of the card's **value only** — it does not cover mana/curve help or color penalty. At smaller card sizes it wraps onto two lines rather than cutting words |
| **On-color** ... | how the card fits your picks so far (below) |
| **Comes back: 65%** | picks 1–6 of a 14-card pack only (human 1-pick drafts with pick data): how often packs with this card at this pick still had it 8 picks later in 17Lands drafts (under 1% / over 99% at the extremes; hidden when fewer than 200 sightings, at picks 7+, in Quick Draft or Pick-Two Draft, or for pasted packs). In packs 2 and 3, for two-color nonland cards, the number adjusts when cards of those two colors came back more or less often than usual earlier in the same draft (with **WU open** / **WU taken** when the signal is clear, and full details on hover; requires at least 4 of the 6 return pairs of the previous pack). Information only — never changes card order |

A ⚠ on a win rate means fewer than 500 draws. For card values, Live pick shows the `±` range directly on the tile and names the rounded game count on hover and in the right panel when a card has fewer than 2,000 card-games (for example *"Few games: about 690 Sealed card-games in Bo1, so its value is pulled toward average"*).

**Your colors are clear**

From the 15th pick on, Live pick checks whether your picks show two colors: at least 4 cards of each, and no third color with more than half as many as the weaker of the two (lands do not count, a two-color card counts for both). Then a blue line above the pack says *"Your colors are clear: cards that fit Black-Red come first, by their win rate in BR decks."* and:

- The cards that fit both colors come first, the best **win rate in your colors** on top. A card can be fine in other colors and poor in yours: this is where you see it.
- A card with few games there is pulled toward the average, so it cannot come first by luck. Rest the mouse on a card to see the number, how many games it comes from, and the average card in those colors.
- Lands, cards of other colors and cards hardly anyone played in your colors follow, by Score. **Scores do not change**, and there are no close-call marks.
- When no card in the pack has a win rate in your colors, the line says so and the pack is ordered by Score. If a third color grows, the order goes back to Score.

The rate comes from every draft game of a deck with exactly your two main colors, Best of 1 and Best of 3, with or without a splash. The chart at the right counts one queue only and shows splash decks apart, so its number can differ by half a point or so. A set with only 17Lands pick files stays on Score.

In real games of six sets this picked better cards than Score, by about 0.4 points of win rate per draft, but the gain was uneven: about 1 point in two sets, close to none in the other four.

**Close call**

When the first cards are too close to separate, **the safest score comes first**: the card with the highest low end of its range (score minus the `±`). For example, −0.55 ±0.36 comes before −0.51 ±1.17: the second card has the better score by a hair, but the app hardly knows it, and little-known cards are on average worse than their score says. In 1.9 million real games of five sets this order put better cards first in all five. Only the cards of the close call trade places, the scores stay the same, and only the Score order does this.

While the order is by Score, Live pick also separates genuinely close top picks from cards whose range is simply wide because of few games:

- **Close call (thin mark):** cards close enough to the first card that they would still be too close to separate even with typical uncertainty. The line above the pictures says e.g. *"Close call: the first 2 cards are too close to separate, so the safest score comes first. Choose what your deck needs."* and puts a thin mark on those cards.
- **Too few games to judge (amber score line, no mark):** cards that only sit within range of the first card because of a wide uncertainty range (either that card's range, or the first card's own range). The top line names them with their 95% score range (or warns when the first card itself has too few games to judge), says so when the first card is not the one with the best score, and hovering the card shows the same plain-word range.

When the first card is clearly ahead, nothing is shown and the cards simply follow their score.

**One card in detail**

Rest the mouse on a card. The panel at the right shows its value and 95% range, its **Score range** (in Score order), how its score adds up, and its **win rate by deck colors**:

- The blue dot is the card's win rate when drawn, the grey dot the win rate of all decks of those colors.
- The number under each bar is how often it was drawn. Your own colors are in bold. **RG+** is a Red-Green deck with a splash.
- **Best of 1** uses Premier Draft games, **Best of 3** Traditional Draft games. The app picks the format of the draft it reads from
  Arena; if you click the other one, it stays for that draft.
- 17lands.com shows more games than its public files hold, so its numbers differ a little.

A win rate is not the card's value: it is also higher for cards that better players or stronger decks play. The model takes that out
for the **Value**, and does not use these win rates. They only set the order once your colors are clear.

**Color fit**

| Label | Meaning |
|---|---|
| **On-color** | all its colors are in your top colors (for a land: the mana it makes, or a basic it fetches) |
| **Partial / Splash** | shares at least one of your top colors but also needs, or makes, another |
| **Off-color** | none of its colors are in your top colors |
| **Colorless / Land** | a colorless spell or colorless utility land; fits any colors |

- Fit is read from the cost you actually pay: hybrid, Phyrexian and "prepare" cards included.
- Your top colors are the two where your picks have the most card value.
- Until your picks show two colors, a card is judged in the best color pair still open to you.
- Basic lands are never suggested.

**Order**

| Order | How it ranks |
|---|---|
| **Recommended: score, then my colors** (default) | by **Score** until your two colors are clear, then by win rate in your colors (above). The Score is the value, plus the card's average mana and curve help, plus any land adjustment, less a penalty for cards that do not fit your colors. In a close call the safest score comes first |
| **Best win rate in my colors** | the win rate in decks of your best two colors so far, from the moment your picks show two (before that, by Score). The recommended order switches to the same thing once your colors are clear; it was tested only from there on, and early on your colors can still change |
| **Best win rate when drawn (all decks)** | the win rate over all decks, without your colors; cards with few games are pulled toward the average. Not tested |

- **Mana and curve help:** measured from decks of the set by replacing one copy of the card with another card from the same deck (a basic land for a nonbasic land), so cards that smooth mana or fill the curve move up and ones that strain them move down. Your two colors still come from the plain card values. Hover a card to see how its score adds up. For a set calculated with an old version of the app, it is worked out once in the background; sets with pick data only do not have it.
- **The penalty grows with your picks.** It starts at 0 and is full after 14 picks: 4 points for an off-color card, 2 for a partly
  matching one. Early on the best card usually wins; later, an off-color card must be much better to come first.
- In simulated drafts, adding mana and curve help built better decks than ranking by value and color penalty alone, and real games
  agreed for decks holding helpful cards. Which card comes first in a close call (pack 1) and win rate in your colors (packs 2 and 3) were tested on real games. The Score order as a whole was not.
- **Your colors count, your curve does not.** No order looks at the rest of your deck. A version that did (it valued each card by the best deck from your picks so far) led to slightly weaker final decks when replayed on 400 real drafts of four sets, so it is not offered.
- Rest the mouse on the box, on a choice in it, or on the **?** beside it to read what each order does. Your choice is remembered; an order that is no longer offered (**Score only**, **Plain value**) becomes the recommended one.

**How lands are ranked**

A nonbasic land's value is measured against the basic it replaces; a spell's against the average played spell. So for ranking,
a land is moved down by half the value of a typical deck's weakest spell in that set and format (about 0.4 to 1 pp). In
simulated drafts this gave better decks than moving lands down by the full amount. The value shown is unchanged; rest the mouse on
the card to see the adjustment.

**Cards missing from a pack that comes back**

From pick 9 of each round you see a pack again. Live pick then shows pictures of the cards the others took from it, best first, with a
count by color ("Taken: W 2 · U 1 · …"). They have their own **Picture size**. It hints at the colors drafted around you; it is not a
pick recommendation. It needs Arena's log, and shows only when the pack matches what you saw 8 picks earlier.

### Colors so far

The **Colors so far** button opens it beside Live pick: counts, colored pips, pip share, total and average value per color, and the list
of your picks. It is empty until you have picked cards.

## 7. My Events tab

Your own Sealed and Draft events, read from Arena's log and kept in a local journal. The app keeps a backup of the journal for each of the last
7 days it was used. If the file is ever damaged, your events come back from the newest good backup, and the tab says so.

> Arena keeps only its last few sessions of logs, so open this tab at least every few days. If the 17Lands client runs on your
> computer, the app also reads the event records in that client's log, which goes back about a week.

- **Summary on top:** events count, matches/games won–lost, win rate in color (green above 50%, red below 50%, grey at 50% or when no results are recorded yet), and your best color pair (most wins among pairs with at least 3 events shown). The summary updates with the Sealed/Draft and set filters.
- **Your stats** (button at the top) shows how you draft and build, for the events shown: a ring of the color pairs you played (each slice in its two colors) with their record and win rate, how often each color is in your decks and how often you splash (a spell of a third color and a basic land of it), and your results by event (record, win rate, trophies, average wins). Click an event in the list to go back to it. Bo1 / Bo3 at the top right is hidden on this tab: it lists all your events.
- **Event list:** one compact line per event with its set symbol, event name, date, and colored result badge. Arena Direct events count as Sealed.
- **Deck:** the deck and the rest of the pool in the Deck Builder's columns (by mana value, creatures on top, the basic lands as one line above; hover any card for a larger picture), with the plain text list one click away behind **Show as text**.
- **Pick by pick** (draft events): opens the draft's pick-by-pick review in one click — your pick, its value, the card Live pick's default order (**Recommended: score, then my colors**) puts first, your card's rank in that order, and its color fit. A grey row is a pick that scored 2 points or more below the first card.
- **Open in Deck Builder** sits at the top of the event details and loads the pool.

**Missing results**

- **Played on your phone?** The record still arrives: Arena sends it to your computer the next time you start it there. The
  picks of a draft made on the phone do not.
- **"End unknown" or "Result unknown"** means the event is over, but no log on this computer shows how it ended.

---

## 8. What the numbers mean

| Number | Meaning |
|---|---|
| **Game win rate** | Estimated chance of winning a game with this deck, for an average 17lands pilot, 50/50 play/draw, against the format's typical opponents. The 80% interval comes from the bootstrap refits of the model (model uncertainty, not luck). The scale is not centred on 50%: the average real deck of the format is shown next to it ("avg real deck"). |
| **Match win rate** (Bo3) | p²(3−2p), from the game win rate p. |
| **Score 0–100** | The average of two shares: how many of the decks 17lands users registered for this set and format it beats, and how many of the **best decks of other pools** it beats (the decks the app builds from 60 real pools of the set). The best deck of an ordinary pool beats nearly all players' decks, so the first share alone gave almost every built deck 90 or more. About 25 = the median 17lands deck, about 70 = the best deck of an ordinary pool, over 90 = the best deck of a very strong one. The line under the score shows both shares. In Sealed every nonland card counts at the low end of its range, so a deck that leans on little-known cards scores lower than another with the same win rate. Scores compare within one set only. A set without the best decks of other pools (built from draft pick files, or not worked out yet) shows the first share alone, and the line says so. |
| **Card quality 0–100** | The average value of the deck's nonland cards, ranked among the same two groups of decks. The number under it is the average itself, in points of game win rate per card. The score already contains it, together with mana, curve and lands. |
| **Value (pp)** | Change in game win rate from taking one copy of the card out (deck) or adding one (sideboard), holding the rest. "Above replacement" compares with the best sideboard replacement instead. The model has one value per card and format, not one per color pair; what changes with your deck is how well its mana casts the card. |
| **P(better) / P(best)** | The share of the model's bootstrap refits (16 by default; the tooltip says "15/16 refits") in which a swap helps, or a family's deck is the best. They step in 1/16 and are coarse, not probabilities of being right. |
| **Win-rate breakdown** | Percentage points of game win rate, applied from 50% one bar after the other. The model's log-odds are in the tooltips. |
| **Castable on time** | From the mana simulation. |
| **Less reliable** | The deck is outside the range of real decks. |
| **Low data** | The card has little play in the target format; its value leans on the Bo1 or draft estimate. |

The report states, out of sample, whether the model beats simple baselines (mean GIH WR of the deck) and how well calibrated it
is. Read it after updating a new set.

---

## 9. Layout

- **Panels:** drag the line with three small dots between two panels. Double-click it to go back to the default size.
- **Table columns:** drag the border between two column names. Double-click it to fit the column to its text. Right-click the column
  names for **Reset column widths**.
- Sizes and widths are remembered between sessions.
- The Sets tab shows the full path and note of each file inside **Technical details > Files**.

---

## 10. Install, updates and troubleshooting

*(The program, its folders, and its release zips are named `sealed_lab`.)*

### Install

Download `sealed_lab-X.Y.Z.zip` from the [Releases](https://github.com/DuckPato/sealed_lab/releases/latest) page.

**Windows**

1. Unzip it, for example to `C:\Tools\sealed_lab`.
2. Double-click **`run_windows.bat`**. The first run takes a few minutes: it installs Python and the app's packages, then puts a
   **sealed_lab** shortcut on your Desktop. *(If Windows warns you: More info > Run anyway.)*
3. From then on, open the app from the shortcut.

**Ubuntu**

1. Unzip it, for example to `~/sealed_lab`, open a terminal in that folder, and run `bash run_linux.sh`. The first run installs
   `uv`, Python, and the app's packages, then adds **sealed_lab** to your app menu.
2. From then on, open the app from the menu.
3. If Qt reports a missing library: `sudo apt install libxcb-cursor0`.

### Arena's Detailed Logs

**Live pick**, **My Events**, and **Import from Arena log** read MTG Arena's log files (`Player.log` and older sessions) and local card database on your computer:

1. In MTG Arena, open **Options > Account**.
2. Tick **Detailed Logs (Plugin Support)**.
3. **Restart Arena** so it starts writing detailed logs.

### Updates

The app checks for signed updates on startup and every 3 hours (no GitHub account or token needed), or anytime via **Help > Check
for updates…**. To stop the automatic check, untick **Help > Check for updates automatically**.

1. **Update now** downloads the new version with its ready-made sets (about 270 MB) and checks it against the project's signing key.
2. **Update and restart** closes the app, replaces its files and opens the new version. If something goes wrong, the previous version comes back.

Your events, your settings and the sets you calculated stay as they are (in `%LOCALAPPDATA%\sealed_lab` on Windows, `~/.sealed_lab` on Ubuntu).
The app deletes the download of a finished update by itself. Details: [SECURITY.md](SECURITY.md).

### Something went wrong?

| Problem | Fix |
|---|---|
| Update check fails | Check your internet connection, then use **Help > Check for updates…** |
| App does not start | Run `run_windows.bat` (Windows) or `bash run_linux.sh` (Ubuntu) again |
| A set asks for an **Update** you do not want | On the bar at the top: **Details > Don't ask again for these**. The set keeps working as it is |
| An error message | **Help > Open the error log**, or check `%LOCALAPPDATA%\sealed_lab\logs\` (Windows) or `~/.sealed_lab/logs/` (Ubuntu): `errors.log`, `update.log` |
