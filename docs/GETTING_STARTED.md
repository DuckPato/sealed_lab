# Getting started with Limited Lab

Welcome to **Limited Lab**, a desktop app for Magic: The Gathering Arena **Sealed** and **Draft**. It turns [17Lands](https://www.17lands.com/public_datasets) public game data into deck builds, set reports, live draft rankings, and a searchable deck library.

Haven't installed it yet? Follow the 3 steps in [README.md](../README.md#get-started-in-3-steps) first. For every setting and number in detail, see [GUIDE.md](GUIDE.md).

---

## Quick tour: one switch and six tabs

At the top left sits the **Sealed | Draft** switch. It flips **Report** and **Deck Builder** between Sealed and Draft, and sets the starting view of **Format Discovery**.

| Tab | What you use it for |
|---|---|
| **Sets** | See ready-made sets, add older sets, or update when 17Lands releases fresher data. |
| **Report** | Read a plain-English breakdown of what wins in the set. |
| **Deck Builder** | Paste or import a pool, build the top decks, edit cards live, and test opening hands. |
| **Draft Assistant** | Rank live draft packs (**Live pick**), track **Colors so far**, and browse the **Pick list**. |
| **Format Discovery** | See which archetypes are strong and popular, how each one is built and how it changes week by week, how a card does in each pair, search real 17Lands decks, and compare Sealed vs Draft. |
| **My Events** | Keep a private local journal of your Arena runs with a pick-by-pick draft review. |

**Handy shortcuts:** hover any number for a plain-English tooltip. Drag the divider between panels to resize them, and click **Night / Day** in the top-right corner to switch themes.

---

## Step 1: Pick a set on the Sets tab

The newest sets come ready-made and show **Ready** right away — no download needed. To add an older set, open **Show N more sets** and click **Add**. When fresher 17Lands data arrives, an **Update** button appears in the row and at the top of the window.

![Sets tab showing Star Trek (TRK) ready to use with game counts and top cards](showcase/sets_ready.png)

*Want draft-specific deck builds too, or curious how brand-new pick-only sets work? See [GUIDE.md — Sets and Calculating a set](GUIDE.md#1-sets-tab).*

---

## Step 2: Build and edit a deck in Deck Builder

Export your pool from MTG Arena and paste it into **Deck Builder**, or click **Import from Arena log**. Limited Lab detects the set automatically. Choose **Bo1** or **Bo3** and click **Build best decks**.

You get one tab for each top deck family the data cannot clearly separate. Drag or double-click any card to move it between your deck and sideboard, and watch the win-rate estimate, curve, and mana warnings update right away. Use the **Basics** strip to adjust lands, **Sample hand…** (`Ctrl+H`) to deal practice opening hands, and **Copy Arena export** when you are ready to play.

![Deck Builder showing a built Star Trek (TRK) White-Black Sealed deck, sideboard, basic lands, and live win-rate estimate](showcase/sealed_builder.png)

*Tip: flip the top-left switch to **Draft** to build from a drafted pool, or open **More > Pool trainer** to practice building blind on real 17Lands Sealed pools.*

---

## Step 3: Check card numbers and mana details

Click **Details (as generated)** inside any built deck tab to inspect every card's value, how reliably your mana casts it on time, simulated mana screw/flood and mulligan rates, and how the deck's win rate breaks down across cards, curve, and mana.

![Deck Builder Details tab showing per-card values, castability, mana simulation, and win-rate breakdown](showcase/builder_details.png)

---

## Step 4: Read what wins in the Report tab

Open **Report** before your first event in a set. The written **Summary** gives the headlines first; click any line to jump straight to its section, or use the list on the left.

In **Sealed** mode, scroll through **Color pairs**, **Cards** (underrated gems and overrated traps — hover any name to see the card), **Archetypes**, **Deck shape**, and **Splash fixers**. Whenever you have a pool loaded in Deck Builder, a **For your pool** section appears near the top and marks your cards with ★. Open **More > Cheat sheet…** for a printable one-page guide.

![Report tab showing Star Trek (TRK) Sealed color pairs and splashes with How sure badges](showcase/set_report.png)

---

## Step 5: Check Pool luck and switch to Draft mode

Further down the Sealed report, **Pool luck** shows how much opening a stronger or weaker Sealed pool shifts win rate compared with player skill, alongside **Splash economics**.

Flip the top-left switch to **Draft** to read the Draft report sections: **Draft: value** (cards drafted earlier or later than their strength), **Draft: colors** (how quickly drafters lock into two colors), and **Draft: Diamond+** (where top-rank drafters disagree with the table).

![Report tab showing Pool luck across fifths of Sealed pools and Splash economics](showcase/report_pool_luck.png)

---

## Step 6: Rank live packs in Draft Assistant

During a draft, open **Draft Assistant > Live pick** and click **Read Arena log** (or tick **Auto-watch Player.log**). You can also open **Paste pack / test manually** to test any pack without Arena running.

Cards appear as pictures, highest-scored first. Under each card you see its win rate (overall and in your colors), its **Score ±** range, its color fit, and — in picks 1 to 6 of a human draft — **Comes back**, showing how often it wheels 8 picks later. When top cards are too close to separate, a **Close call** banner appears so you can pick for your curve or synergy. From pick 9 on, cards taken by the table are shown too when reading Arena's log.

![Draft Assistant Live pick showing a Star Trek (TRK) pack ranked as real cards with Score ranges, Comes back, Close call, and card detail chart](showcase/draft_live_pick.png)

*When the draft finishes, click **Open in Deck Builder** at the top right to build your deck immediately.*

---

## Step 7: Track your Colors so far

Click **Colors so far** inside **Draft Assistant** to see your drafted cards summarized by color — card counts, mana pips, pip share, total and average value per color, and your full pick history.

![Draft Assistant Colors so far showing card counts, mana pips, values per color, and picks made](showcase/draft_colors.png)

---

## Step 8: Browse the full set Pick list

Open **Pick list** to search and sort every card in the set by strength, average pick (**ATA**), how often players take it early, mid, or late, its **Wheel %**, and whether the table drafts it earlier or later than its strength suggests.

![Draft Assistant Pick list table showing card values, average pick, taken-when-seen bands, and wheel rates](showcase/draft_pick_list.png)

---

## Step 9: Spot pair specialists in Format Discovery

Open **Format Discovery > Card relations > Cards by color pair** and pick a two-color pair. Higher cards perform above the pair's average; cards further right perform better in this pair than in their other pairs.

Hover any card to read its numbers, click to pin it, or **Ctrl+click** up to four cards to compare them across every color pair. Use the buttons at the top to switch to **Sealed vs Draft** or **Pair specialists**.

![Format Explorer Cards by color pair showing Star Trek (TRK) White-Red cards with Captain Jean-Luc Picard and U.S.S. Enterprise-A compared side by side](showcase/format_explorer.png)

---

## Step 10: Search real 17Lands decks

Switch to **Deck Search** inside **Format Discovery** (or click **Find decks with this card** from the chart). Type a card name, filter by **All / Sealed / Draft**, colors, trophy runs, or rank, and click any run to inspect its full deck. Click **Open in Deck Builder** to edit it, or **Show draft** to step through how that player drafted it when pick data is available.

![Format Explorer Deck Search showing Star Trek (TRK) matching decks, Corpus insights by color pair, and a selected deck](showcase/deck_search.png)

---

## Step 11: Keep a private journal in My Events

Open **My Events** and click **Refresh from Arena log** during or right after an event. Limited Lab saves your Sealed and Draft runs locally (records, decks, and pick-by-pick draft reviews) before Arena clears its old logs after a few days.

- Click **Open in Deck Builder** to re-examine any past pool.
- Click **Picks** on any draft to review every pack next to Live pick's top recommendation.
- Everything is stored strictly on your computer and never sent anywhere.

---

## Turning on Arena's Detailed Logs

**Live pick**, **My Events**, and **Import from Arena log** read MTG Arena's local log file (`Player.log`). To enable it once in MTG Arena:

1. Open **Options > Account**.
2. Tick **Detailed Logs (Plugin Support)**.
3. **Restart Arena** so it begins writing detailed logs.

Open **My Events** every few days so Limited Lab saves your runs before Arena rotates its old logs. Your logs and events never leave your computer.

---

## Reading the numbers

- **Points of win rate:** how many percentage points a copy adds or removes compared with an average card for an average player (for example, `+1.5` means roughly 1.5 points higher game win rate per copy).
- **Ranges and How sure?** Narrow ranges and **Strong** badges mean plenty of games; wide ranges and **Weak** badges mean more uncertainty. If a range crosses zero, the difference is not clear.
- **Guide, not a rule:** Report tables and Format Discovery describe what happened in 17Lands games. Live pick ranks cards by strength, typical mana/curve help, and your colors — it cannot see your personal curve or synergies, so a lower-ranked card can still be the right pick for your deck.

---

## Where to go next

- [GUIDE.md](GUIDE.md) — full reference for every tab, setting, shortcut, and metric.
- [How it works](HOW_IT_WORKS.md) — technical look at how the models and Deck Builder are built and verified.
- [CHANGELOG.md](CHANGELOG.md) — what changed in each release.
- Check for signed updates anytime under **Help > Check for updates…**.
