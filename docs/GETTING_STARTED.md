# Getting started with Limited Lab

Welcome to **Limited Lab**, a desktop app for Magic: The Gathering Arena **Sealed** and **Draft**. It turns [17Lands](https://www.17lands.com/public_datasets) public game data into deck builds, set reports, live draft rankings, and a searchable deck library.

Haven't installed it yet? Follow the 3 steps in [README.md](../README.md#get-started-in-3-steps) first. For every setting and number in detail, see [GUIDE.md](GUIDE.md).

---

## Quick tour: six tabs

**Report**, **Deck Builder** and **Format Discovery** each have a **Sealed / Draft** dropdown next to their title. The choice is shared: pick Draft in one and the others show Draft too.

| Tab | What you use it for |
|---|---|
| **Sets** | See ready-made sets, add older sets, or update when 17Lands releases fresher data. |
| **Report** | Read a plain-English breakdown of what wins in the set, for Sealed or Draft. |
| **Deck Builder** | Paste or import a pool, build the top decks, edit cards live, and test opening hands. |
| **Draft Assistant** | Rank live draft packs (**Live pick**) and track your **Colors so far**. |
| **Format Discovery** | See which archetypes are strong and popular, how each one is built and how it changes week by week, how a card does in each pair, which decks play a card and which leave it out, search real 17Lands decks, compare Sealed vs Draft, and **Ask** a question in plain English to get a chart. |
| **My Events** | Keep a private local journal of your Arena runs with a pick-by-pick draft review. |

**Handy shortcuts:** hover any number for a plain-English tooltip. Drag the divider between panels to resize them, and click the half-filled circle in the top-right corner to switch between light and dark colors.

---

## Step 1: Pick a set on the Sets tab

The five newest sets come ready-made, for Sealed and Draft, and show **Ready** right away: no download, no calculation. To add an older set, open **Show N more sets** and click **Add**. When 17Lands publishes something newer than a set was made from, an **Update** button appears in its row and at the top of the window; you can also wait for the next version of the app, which brings newer ready-made sets.

![Sets tab showing Star Trek (TRK) ready to use with game counts and top cards](showcase/sets_ready.png)

*Adding a set yourself and want draft-specific deck builds too, or curious how brand-new pick-only sets work? See [GUIDE.md — Sets and Calculating a set](GUIDE.md#1-sets-tab).*

---

## Step 2: Build and edit a deck in Deck Builder

Click **Open my latest pool from Arena**, or export your pool from MTG Arena and paste it into the box. Limited Lab detects the set automatically. Choose **Bo1** or **Bo3** at the top right and click **Build best decks**. Playing Arena Direct or a Qualifier Play-In? In sets with enough of those games, **Event** under the set name builds for them.

You get one tab for each top deck family the data cannot clearly separate. Drag or double-click any card to move it between your deck and sideboard, and watch the win-rate estimate, curve, and mana warnings update right away. Each pile has its own **Sort** button. Use **−** and **+** beside **Basics** to adjust lands, **Sample hand…** (`Ctrl+H`) to deal practice opening hands, and **Copy Arena export** when you are ready to play. **Why this deck**, in the panel on the right, shows step by step what makes the deck better or worse than the average one, and one line tells you whether it is a fast or a slow deck.

**Reading the score:** 0 to 100, compared with players' decks *and* with the best decks of other pools of the set. About 25 is a typical player's deck, about 70 the best deck of an ordinary pool, and over 90 the best deck of a very strong one. So 60 is a good deck, not a bad mark.

![Deck Builder showing a built Star Trek (TRK) Black-Green Sealed deck, sideboard, basic lands, and live win-rate estimate](showcase/sealed_builder.png)

![Deck Builder with a Reality Fracture (FRA) Arena Direct pool: Event is set to Arena Direct / Qualifier, and the run ends at 7 wins or 2 losses](showcase/event_choice.png)

**Choosing your colors:** above the deck, press the colors you want and then **Build** for the best deck with only those, or press **All color pairs** to see the best deck of all ten pairs side by side. **Open** puts one on the screen, and **Undo** brings the last deck back.

![The best deck of each of the ten color pairs of a Star Trek (TRK) Sealed pool, with win rates](showcase/color_pairs.png)

**How the cards fit together**, also in the panel on the right, compares your deck with what other players do: cards that go well with the rest, cards most players leave out of such a deck, sideboard cards they would play, and the nearest real decks with their records. In a drafted deck the win rate counts how well the cards fit; in Sealed it is information only.

![How the cards fit together for a drafted Star Trek (TRK) White-Blue deck, with the nearest real decks](showcase/deck_fit.png)

*Tip: pick **Draft** in the Deck Builder's **Sealed / Draft** dropdown to build from a drafted pool (the button then reads **Open my latest draft from Arena**), use **More > Import MTGO deck…** for a Magic Online deck, or open **More > Pool trainer** to practice building blind on real 17Lands Sealed pools.*

---

## Step 3: Check card numbers and mana details

Click **Details (as generated)** inside any built deck tab to inspect every card's value, how reliably your mana casts it on time, simulated mana screw/flood and mulligan rates, and how the deck's win rate breaks down across cards, curve, and mana.

![Deck Builder Details tab showing per-card values, castability, mana simulation, and win-rate breakdown](showcase/builder_details.png)

---

## Step 4: Read what wins in the Report tab

Open **Report** before your first event in a set. The written **Summary** gives the headlines first; click any line to jump straight to its section.

![Report tab showing the Star Trek (TRK) set at a glance and the written Summary](showcase/report_summary.png)

The other sections start folded: click a title, or a name in the list on the left, to open one. In **Sealed** they include **Color pairs**, **Cards** (underrated gems and overrated traps: hover any name to see the card), **Archetypes**, **How they win**, **Deck shape**, and **Splash fixers**. Whenever you have a pool loaded in Deck Builder, a **For your pool** section appears near the top and marks your cards with ★. Open **More > Cheat sheet…** for a printable one-page guide.

![Report tab showing Star Trek (TRK) Sealed color pairs and splashes with How sure badges](showcase/set_report.png)

---

## Step 5: Check Pool luck and switch to Draft mode

Further down the Sealed report, **Pool luck** shows how much opening a stronger or weaker Sealed pool shifts win rate compared with player skill, alongside **Splash economics**.

Pick **Draft** in the Report's **Sealed / Draft** dropdown to read the Draft report sections: **Draft: value** (cards drafted earlier or later than their strength), **Draft: colors** (how quickly drafters lock into two colors), and **Draft: Diamond+** (where top-rank drafters disagree with the table).

![Report tab showing Pool luck across fifths of Sealed pools and Splash economics](showcase/report_pool_luck.png)

---

## Step 6: Rank live packs in Draft Assistant

During a draft, open **Draft Assistant**. **Watch Arena** is ticked from the start, so each new pack appears by itself (**Read Arena log** reads it at once). You can also open **Paste pack / test manually** to test any pack without Arena running.

Cards appear as pictures, best score first. Under each card you see its win rate (overall and in your colors), its **Score ±** range, its color fit, and — in picks 1 to 6 of a human draft — **Comes back**, showing how often it wheels 8 picks later. When top cards are too close to separate, the safest score (the highest low end of its range) comes first and a **Close call** banner appears, so you can pick for your curve or synergy. Once your two colors are clear (in pack 2 at the earliest), the cards that fit them are ordered by their win rate in decks of those colors, and a blue line above the pack says so. The **Order** box also offers **Best win rate in my colors** and **Best win rate when drawn (all decks)**; rest the mouse on the **?** beside it to read what each does. From pick 9 on, cards taken by the table are shown too when reading Arena's log.

![Draft Assistant Live pick showing a Star Trek (TRK) pack ranked as real cards with Score ranges, Comes back, and card detail chart](showcase/draft_live_pick.png)

![Live pick at the first pick of pack 2 with clear Black-Green colors: a blue line says the order goes by win rate in BG decks, and each fitting card shows it in bold](showcase/draft_your_colors.png)

*When the draft finishes, click **Open in Deck Builder** at the top right to build your deck immediately.*

---

## Step 7: Track your Colors so far

Click **Colors so far** at the top right of **Draft Assistant** to see your drafted cards summarized by color — card counts, mana pips, pip share, total and average value per color, and your full pick history.

![Draft Assistant Colors so far showing card counts, mana pips, values per color, and picks made](showcase/draft_colors.png)

---

## Step 8: See which decks win on the Meta map

Open **Format Discovery**. The **Meta map** shows every color pair as a circle: further right means it wins more often than the average deck in the hands of equally good players, higher up means more people play it. The bar through a circle is its 95% range, and a hollow circle means the difference could be luck.

Click a circle to open that archetype's profile (its curve, its key cards, what its winning decks do differently), and **Over time** to see how the format changed week by week. **Sealed / Draft**, next to the title, chooses which games you look at.

![Format Discovery Meta map showing Star Trek (TRK) Premier Draft color pairs by win rate and share of decks](showcase/meta_map.png)

---

## Step 9: Compare cards by color pair

Open **Format Discovery > Card relations > Cards by color pair** and pick a two-color pair. Higher cards perform above the pair's average; cards further right perform better in this pair than in their other pairs.

Hover any card to read its numbers, click to pin it, or **Ctrl+click** up to four cards to compare them across every color pair. **Pair specialists**, beside it, lists the cards that depend most on the pair, and **Sealed vs Draft** the ones that change most between the two.

![Format Discovery Cards by color pair showing Star Trek (TRK) White-Red cards with Captain Jean-Luc Picard and U.S.S. Enterprise-A compared side by side](showcase/format_explorer.png)

---

## Step 10: Find the cards that need the right deck

**Card relations > When to play it** shows what the decks that play a card have in common. Look a card up before you put it in your deck: *Assault Drone* is played by 2% of the decks with hardly any artifact creatures and by 98% of the decks full of them. Rest the mouse on a card to see how often it is played by the exact number. The Deck Builder leaves such a card out of decks that do not suit it.

![Format Discovery When to play it showing the Star Trek (TRK) cards with the strongest reasons, what each goes with, and how often it is played with few and with many](showcase/when_to_play.png)

**Card relations > Theme cards** lists the cards whose text counts on a kind of card, such as *Locutus, the One Who Speaks* on artifact creatures. **Worth it from** says how many of that kind your deck needs before the card beats an average one; **With few** and **With many** say what it gains or loses at each end. For drafted decks the Deck Builder takes this into account, in the sets where it proved right on later games.

![Format Discovery Theme cards showing Star Trek (TRK) cards, the kind of card each counts on, and its worth with few and many](showcase/theme_cards.png)

---

## Step 11: Ask your own question

Open **Ask** and type a question about the set in plain English, for example:

- *graph win rate of Conquest Mission against number of artifacts in deck*
- *win rate with and without Locutus by number of artifacts*
- *best 10 red commons* or *worst rares in UR decks*
- *how many creatures do decks play*
- *popularity of color pairs over time*

**Read as** shows how the app understood you, the bold line says what the chart means, and the buttons under it offer the next question, such as the same chart **At equal player skill**. Everything is worked out on your computer. It understands a fixed set of words, not every sentence: [the guide lists them](GUIDE.md#ask).

![Format Discovery Ask page showing win rate with and without Locutus by number of artifacts in Star Trek (TRK) Premier Draft](showcase/ask.png)

---

## Step 12: Search real 17Lands decks

Switch to **Deck Search** inside **Format Discovery** (or click **Find decks with this card** from the chart). Type a card name, open **Filters** to choose the Sealed and Draft events, colors, trophy runs, or rank, and click any run to inspect its full deck. Click **Open in Deck Builder** to edit it, or **Show draft** to step through how that player drafted it when pick data is available.

![Format Discovery Deck Search showing Star Trek (TRK) matching decks, Corpus insights by color pair, and a selected deck](showcase/deck_search.png)

---

## Step 13: Keep a private journal in My Events

Open **My Events** and click **Refresh from Arena log** during or right after an event. Limited Lab saves your Sealed and Draft runs locally (records, decks, and pick-by-pick draft reviews) before Arena clears its old logs after a few days. Click **Your stats** to see the color pairs you play (with their record), how often you splash, and your results by event.

- Click **Open in Deck Builder** to re-examine any past pool.
- Click **Pick by pick** on any draft to review every pack next to Live pick's top recommendation.
- Everything is stored strictly on your computer and never sent anywhere. The app keeps a backup of the journal for each of the last 7 days you used it.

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
- **Guide, not a rule:** Report tables, Format Discovery and Ask describe what happened in 17Lands games, not why: better players or better cards can be behind a difference. Live pick ranks cards by strength, typical mana/curve help, and your colors — it cannot see your personal curve or synergies, so a lower-ranked card can still be the right pick for your deck.

---

## Where to go next

- [GUIDE.md](GUIDE.md) — full reference for every tab, setting, shortcut, and metric.
- [How it works](HOW_IT_WORKS.md) — technical look at how the models and Deck Builder are built and verified.
- [CHANGELOG.md](CHANGELOG.md) — what changed in each release.
- Check for signed updates anytime under **Help > Check for updates…**.
