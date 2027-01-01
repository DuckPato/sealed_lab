# Changes

What each release changed, newest first. The app offers a new release at start and every 3 hours while it is open
(from 0.1.5 on); this page is also the text of each release on GitHub.

## 1.6.0 (2027-01-01)

The Deck Builder judges a drafted deck as a whole, and you can choose its colors or compare all ten color pairs.

- **Drafted decks are judged as a whole.** Until now a card had the same value in every deck, apart from themes, curve and mana. The Deck Builder now also knows which cards go together, learned from
  what players with the same cards played and left in the sideboard, and which cards suit a fast or a slow deck. The games decide how much it counts. Tested with a rule written first at every step: on 600 real drafted pools of the five newest sets, the new decks are about half a point of win rate better (95% range 0.40 to 0.59), with 2 or 3 cards changed.
  **Why this deck** shows it as *Cards that go together*. Sealed decks are valued as before: there are too few Sealed games to show that it helps.
- **How the cards fit together**, a new section in the Deck Builder's side panel, for drafted and Sealed decks: cards that go well with the rest, cards most players leave out of such a deck, sideboard cards most
  players would play, and the five nearest real decks with their records.
- **Build a deck in the colors you choose.** In the Deck Builder, press the color buttons above the deck and then **Build**: the best deck of the pool with only those colors. Colorless cards are always considered, and
  a hybrid card counts for each of its colors (*The Duras Sisters* is black in a black-green deck and red in a white-red one). The number of cards the colors can play is beside the button. It replaces
  *Rebuild around locks*; locking and excluding cards with a right-click still works.
- **All color pairs**, a new button beside it: the best deck of your pool in each of the ten color pairs, in one table with its win rate, the difference to the deck on the screen and how likely it is the best of
  the ten. **Open** puts a deck on the screen. It takes about one or two minutes, and the pairs appear as they are ready.
- **Fixed:** closing the app right after a build could leave an error in the log, because card pictures were still arriving.
- The five ready-made sets come with everything these need. For a set you calculated yourself, the first drafted deck you build takes about a minute longer, once, and the score's comparison decks follow in the background.

## 1.5.0 (2026-12-30)

The Deck Builder leaves cards out of decks that do not suit them, and a new page shows which decks play a card and which do not.

- **When to play it** (Format Discovery > Card relations): which decks play a card and which leave it in the sideboard, worked out from every Draft and
  Sealed event of the set. The strongest reasons are on top as pictures (*Assault Drone* is played by 2% of the decks with hardly any artifact creatures and by
  98% of the decks full of them), and any card can be looked up. Rest the mouse on one to see how often it is played by the exact number: *Cloak and Phaser* by 16%
  of the blue decks with 2 different lands and by 97% with 7 or 8. Tested with a rule written first on seven sets: the cards also won more when drawn in the decks that
  suited them, in every set. The five
  ready-made sets come with it; a set you calculate yourself needs a minute or two the first time.
- **The Deck Builder no longer suggests a card in a deck that does not suit it.** *Cloak and Phaser* was suggested in two-color decks with only basic lands. Where most
  players leave a card out, the builder now does too, in every deck and swap it suggests, Sealed and Draft: *Cloak and Phaser* needs at least 4 different lands, *Assault Drone*
  6 other artifact creatures. A line says what was left out and why, and a locked card is always played. Tested with a rule written first: in such decks these cards did
  1.9 points worse when drawn than the deck's three weakest cards, in the five newest sets. Card values and Live pick work as before.
  A text that names a few cards is counted by those: *H.M.S. Bounty* needs 1 Whale, *Dragonstorm Forecaster* 2 copies of *Dragonstorm Globe* or *Boulderborn Dragon*. A limit goes when a card's
  own win rates clearly contradict it. When the text does not plainly give the reason, there is a limit only if the win rates prove it: *Support Mission* needs 3 Doctors, *Class-F Shuttlecraft* has no limit.
- **The app finds cards that belong together by itself.** In **When to play it**, **Show** has two new lists. *Specific cards*: cards that players play when they have certain other
  cards, found from the decks without reading any text, such as *Rules of Acquisition* (11% without *Kobayashi Maru Scenario*, 98% with it). *To check*: what the app is not sure it understands, because it sees no reason in the
  text or because players and win rates disagree. Tested with a rule written first on 12 sets: none was found by chance, and the cards gained 1.0 point more when drawn next to their partners.

## 1.4.0 (2026-12-28)

Build for Arena Direct and Qualifier Play-In, and new Reality Fracture (FRA) and Star Trek (TRK) sets from 17Lands' newest files.

- **Arena Direct and Qualifier Play-In in the Deck Builder.** In sets with enough of those games (TRK and FRA), a Best of 1 Sealed pool gets an
  **Event** choice: *Sealed queue* or *Arena Direct / Qualifier*. The second uses a model made from those events' games alone, with a run that ends at 2 losses.
  A pool from one of these events selects it by itself. About 3 or 4 cards of the deck change. Tested with rules written first: the model predicts those games
  better in both sets; whether its decks win more could not be shown (+0.7 points of win rate, 95% range −0.3 to +1.6). The Sealed queue's decks do not change.
- **Reality Fracture (FRA) calculated again with 17Lands' newest files:** 553,000 drafted games instead of 478,000, the first 184,000 Arena Direct and Qualifier
  Play-In games, and the first turn-by-turn files. Card values moved little; the largest changes are Ajani Unrelenting in Sealed, from +5.4 to +6.4,
  and Identity Echo in Draft, from -2.2 to -3.7. The written summary in the Report is new: splashing no longer shows a clear cost in Best of 1. **How they win**
  and the opening-hand numbers now work for FRA. In Deck Search, the Arena Direct, Qualifier Play-In and Contender Draft decks of FRA are there too.
- **Star Trek (TRK)** has the new Event choice and 17Lands' first turn-by-turn files of its Sealed games: **How they win** and the opening-hand numbers now
  work for TRK too. Its card values are the same as before; in the summary, Humpback Whales joins the most overrated cards. The other three
  ready-made sets have no newer files.
- **A calculation that runs out of memory no longer sets new files aside.** The app blamed the new file and left it out until the next version. Now it stops, says
  that memory ran out, keeps the previous results, and **Calculate** works again once other programs are closed. Files set aside by mistake are used again after this update.
- **Ask** uses the right names for the Qualifier events.

## 1.3.0 (2026-12-27)

A new Star Trek (TRK) model from much more data, and Live pick that follows your colors.

- **Star Trek (TRK) calculated again with 17Lands' newest files:** 293,000 drafted games instead of 215,000, and 50,000 Best of 1 Sealed games
  instead of 48,000. Card values moved by about 0.2 points on average; the largest change is Captain Jean-Luc Picard, from +2.6 to +3.8. The
  written summary in the Report is new too. In Best of 1 Sealed, Black-Green still
  probably wins more than average; for Red-Green that is no longer certain. The other four ready-made sets have no newer files and stay the same.
- **Drafted TRK decks are valued without deck themes for now.** That part of the model (cards such as Locutus that count on a kind of card) must
  prove itself again with every calculation, on two halves of later games. This time it helped over all of them but not clearly enough on the
  first half alone, so it is off for TRK. **Theme cards** in Format Discovery still shows the numbers.
- **Live pick goes by win rate in your colors once they are clear.** The score has one number per card for all decks, so it could put a card first
  that does well elsewhere and poorly in your colors. From the 15th pick on, with at least 4 cards of each of your two colors and no real third
  one, the cards that fit both now come first by their win rate in decks of exactly those colors. A blue line above the pack says so, and each
  card says why it is where it is. Tested with a rule written first on real games of six sets: +0.36 points of win rate per draft, better in five of the
  six, but uneven (about 1 point in two sets, close to none in four). Scores do not change. **Pick by pick** in My Events and **Show draft** in Deck Search follow the new order. The same idea in the Deck Builder brought no
  reliable gain, so decks are built as before.
- **A simpler Order box in Live pick:** three choices with clear names instead of four: *Recommended: score, then my colors*, *Best win rate in my
  colors* (new: goes by it as soon as your picks show two colors) and *Best win rate when drawn (all decks)*. Rest the mouse on one, or on the **?**
  beside the box, to read what it does. *Score only* and *Plain value* are gone; if you had chosen one, you get the recommended order.
- **Updates no longer fill your disk.** Every update left its download in the app's data folder (about 270 MB each). The app now deletes the
  downloads of finished updates when it starts, including those that earlier versions left behind.

## 1.2.1 (2026-12-24)

The Deck Builder trusts well-known cards more, scores tell good decks from great ones, and each deck says how fast it is.

- **Scores look lower after this update, and that is intended:** the best deck of an ordinary pool now shows about 70 instead of 90 or more.
- **Deck Builder (Sealed): little-known cards count for less.** The builder looks for the best of thousands of decks, so it kept finding commons
  and uncommons that look good only because few games are known. It now compares decks with every nonland card at the low end of its 95% range,
  as Live pick does in a close call. Tested with a rule written first on 600 real pools of five sets, each judged by games the builder had not
  seen: +0.89 points of win rate per deck, better in all five sets, and 0.4 little-known commons and uncommons per deck instead of 1.0. Card
  values and win rates do not change, so deck #2 can show a slightly higher win rate than #1; a line then says why. Drafted decks are compared as before.
- **A score that tells good decks from great ones.** Nearly every built deck scored 90 or more, because the score only counted players' decks. It is
  now the average of two shares: players' decks beaten, and **best decks of 60 other real pools** beaten. The line under it shows both. In Sealed a
  deck that leans on little-known cards scores lower than another with the same win rate. Scores in **Deck Search** and **My Events** follow.
- **Card quality** (new number beside the score): the average value of the deck's nonland cards, ranked the same way.
- **Fast or slow deck:** the Deck Builder's side panel says how long games with your cards last and how much playing first is worth to such a deck.
  Fast decks gain more from it, but in the five newest sets even the slowest decks gained. Information only: no score or built deck uses it.
- **Report:** clicking a sentence of the summary could stop at the wrong spot on a busy computer. It now follows the page until it is laid out.
- **Deck Search keeps the set you chose.** Each time you came back to the app's window it looked for new files, and that put Deck Search back on the
  set at the top right and dropped your search.
- **Ready-made sets bring the new numbers along.** 17Lands has published nothing newer for the five sets, so their models are the same as in 1.1.1.
  A set you calculated yourself works them out once in the background, about 3 minutes, when you open it in the Deck Builder.
- Version 1.2.0 was never released: the Deck Search error above turned up in its last tests. Everything in it is here.

## 1.1.1 (2026-12-24)

Live pick puts the safest card first when the top cards are too close to separate.

- **Live pick, close calls: the safest score comes first.** When the first cards are too close to separate, the default order now puts the card
  with the highest low end of its range first, instead of the highest score. A card with few games is pulled toward the average, so a weak
  card nobody plays could stand above well-known ones (Star Trek: *Red Alert!* −0.51 ±1.17 above *Tenacious Drone* −0.55 ±0.36). Tested
  with a rule written first on 1.9 million real games of five sets: better first cards in all five, +0.46 points of win rate over the first
  eight picks (+0.27 with early scores on later drafts). Only the cards of the close call trade places, no score changes, and **Pick by pick**
  and **Show draft** follow the same order, so a draft you already reviewed can now name another first card.
- **The close-call line says so:** it names the order it used, and tells you when the first card is not the one with the best score.
- **Ready-made sets are the same as in 1.1.0:** 17Lands has published nothing newer for the five sets, so there is nothing to calculate again.

## 1.1.0 (2026-12-22)

Ask questions in plain English, cards that need the right deck, a calmer look, and ready-made sets that stay ready.

- **Ready-made sets no longer ask for an update they do not need:** the app offered to download and calculate every ready-made set, although
  nothing on 17Lands was newer, because it looked for the 17Lands files on your disk. It now compares 17Lands' files with the ones the set was
  made from, and shows **Update** only when 17Lands really has something newer. If you started such an update and stopped it, the set is
  **Ready** again.
- **Updating the app brings every ready-made page:** a set whose model had not changed kept its old files, so the pages a release added
  (Format Discovery, Pool luck, come-back numbers) were missing or worked out on your computer. They are now installed with the update.
- **Ready-made sets come with their draft models**, all five of them (before, only Star Trek), so drafted decks are scored with Draft games
  and use the deck themes below without a calculation. An update of such a set keeps them.
- **Ask** (Format Discovery): type a question in plain English, such as *graph win rate of Conquest Mission against number of artifacts in deck*,
  and get the chart from the set's 17Lands games, with what it shows in one sentence, the 95% range and the numbers in a table. It
  understands cards (part of the name is enough), kinds of cards, colors, lands, rank, play or draw, weeks, formats, comparisons and lists
  such as *best 10 red commons*, always shows how it read the question, and offers the next questions as buttons. It works
  on your computer only: no account, no internet.
- **Cards that need the right deck:** a lord like *Locutus, the One Who Speaks* ("Artifact creatures you control get +1/+1") is worth more the
  more artifact creatures the deck has. The app now reads from the card texts which cards count on which kind of card, and measures it: on
  average +0.7 points of win rate for every 5 more cards of the kind, in 1.8 million games of five sets, and it held in 523 thousand
  later Draft games. **Drafted decks** use it: the Deck Builder values such a card by the deck it is in, and "Why this deck" shows
  the **Deck themes** step. Each set tests it on its own later games first (Star Trek, Reality Fracture,
  The Hobbit and Secrets of Strixhaven pass; Marvel Super Heroes does not, and goes on without it). Sealed decks do not use it:
  there it was not clear enough. The ready-made sets include it; calculate a set of your own again, with **Also build draft models** ticked,
  to get it.
- **Theme cards** (Format Discovery > Card relations): the list of those cards, with what each is worth in a deck with few and with many of its
  kind, and from how many on it is better than an average card (Locutus: 8 other artifact creatures).
- **Deck building needs far less memory:** 1.9 GB instead of 10.7 GB on a 12-core computer, with the same decks and speed. If the computer
  runs out of memory in the middle of a build, the app finishes the build by itself instead of waiting forever.
- **A rare sudden close is fixed:** a page being worked out in the background could clear away old parts of the window from the wrong
  thread, which ended the app without a message. Only the window itself does that now.
- **Deck Builder, Split creatures toggle:** each pile has a **Split creatures** box beside its Sort button (it was inside the
  Sort menu): ticked, creatures and other spells in two rows; unticked, one group.
- **Card names to check:** the yellow box for names that are not exact card names says what happened ("Check 3 card
  names in your list"), lists what you pasted next to the card used, and its rows can no longer collapse out of sight;
  **Use these names** (was *These are right*) writes your choices into the list, *Leave it out* replaces *Remove this card*.
- **My Events cannot lose its history:** a journal file that is in use or damaged is never written over. The app keeps a backup of each
  of the last 7 days it was used, restores from it, and says so on the tab; an event it cannot read stays in the file.
- **Report opens sooner:** the numbers come first and the sections worked out from the pick files follow on their own, each saying that
  it is being worked out (one set showed an empty page for half a minute). A section that fails says so and is written to the error log.
- **Pages prepared ahead:** after a calculation, and for the set you have chosen, the slow pages (the Draft report, Format Discovery) are
  worked out in the background at low priority. It stops for a calculation or for a page you open.
- **When a color pays off (color commitment)** works for TLA, TMT and ECL: 17Lands' files lack the first pick of every draft there, and the app
  left those drafts out. The curve now starts at pick 2.
- **Drafted decks get their "Why this deck":** the Deck Builder now compares a drafted deck with the average real deck of its queue
  (win rate, and what each card and the mana add). The box was always empty for drafted decks.
- **A calmer look on every tab:** panels stand out from a light grey page, buttons and boxes in a row have the same height and line up,
  every tab starts with its title and its choices on one row, thinner lines, and empty gaps are gone (above the Report, under the missing cards
  of the Draft Assistant, above Deck Search's results). Numbers have thousands commas everywhere.
- **Deck Builder, less repeated:** the number of each basic land and its − / + are beside the deck's title only; the pictures beside the
  sideboard are for double-click and dragging. The match win rate shows only for Bo3. The first page of a deck is called **Edit deck**.
- **Report:** in Draft the section list marked "About the numbers" at the top of the page; it marks the section you see.
- **Colors so far** (Draft Assistant): color names are no longer cut off in a narrow window, where Blue and Black looked the same.
- **Documentation:** every page was read again beside the app and brought up to date, with new pictures, and new steps for the Meta map, Theme
  cards and Ask. How it works now says plainly which mana simulator is in use.
- **Event names:** Arena Direct, Qualifier Play-In, Midweek Magic and other special queues are written out in words.
- **Deck Builder:** a list that is not 40 cards is no longer compared with the best build ("+68.5pp" for a whole pool); it says how many cards it has.
- **Help > Open the error log**, and problems the app works around are now written there too.
- The README and the security page say exactly what the app asks 17Lands' website for: the public list of data files, nothing else.

## 1.0.1 (2026-12-20)

- **Deck Builder, sorting per pile:** the deck and the sideboard each have their own **Group by**, **Then by** and **Split
  creatures** (remembered per pile), next to the pile they sort: for example the deck by mana value and the sideboard by color.
- **Deck Builder, cards stay where you put them:** drag a card to any column of its pile, or to the right for a new column; a
  card dragged from the other pile lands where it is dropped. The pile keeps your order until you press its new **Sort** button
  (or change how it is grouped). A column that mixes groups shows only its card count.
- **Deck Builder fixes:** dragging a card over the exact edge between two columns no longer shows an error; a deck of 8 to
  15 cards (while you move cards out) gets a score again instead of an error in the log.
- **My Events:** the deck and the rest of the pool are shown in the Deck Builder's columns (by mana value, creatures on
  top, the basic lands as one line above), view only, instead of rows of pictures.

## 1.0.0 (2026-12-19)

Limited Lab 1.0: every tab tidied so each one does its own job, and a few things added. Card values, the builder and the pick
advice are unchanged.

- **Sealed / Draft per tab:** the switch at the top left is gone. **Report**, **Deck Builder** and **Format Discovery** each have a
  **Sealed / Draft** dropdown next to their title; the choice is shared (pick Draft in one, the others show Draft too) and
  remembered. Reading a live draft or opening an Arena event still sets it for you.
- **One shared set and Bo1 | Bo3** at the top right of the tab bar, followed by Report, Draft Assistant, Format Discovery, Pool
  trainer and Deck Search's starting set. A pasted pool keeps the set detected from its cards and says so quietly ("This pool is
  HOB") when it differs. Bo1 | Bo3 is hidden on My Events, which lists all your events.
- **Sets tab:** only the set's data now, in plain words: which games it has and from when. Best cards by value left (card values
  are in the Report), and technical notes on the data moved under **Technical details**.
- **Report:** the set's main numbers as tiles first, then the Summary. Every section folds by its title; the first ones (and
  **For your pool**) start open, and what you open stays open until the app closes. The page is no wider than about 1,000 pixels,
  so the charts stay next to their text.
- **Deck Builder:**
  - A start page: **Open my latest pool from Arena** (or latest draft) and up to 8 **Recent pools** from My Events, one click each;
    pasting stays as **Or paste a pool**.
  - **More > Import MTGO deck…** opens a deck saved by Magic Online (`.dek` or `.txt`): its deck and sideboard become the pool,
    and the deck is scored as your build. A `.dek` file pasted into the box works too.
  - After a result, the strip keeps **Edit pool** and puts Copy pool, Import from Arena and Pool trainer under **More**.
- **Draft Assistant:** Live pick is the whole tab. **Watch Arena** is on from the start, with a line saying whether Arena's log was
  found, and before a draft the pack area explains what will happen. **Colors so far** opens beside Live pick with its button.
  The Pick list left (its set-wide statistics overlap Format Discovery and the Report's Draft sections), and the Order box lost
  "Color fit first": the default order already puts on-color cards first unless an off-color card is much better. If you had
  chosen it, Live pick uses the default.
- **Deck Search:** one row on top (card name, set, sort) and the rest under **Filters (N)**, which counts the filters you changed
  and has **Reset filters**. Events are grouped under **Sealed** and **Draft**, each with every event of the set and its own box,
  competitive events included. On opening, it already shows the best decks of the set.
- **My Events:**
  - **Your stats:** a ring of the color pairs you played (each slice in its two colors) with each pair's record and win rate, how
    often each color is in your decks, how often you splash (a spell of a third color and a basic land of it), and your results
    by event (record, win rate, trophies, average wins). It follows the Show and set filters.
  - A summary on top (events, won–lost, win rate in color, best color pair), a compact list with set symbols and colored result
    badges, and the deck as card pictures by mana value, with **Show as text**, **Pick by pick** and **Open in Deck Builder** at
    the top. The selected event's record keeps its color.
- **Day / night:** one plain light-or-dark symbol at the top right instead of the sun or moon with text, and switching is about
  three times faster (under a second with every tab open). View > Theme still has Same as the system.
- **Qualifier events ready:** when 17Lands publishes games of the Arena Championship Qualifier events (Qualifier Play-In,
  Qualifier Weekend Day 1 and 2, Limited Championship Qualifier drafts), the Sets tab offers them and Deck Search lists them by
  name. As with Arena Direct, the Sealed ones are shown, never used by the card values; the drafts go through the same check as
  the other extra draft events. So far 17Lands has published them only for TRK (Qualifier Play-In Sealed).
- The data is the same as in 0.2.17: no new 17Lands files since then.

## 0.2.17 (2026-12-18)

- **Format Discovery** replaces the Format Explorer tab (information only; the model, the builder and the pick advice are unchanged):
  - **Meta map:** every archetype by how it wins against the format's average deck (players of the same skill) and how popular it
    is, with ranges, sorted into popular / niche and strong / weak only when the numbers are clear.
  - **Archetypes:** one archetype's deck structure, core, signature and best cards, cards that lose value, what winning decks do
    differently, how it wins, its sub-archetypes when the data shows them, and its week-by-week share and effect. The Report's
    archetype blocks link here.
  - **Card relations:** a card's effect in each color pair, the cards it is most often played with, and whether any pair with it
    does better than the two cards on their own (with a plain note when no pair stands out, the usual case).
  - **Over time:** share and effect week by week, with each week's player skill, rising / falling / steady verdicts and the cards
    whose play rate changed most.
  - Draft (Premier Draft), Sealed Bo1 and Sealed Bo3 are never mixed. No matchup table: 17Lands records only the colors an
    opponent showed, which depends on how long the game lasted.
  - Made to read at a glance: each page opens with a short line and an ⓘ for the details, key numbers as tiles, bars instead
    of number columns, card pictures in the card lists, and week-by-week lines.
  - Works for every set: when a set has no Draft model (the Sets tab's "Also build draft models" is off), Draft pages use the
    games themselves, with a note on how to get the full numbers.
- **Ready-made sets** (TRK FRA HOB MSH SOS): same 17Lands data as 0.2.16 (no new files), now with their Format Discovery pages
  ready to open.

## 0.2.16 (2026-12-17)

- **Live pick shows how sure each score is** (information only; the order of the cards is unchanged):
  - Every card shows its range under the picture, for example **Score +0.12 ±1.36**. A small ± means many games back the score; a
    large ± means the app knows little about the card, so its place in the pack is a guess. The range covers the card's own value,
    not the mana, curve and color adjustments.
  - The close-call line now separates two cases: cards that really are too close to separate, and cards that are only "close"
    because they have **too few games to judge**. Those are named with their range, for example "Too few games to judge: Dawn Bloom
    (score −1.2 to +1.5)", and their score is shown in amber.
  - Hover text says how many games a little-known card has ("Few games: about 690 Sealed card-games in Bo1, so its value is pulled
    toward average") instead of only "low data". The ⚠ on Live pick's score line is gone (the range says more); other tabs keep it.
- **Live pick: "Will it come back?"** (information only): at picks 1 to 6, each card shows how often it was still in the pack
  8 picks later in 17Lands drafts (**Comes back: 65%**). In packs 2 and 3, two-color cards adjust that chance when their colors came
  back more or less often than usual earlier in your draft, with **WU open** or **WU taken** when the sign is clear.
- **Live pick: "Close call"**: when the first cards are too close to separate, one line above the pictures says so, and those
  cards get a thin mark. Pick what your deck needs.
- **Report: "Pool luck"** (Sealed): how much more the best 20% of pools win than the weakest 20%, with equally skilled players
  (about 4 to 6 points in the newest sets), next to how much player skill matters. Shown when a format has at least 2,000 events.
- **Deck Search: "Show draft"**: for a drafted deck whose 17Lands pick file is on your computer, see how that player drafted it,
  pick by pick, with Live pick's choice beside theirs. Closing the window (also with Esc) never freezes the app.
- Pick list: the **Wheel %** hint says plainly that it is for a card seen at a pack's first pick.
- **Ready-made sets** (TRK FRA HOB MSH SOS): same 17Lands data as 0.2.15 (no new files), now with the come-back numbers and Pool luck.

## 0.2.15 (2026-12-15)

The first release after 0.2.13; version 0.2.14 was never published, and its changes are included here.

- **Sets tab with one button:**
  - One row per set with its symbol, full name, code, plain-word status (**Ready**, **Update available**, **Not added**, **Waiting**,
    **Downloading**, **Calculating**, **Failed**) and one button (**Update**, **Add**, **Cancel**, or **Try again** and **Details**).
    Ready-made sets show **Ready** until new data is available, and sets not yet added stay folded under **Show N more sets**.
  - **Update** and **Add** download what is missing (showing the size first, skipping brand-new optional draft pick files by default),
    take the files in and calculate the set in one click. **Cancel** works at every step, keeping the previous model working and
    finished downloads on disk so **Try again** picks up where it left off. **Update all** appears only when two or more added sets
    have updates.
  - The top **New 17lands data** strip is now one sentence with **Update** (running the same one-click path), **Not now** and
    **Details** (the file checklist and **Don't ask again for these**).
  - The right-hand set panel puts games, dates, best cards, warnings and **Open report** first; model statistics and the file list
    move unchanged into a closed **Technical details** section.
  - The data folder sits on one quiet line with **Folder…** (**Change folder…**, **Open folder**, **Look for new files**);
    **Calculate again**, **Choose folder for this set…**, **Remove set…**, **Advanced** and **Log** sit under **More**.
- **Cleaner shared look across tabs:**
  - Set lists, dropdowns and headings show each set's symbol, full name and code. The names and symbols come from Scryfall once and
    are kept on your computer; without internet a set shows its code in a small frame.
  - Progress bars and Cancel buttons appear only while something is running.
  - Less used buttons moved under a **More** button. Report: **Recalculate report**, **Cheat sheet…**, **Archetype dossier…** and
    **Export…**. Deck Builder: **Score only**, **Pool trainer** and **Live pick**.
  - My Events shows each record as a colored badge: green for more wins than losses, red for more losses, grey for even or unfinished.
- **Live pick now counts each card's mana and curve help** in its default order, now called **Score (recommended)** (was "Value minus
  color penalty"): a card's score adds its value, its average mana and curve help from decks of the set (spells and nonbasic lands),
  any land adjustment, and subtracts the growing color penalty. Your two colors still come from the plain values, and the plain value
  shown on every card stays unchanged; hover a card to see how its score adds up.
  - Adding mana and curve help built better decks in simulated drafts, and real games agreed for decks holding helpful cards (the pick
    order itself was not tested in real games).
  - My Events' pick-by-pick review uses the same default order. Sets calculated before this update work out the help once in the
    background the first time you open Live pick or My Events; ready-made sets include it.
- **The Draft Assistant follows the format of your draft.** When it reads your draft from Arena it switches to Best of 3 for a
  Traditional Draft and to Best of 1 for the others; before, it kept the last format you had chosen for the set. Click the other
  format to use it for the rest of that draft. On SOS, TDM and ECL, which have no Best of 1 card values, a Best of 1 draft now shows
  Best of 1 win rates.
- **From your draft to the Deck Builder in one click.** The Draft Assistant has a new button, **Open in Deck Builder**: it reads your
  picks from Arena and, after a full draft, starts building the best decks at once.
- **Copy pool:** a new button in the Draft Assistant and the Deck Builder copies your pool as text.
- **Day and night theme.** A Day / Night button at the top right changes the colors of the whole app at once; the choice is remembered.
  **View > Theme > Same as the system** follows Windows, as before.
- Fixed: in a window about 1,100 to 1,250 pixels wide, **My Events** could sit behind a small arrow. The 17Lands credit at the right now
  shortens first, so all tabs stay visible.
- Fixed: the report's heading "Splashes & fixed 3-color decks" was missing its "&".

## 0.2.13 (2026-12-14)

The first release after 0.2.11; version 0.2.12 was never published, and its changes are included here.

- **Live pick shows the pack as pictures**, most recommended first, instead of a table.
  - Under each card: its win rate when drawn (in all decks, and in decks of your colors), its score and its color fit.
  - Rest the mouse on a card to see its win rate by deck colors as a chart, next to the win rate of all decks of those colors.
  - The cards missing from a pack that comes back are pictures too.
  - A **Picture size** slider for each; the sizes are remembered.
  - New order "Win rate when drawn". The default order is still "Value minus color penalty".
  - The win rates come from 17Lands' public files (Premier Draft for Best of 1, Traditional Draft for Best of 3). The website has more
    games, so its numbers differ a little.
- **Live pick has a new default order, "Value minus color penalty".** Each card gets a score: its value, less a penalty when it does
  not fit your colors. The penalty starts at 0 and is full after 14 picks (4 points for an off-color card, 2 for a partly matching
  one), so a much better off-color card can still come first. The score is under each card.
  - Your colors are now the two where your picks have the most card value, not the most mana symbols.
  - In 1,000 simulated drafts on the five newest sets, its decks were 0.18 points better on average than those of "Color fit first"
    (range +0.12 to +0.24), and better in four of the five (slightly worse in FRA, within chance). The decks were scored by the model, not by real games.
  - "Color fit first" and "Plain value" are still in the Order box. If you had chosen "Plain value", it stays chosen.
  - My Events' pick review now compares your picks with this order.
- **Table columns you can resize:** drag the border between two column names on any table. The widths are remembered when you close
  the app. Double-click a border to fit the column to its text; right-click the column names for "Reset column widths".
- **Fixed: finished events shown as "In progress" on My Events.** The app read only Arena's last two sessions, so an event that
  ended in a session it did not read stayed open forever. It now also reads the older sessions Arena keeps and, when the 17Lands
  client is installed, the event records in that client's log. Events and draft picks that were missing are added too. An event
  that Arena no longer lists, and whose end is in no log, now says "end unknown" instead of "in progress".
- **Fixed: "Import from Arena log" in the Deck Builder** failed with an error.
- **Arena Direct events** on My Events are now shown as Sealed and get a model score.
- **Panels you can resize:** drag the line with three small dots between two panels. New on Format Explorer (chart and card
  panel; the card image grows with it), Report (section list), Live pick (missing cards and pack), Colors so far, My Events
  (deck, rest of the pool and details) and Sets (the bottom box, while the Log is open). Every divider now keeps its position
  when you close the app; double-click one to go back to its default size. The Deck Builder's card preview can be made smaller.
- **Live pick ranks nonbasic lands higher:** a land is still ranked lower than the value shown, because that value is measured
  against a basic land and not against a spell, but by only half as much as before. In 750 simulated drafts on the five newest
  sets, taking a land that this moves to first place gave a deck 0.21 points better on average (range +0.13 to +0.30). It helped
  in four of the sets and was slightly worse in SOS. Rest the mouse on a land to see the adjustment.
- **Help pages:** new pictures, and Getting started and the guide now cover all four Format Explorer pages.

## 0.2.11 (2026-12-11)

- **New Format Explorer page, Pair specialists:** single-color and colorless cards that do clearly better in some color pairs
  than in others. For each card: its best pair, how it did there, the gap over its other pairs (with its error), its weakest pair,
  and a certainty that takes into account that hundreds of cards are tested at once; 95% or more is marked "clear". Draft games
  come first, since pair results need many games; Sealed Best of 1 and Best of 3 are offered when the set has them. On TRK, 9 of
  229 cards are clear in Draft (Storied Veteran in Black-Red: +5.9 points over its other pairs); in Sealed none is yet.
- **Hover cards on Pair specialists and Sealed vs Draft:** rest the mouse on a row to see the card next to a small chart. On Pair
  specialists, one line per color pair with its games and a dot for the card's win rate beside the pair's usual one; the best and
  weakest pairs are colored when the card is a clear specialist. On Sealed vs Draft, the card's Sealed and Draft values with their
  error bars and the likely difference.
- **Fixed: the app froze when switching pages and tabs:** showing Sealed vs Draft could freeze the window for several seconds
  each time (long enough for Windows to call it "Not responding"), because its table re-measured every row for each cell it
  filled. Tables now fill in a fraction of a second, also on My Events and in the Draft Assistant (Live pick redraws faster on
  every pick).

## 0.2.10 (2026-12-09)

- **Themed Sealed events left out of the data:** some Best of 1 Sealed events on Arena did not use normal packs: Secrets of
  Strixhaven's Factionalized Sealed (college-themed pools), Tarkir: Dragonstorm's Clan Sealed (clan-themed packs) and a pair-themed
  Sealed for ECL. How a pool is built changes what the cards do, so these games are now left out of every model, report and page.
  The Sets tab says what was left out. These sets now have a Sealed Best of 3 model only (plus Draft); pages that offer Best of 1
  say why it is not available. The ready-made SOS is recalculated without them, with a new written report; its Best of 3 card
  values barely change. If you calculated SOS, TDM or ECL yourself, the Sets tab asks you to calculate them again.

- **Draft Assistant, cards missing from a wheeling pack:** from pick 9 of each pack round, when the pack you saw 8 picks earlier
  comes back, Live pick lists the cards the other drafters took from it (name, color, rarity, value, best first) and counts them by
  color ("Taken: W 2 · U 1 · ..."), a hint of which colors are being drafted around you. It is read from the Arena log and shown
  only when the pack matches what was left of it.

## 0.2.9 (2026-12-09)

- **New Format Explorer page, Sealed vs Draft:** for each card, how its games went in Sealed next to how they went in Draft
  (Best of 1: Sealed vs Premier Draft; Best of 3: Sealed vs Traditional Draft), from separate games and adjusted for player skill,
  play/draw and mulligans. A "Likely difference" and a "Certainty" take into account that hundreds of cards are compared at once,
  so luck alone cannot make a card look different; 95% or more is marked "clear". The headline says in plain words what the set's
  data shows. On TRK, a card's value mostly carries over from Draft to Sealed: in Best of 1 a typical card differs by about half
  a point and one card clearly differs (Fugitive Listener, better in Sealed); in Best of 3 nothing differs beyond luck.
- **Arena Direct and Qualifier Play-In Sealed games are now shown:** Deck Search and Format Explorer offer them as their own
  events ("Arena Direct / Qualifier Sealed", 73,206 TRK games), so you can look at what stronger players build and how their decks
  do. They stay out of the model: added to the Bo1 model, or used as a separate one, they did not improve held-out games.
- **TRK written report:** the Report tab now has a written report for TRK, from the full game data (Bo1 and Bo3).

## 0.2.8 (2026-12-08)

- **TRK fully calculated:** the ready-made TRK now uses 17Lands' game data instead of pick files only: Sealed Bo1 (48,499
  games), Sealed Bo3 (4,910), Premier Draft (194,362) and Traditional Draft (20,795). The Bo1 Sealed and Premier Draft models beat
  the baseline on held-out games. Contender Draft games were tested and left out (no gain on the hold-out).
- **17Lands' new "Combined" files:** from TRK on, 17Lands publishes `PremierDraftCombined` (Premier + Contender Draft) and
  `SealedCombined` (Sealed + Arena Direct + Qualifier Play-In) in place of the plain Premier Draft and Sealed files. The app
  downloads, scans and reads them as the event they extend, and they replace the plain file, so no game is counted twice.
  Contender Draft goes through the same hold-out test as Pick-Two and Quick Draft. Arena Direct and Qualifier Sealed games are set
  aside for now, because their players and decks differ from the Sealed queue.
- **New data can no longer break a calculation:** when a newly added 17Lands file cannot be read (a changed layout, an
  unexpected card name), the set is calculated without it. If it replaced an earlier version, the earlier one is used. The Sets tab
  explains this in a "New data set aside" box, and the file is tried again automatically after the next app update.
- **Fixed: TRK's calculation failed** on a card name with quotes (Dr. Leonard "Bones" McCoy).
- **Format Explorer, Deck shape:** each color pair shows the deck-composition rules that held up on held-out drafts (how many
  creatures, removal, flyers... the 6+ win decks run), and the card panel lists each card's roles.

## 0.2.7 (2026-12-07)

- **Compare cards on the Cards by color pair chart:** Ctrl+click up to 4 cards. Each gets a numbered colored ring on the chart
  and stays marked when you change pair or format. A "Comparing" table in the side panel shows each card's win rate against
  each pair's decks (the best one underlined) and how specialized each card is. "Clear" ends the comparison.
- **How specialized:** the card panel says how much the card's effect differs between the pairs it fits, with the luck taken
  out (only pairs with 300+ games count), and whether that is more than most cards of the set. Gold cards say "fits one pair
  only". It describes the data; the pick advice does not use it.

## 0.2.6 (2026-12-06)

- **New Format Explorer tab:** Deck Search moved here, beside a new page, **Cards by color pair**. It shows how each card does
  in each two-color deck:
  - Every card is drawn as its image. Its height is how much the card adds to the pair's decks; its left-right position is how
    much better it does in this pair than in its other pairs. Four zones name the cases: good everywhere, pair specialist,
    best here but below average, better elsewhere.
  - The numbers are adjusted for player skill, play/draw and mulligans, and cards with few games are pulled toward 0.
  - Filters for format, rarity, minimum games and off-color splashes. Hover a card to read its numbers; click it to pin it, and
    it stays pinned when you change pair or format.
  - The side panel lists the card's win rate in each pair and how much it beats that pair's decks (as on 17Lands), and
    "Find decks with this card" opens Deck Search on those decks.
- **The newest set too:** a set with only 17Lands pick files so far (TRK today) gets its Draft numbers from the decks rebuilt
  from its picks. A card then counts for every game its deck played, not only when drawn, so its differences come out about
  half as large; a banner says so, and the chart switches to game data once 17Lands publishes it.
- **Fixed: missing card images** for cards whose names 17Lands writes differently from Scryfall (All Good Things . . .).
- The Report keeps its own tab.

## 0.2.5 (2026-12-05)

- **Pool, guessed card names:** a new "These are right" button writes the guessed names into your list, so you can confirm
  them in one click instead of retyping each card.
- **Fixed: Deck Search stopped showing decks.** Sorting by Model score scored every deck of the set first (several minutes),
  and searches waited behind it. Searches now answer at once (in Best result order, with a note) while decks are scored
  beside them; the list re-sorts by Model score when scoring is done.
- **Smaller window:** the window can now shrink to about 1050 pixels wide (it needed about 1550 before, too wide for many
  laptops, on Linux especially). The Report's header buttons wrap, and the 17Lands credit shortens in a narrow window.
- **Tested, not shipped:** taking the cards already in your deck into account in Live pick, and card values that also use
  which cards were in the opening hand or drawn (as 17lands' "improvement when drawn"), both predicted held-out games worse.
  The model and the pick order are unchanged.

## 0.2.4 (2026-11-30)

- **Fixed a rare crash in the Deck Builder:** building or scoring a new pool (or moving on in the Pool trainer) while the
  previous decks were still being evaluated could close the app. The old evaluation now stops with its page.
- Updated polars (2.2.0) and packaging (26.4).
- **Help pages:** the guide has one section per tab, with short steps and tables; How it works explains Draft mode (Live pick,
  color fit, the provisional model, the draft statistics).
- **Tested, not shipped:** playing 16 lands in fast decks did no better than the model already predicts (+0.1 points,
  95% interval −1.3 to +1.6). The Deck Builder's land count is unchanged.

## 0.2.3 (2026-11-30)

- **Draft Assistant, Live pick:**
  - "Color fit first" is now the default order, so off-color cards no longer sit on top. Your choice of order is remembered.
  - Nonbasic lands are ranked on the same scale as spells. A land's value is measured against the basic it replaces, a spell's
    against the average played spell, so lands used to rank 1 to 2 points too high. The value shown is unchanged; its tooltip
    says where the land is ranked.
- **Tested, not shipped:** making the Deck Builder play more lands or more creatures, closer to what players run, scored worse
  on held-out events. The builder is unchanged.

## 0.2.2 (2026-11-29)

- **Draft Assistant, Live pick:**
  - Basic lands are never suggested. A pack with only basics left says "Only basic lands left".
  - Color fit reads the cost you actually pay:
    - a hybrid card such as `{2}{R/G}{R/G}` fits a U/R deck;
    - a card with a cheaper "prepare" half is judged by its main half;
    - Phyrexian mana fits any deck.
  - Lands are read the way the Deck Builder's mana check reads them:
    - a W/B draft no longer counts a U/R dual as fitting;
    - TRK's Anomaly lands and lands whose colored mana only pays for some spells are colorless utility lands;
    - lands that fetch a basic land fit your colors.
  - My Events' pick review uses the same color fit.
- **Deck Builder:** the "rarely played" note now also shows for sets with pick data only, such as TRK, counted from drafted
  pools. Example: "Played in 9% of the 1288 drafted pools that had it in their colors." It changes no value or choice.
- **Crash evidence is kept:** if the app closes unexpectedly, the next start keeps the old `crash.log` as `crash.prev.log`.
- **Tested, not shipped:** using how often drafters play a card as a prior for pick-only sets did not predict real games
  better. Card values are unchanged.

## 0.2.1 (2026-11-29)

- **FRA's written summary is back** at the top of its Report: it was rewritten for the new Report statistics of 0.2.0.
- Arena's "never played" date is read correctly on Linux too.

## 0.2.0 (2026-11-28)

**sealed_lab is now Limited Lab: Sealed and Draft side by side.** Your sets, models, settings and app folder carry over
unchanged; only the window is new.

- **A Sealed | Draft switch** at the top left of the window (remembered). The Report and the Deck Builder follow it; Sets and
  Deck Search work the same in both.
- **Tabs:** Sets, Report, Deck Builder, Draft Assistant, Deck Search, My Events.
- **Draft Assistant (new tab):**
  - **Live pick:** reads your current pack from Arena's log (Detailed Logs on) or a pasted pack, and ranks it by card value
    and by how it fits the colors of your picks so far. It is plain card value plus color fit, not a tested pick policy.
  - **Pick list:** every card of the set with its value, average pick, how often it is taken when seen early, middle and late,
    its chance to wheel, and whether drafters take it later or earlier than its value.
  - **Colors so far:** the colors your current draft's picks commit you to.
- **My Events (new tab):** your own Sealed and Draft events from the Arena log: date, record, the deck's model score, the
  deck and the rest of the pool, and "Open in Deck Builder". For a draft, **Picks** reviews every pick: its value, the best
  card in that pack, its rank in the pack and its color fit.
  - Arena keeps only its last two sessions, so the app saves each event in a journal in its folder when it reads the log.
    Picks of drafts older than that cannot be recovered.
  - Card names come from Arena's own card database on your computer, so brand-new sets are named too.
- **Report, Draft mode:** value vs pick position, color commitment (how and when drafters settle into colors), and
  Diamond+ against Bronze–Gold picking. Sets with pick data only show their pick statistics here.
- **Report, Sealed mode, new sections:** how each archetype wins, named 3-color decks and splashes, and splash economics by
  number of fixers. Every number is descriptive and comes with its interval.
- **Archetype dossier:** a printable page per color pair (**Archetype dossier…** in Report, Sealed mode).
- **Deck Builder:** in Draft mode it offers Draft Bo1 / Bo3; a set without draft models builds with the Sealed model of the
  same queue and says so (both in the pool panel and on the top strip). A small badge shows the mode. "Live pick" opens the Draft Assistant.
- **Deck Search:** All / Sealed / Draft buttons next to the event filter.
- **Arena import:** new sets are named from Arena's card database, also offline.
- **Fixes:**
  - Arena log errors never show or log your folder path; a network hiccup no longer leaves cards unnamed for the rest of a draft; Quick Draft and Pick Two drafts are read correctly; several statistics notes were made more precise.
  - Report hides Sealed-only buttons (Cheat sheet, Archetype dossier, Export) in Draft mode; table columns and card-name badges were widened so labels are no longer cut off.

## 0.1.12 (2026-11-28)

- **Draft decks (optional, off by default):** a set's settings now offer **"Also build draft models"**. With it on, the next
  calculation also fits models for Premier Draft (Bo1) and Traditional Draft (Bo3), and the Deck builder offers
  **Draft (Bo1)** / **Draft (Bo3)** next to Sealed. Draft numbers always say "Draft" so they are never mistaken for Sealed ones.
  - **What the test showed:** on held-out draft pools, decks chosen with the draft model won +0.12 pp more games than decks
    chosen with the Sealed model (95% interval +0.01 to +0.22). The gain is in Traditional Draft (+0.22 pp); in Premier Draft
    it is about zero. Sealed results are exactly the same with the option on or off.
  - **Cost:** a calculation takes about 18% longer with it on.
  - **Arena log import** recognises draft events and preselects the draft format.
  - Ready-made sets ship with it off. Sideboarding, archetypes and the Report stay Sealed-only. A set with pick data only
    shows the option greyed out (it needs game data).
- **Deck search: how often the searched card was cast.** When you search for decks with a card, three columns show, per
  deck, how many times it was cast ("7 (2.3/game)"), in how many of the deck's games ("3/7 games"), and the average turn it
  was first cast. A line above the table sums it over all matching decks. The counts come from 17Lands replay data and cover
  each player's first 12 turns. A set without replay data (ready-made sets, sets with pick data only) says so instead.
- **Fix:** resetting results while a Deck builder rebuild was running could leave the rebuild going.

## 0.1.11 (2026-11-27)

- **Report: "Drafting: value vs pick position"** (a new section, after Opening hands):
  - **Two lists:** cards drafted later than their value suggests, and cards drafted earlier than it. Each card shows its
    average pick position, its value, what its pick position would predict, and the gap with its 95% interval. The prediction
    is the typical value of cards of the same rarity at that pick position.
  - **Which cards are listed:** only those whose gap points the same way, by at least 1 point, in two independent halves of
    the data.
  - **Drift table:** cards that moved earlier or later in the draft between a format's first two weeks and the rest.
  - **Read it as description:** this is what drafters did. Card values and the builder's choices are unchanged.
  - **Ready-made sets** come with it precomputed.
  - **A set with only pick data** shows the lists labelled as provisional. There the two halves come from the provisional
    model's re-draws, not from independent data, so the section says the check is weaker.
  - Calculated from the 17Lands Premier Draft pick file, and cached next to the model.
- **Deck search works for a set that has only pick data (provisional model)**: the drafted decks of every Premier Draft run in
  the pick file are rebuilt (the same decks the provisional model learned from) and can be searched like any other set:
  card rules (in the deck, or drafted but left out), colors (exactly / including), splash, rank, pilot skill, date presets,
  land count, trophy runs, sorting by record, win rate or Model score, and the Corpus insights per color pair (games, win rate
  with the pilots' skill, median and best model score). A deck's "sideboard" is the rest of what the player drafted. The tab
  says on a banner where the decks come from. The decks are written next to the model when it is calculated (or the first time
  they are needed), and a ready-made set that ships a provisional set carries them and their Model scores.
  - **Not available** for such a set until game data arrives: Rebuilds (pick data holds one deck per run), Bo3 sideboarding,
    Similar pools (it compares Sealed pools), and opening-hand / replay details. Only Premier Draft (Bo1 records) exists.
    Runs that could not be rebuilt (too few or too many non-basic cards, no games) are not listed.
  - Sets with game data search exactly as before.
- **GETTING_STARTED.md** covers ready-made sets, new sets with pick data only, the Pool trainer and the newer Deck search options.

## 0.1.10 (2026-11-27)

- **Provisional model for a brand-new set**: a set that has only 17Lands pick files (a Premier Draft pick file, no game data yet)
  can now be calculated. Calculate rebuilds every drafted deck and its record from the pick file and learns card values from
  them in about a minute; the other terms (land count, curve, mulligans, skill level) are borrowed from the five newest sets
  that have game data. The Deck builder then works for that set.
  - **Labelled everywhere**: the Sets tab says "Provisional (pick data)", the Deck builder shows a banner, and the model panel
    says what it was built from. In testing against the real Sealed results of five sets the provisional card values predicted
    better than no card values at all in Bo1; they are rougher than a normal model, and win rates read high (by up to about
    4-5 points). Compare decks with each other rather than reading the absolute win rate.
  - **Replaced automatically**: as soon as a game data file is added to the set, the set shows "Recalculation pending" and the next
    Calculate builds the normal model, which replaces the provisional one completely.
  - **Not available yet** for such a set: the Report tab, Deck search and the Pool trainer (they need real games). They say so.
  - Sets that already have game data are not affected in any way.
  - **Ready-made sets** can include a provisional set: it ships and installs as model only (no data tables, no written report).
  - The test behind this, with its rule written beforehand, is `docs/pick_model/`.
- **How it works** (`docs/HOW_IT_WORKS.md`, linked from the README): a plain-language explanation of how games become card
  values, how the builder picks a deck, what the app does not claim, and how changes are tested before they ship.

## 0.1.9 (2026-11-27)

- **Deck builder**:
  - **Rarely played** note: a nonland card opened in at least 50 Sealed pools in its colors and played in under 15% of them
    shows a `rarely played` marker. Its tooltip gives the count ("Played in 8% of the 505 Sealed pools that opened it in its
    colors."). It states how often players chose the card, nothing more: card values and the builder's choices are unchanged.
- **Pool trainer**:
  - Grading uses the model's 16 draws: "Model #1 beats your deck in 11 of 16 draws" instead of a single gap in win-rate points.
  - **Tricky** mode finds pools where the model's deck uses other colors than the pilot's and beats it in at least 7 of 8 draws.
    The model's deck is chosen on the other 8 draws, so the count is a fair check. Finding a pool takes about 10 s per pool checked.
  - Pools you have already practiced are remembered between sessions.
  - **Find similar pools** after Reveal & grade opens Deck search's Similar pools for the pool you practiced.
- **Deck search**:
  - Rebuilds show **Before → After** as the model's score of the first and the rebuilt deck. The game record before and after
    no longer serves as the comparison: runs picked for a bad start rise afterwards by chance.
  - Model scores are kept when a set is copied to another computer, and ready-made sets come with them, so the Model score sort
    is instant.
  - Similar pools show the pilot's model score. The color pairs in Corpus insights are clickable and filter to that pair.
  - Best of 3 sideboarding: an option to show only swaps of cards in your current pool. Swaps are ranked by how often strong
    players (60%+) make them. A post-board win rate is shown only with its game count and a 95% interval.
- **Report**: a new "Opening hands" section lists the cards players most often keep and most often mulligan in their first
  7-card hand. Each card shows its rate, the number of hands and a 95% interval, and appears only if seen in at least 200 hands.
  These are observed choices only: whether a hand is kept depends on all seven cards, and the builder does not use these figures.
  Sets without 17Lands replay data (ECL, FRA) say so.
- **Sets tab**: when a set has only 17Lands pick (draft) files, the greyed-out Calculate button says why. The model needs a game
  data file, and 17Lands often publishes a new set's game data, Sealed above all, some days after its pick data.
- **Ready-made sets** (FRA, HOB, MSH, SOS, TMT): the same models as 0.1.8, now with their Model scores and play rates precomputed.

## 0.1.8 (2026-11-25)

- **Pool trainer** (Deck builder): practice on a real Sealed pool of a strong 17Lands player. You build blind (no values or
  win rates shown), then Reveal & grade compares your deck with the model's best deck and with the player's own build.
- **Deck search**:
  - Color and Arena-rank filters are tick lists: tick any colors (exactly these, or including these) and any ranks.
    17Lands records a rank only for Premier Draft runs.
  - **Model score** sort and column: every real Sealed deck scored by the set's model, the same number the deck scorer gives
    a pasted deck. The first time for a set it takes a minute or two, then it is instant. The colors line of Corpus insights
    shows each color pair's median and best model score.
  - Best of 3 rebuilds now mean a change of the deck a match starts with (sideboarding between games no longer counts).
  - "Similar pools" weighs cards by the model's values; the colors line shows raw win rates next to how strong their
    pilots were (no made-up skill adjustment); "Strong pilots also play" compares strong pilots with decks of the same
    color pairs; "Drawn later" shows its win rate only.
- **Report**: how often each card is splashed (Card explorer column), and lists of often-splashed cards with high and low value.
- **New sets**: when a new set has fewer than 40,000 draft games and you added 17Lands pick files, early picks give the
  card values a better starting point (tested on 10 sets: better Best of 1 predictions, Best of 3 no worse). Older sets are
  unchanged.
- The app says "color" (American spelling) everywhere.
- **Ready-made sets** (FRA, HOB, MSH, SOS, TMT) recalculated with this version; their written reports are refreshed.

## 0.1.7 (2026-11-24)

- **Ready-made sets**: this release carries the maintainer's calculated models of the five newest sets (FRA, HOB, MSH, SOS and TMT).
  They are installed at the next start, so their Deck builder, Report and Deck search work without downloading data or calculating.
  A set you calculated from your own files is kept as it is. The download is larger than usual (about 200 MB).

## 0.1.6 (2026-11-24)

- Every set list shows the newest set first: the Deck builder, Report and Deck search dropdowns were alphabetical, now they follow
  the Sets table (release date, newest on top; sets without a known date last).

## 0.1.5 (2026-11-24)

- **Quick calculation**, on by default (Sets tab checkbox; `calc SET --quick` on the command line): skips four tests that never
  changed a model in 11 sets, so a set calculates in a bit over half the time with the same model.
- The app checks for updates at every start and every 3 hours while it is open (was at most once a day, at start).
- Ready-made sets: a release can carry the maintainer's calculated newest sets, installed at the next start. A set you
  calculated from your own files is never replaced. This release carries none: it raises the size limit for updates so the next
  ones can.
- Fixes from a code review:
  - Castability: adventure, omen and prepare cards counted both halves' mana symbols (a green-and-black adventure looked hard to
    cast in a green deck). Recalculate your sets to get the corrected tables.
  - Lands that search for "a Plains, Swamp, or Forest card" (the Monuments, Farseek) count every colour they find; a few other lands
    read correctly.
  - Mana simulator: a deck with no lands no longer crashes; better London mulligan choice; no drawing past the end of the library.
  - Deck titles name a splash only when a card needs one.
  - The written report's fact checker catches more wrong claims (sign, spelled-out numbers, unchecked "strongest" claims).
  - A cancelled or interrupted calculation can no longer leave a mix of old and new data; two windows can't calculate the same set
    at once.
  - Arena pools: the set in the event name wins over the selected set; blank lines and foil markers in a pasted deck are handled.
  - Update prompt can be opened again after "Later"; closing the app waits for running work; safer updates on Linux.

## 0.1.4 (2026-11-24)

- 17Lands moved its download host: downloads work again.

## 0.1.3 (2026-11-24)

- Updates are signed: the app checks the maintainer's signature before installing, and rolls back if an update fails.
- Update checks are anonymous; the uv download used at first start is pinned and checked.
- The uv download also works when Windows PowerShell is started from PowerShell 7.

## 0.1.2 (2026-11-23)

- Ubuntu support: `run_linux.sh`, in-app updates on Linux, the Arena log found under Steam/Proton, Lutris, Bottles and Wine.
- Layout fixes for wider system fonts.

## 0.1.1 (2026-11-23)

- Release checks on GitHub (no change to the app).

## 0.1.0 (2026-11-23)

- First public release: a 17Lands-based Sealed and Draft deck builder and scorer for Windows, with in-app updates.
