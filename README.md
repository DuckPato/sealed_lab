<h1 align="center">Limited Lab</h1>

<p align="center">
  <a href="https://github.com/DuckPato/sealed_lab/releases/latest">
    <img src="https://img.shields.io/github/v/release/DuckPato/sealed_lab?label=latest%20release&color=2563eb" alt="Latest release">
  </a>
  <a href="LICENSE">
    <img src="https://img.shields.io/badge/license-MIT-2f855a" alt="License: MIT">
  </a>
  <img src="https://img.shields.io/badge/platforms-Windows%20%7C%20Ubuntu-475569" alt="Platforms: Windows and Ubuntu">
</p>

<p align="center">
  <strong>See what wins in every MTG Arena set, build your best Sealed deck in seconds, and get live pick rankings while you draft — using hundreds of thousands of real games from 17Lands.</strong>
</p>

<p align="center">
  <a href="https://github.com/DuckPato/sealed_lab/releases/latest">
    <img src="https://img.shields.io/badge/Download-Latest_Release-2563eb?style=for-the-badge&logo=github" alt="Download Limited Lab — Latest Release">
  </a>
</p>

<p align="center">
  <a href="https://github.com/DuckPato/sealed_lab/releases/latest"><strong>Get the latest release zip (Windows &amp; Ubuntu)</strong></a> ·
  <a href="#get-started-in-3-steps">3-step install</a> ·
  <a href="docs/GETTING_STARTED.md">Step-by-step walkthrough</a>
</p>

<p align="center">
  <img src="docs/showcase/sealed_builder.gif" alt="Limited Lab Deck Builder: pasting a Star Trek (TRK) Sealed pool, building the top deck, hovering a card, and swapping a card from the sideboard while the win-rate estimate updates live" width="900">
</p>

<p align="center">
  <em>Paste a Sealed pool (or pull it straight from MTG Arena), see the top builds, and swap cards while the win-rate estimate updates live.</em>
</p>

---

## What it does for you

### Live pick rankings while you draft

See your open pack as real card pictures, ranked from top pick down with each card's win rate, score range, and how often it comes back around the table. Your colors fill in automatically as you pick; once they are clear, the cards that fit them are ordered by how often they win in exactly those colors. Close calls are highlighted so you can choose what your deck needs, and one click sends your finished pool straight to the Deck Builder.

<p align="center">
  <img src="docs/showcase/draft_live_pick.gif" alt="Limited Lab Draft Assistant Live pick: ranking packs from a Star Trek (TRK) draft with real card pictures, win rates, score ranges, wheel chances, and the order by win rate in your colors" width="900">
</p>

### Plain-English set reports

Before your first event, read what actually wins in the set: top color pairs, underrated gems, popular traps, winning deck shapes, and how much opening a strong Sealed pool matters. Every claim shows **how sure** the data is, and hovering any card name pops up the card itself.

<p align="center">
  <img src="docs/showcase/set_report.gif" alt="Limited Lab Report tab: scrolling through Star Trek (TRK) color pairs, misjudged cards with card preview, and Pool luck" width="900">
</p>

### Ask a question, get a chart

Type what you want to know in plain English, such as *graph win rate of Conquest Mission against number of artifacts in deck*, and see the answer drawn from the set's real games, with the uncertainty shown and the next questions one click away. It runs on your computer only: no account, no chatbot, nothing is sent.

<p align="center">
  <img src="docs/showcase/ask.gif" alt="Limited Lab Ask page: a question about Conquest Mission and artifacts is typed and answered with a win-rate chart, then compared at equal player skill" width="900">
</p>

### See what is strong, what fits together, and how others built it

The **Meta map** places every color pair by how often it wins and how many people play it. Spot cards that shine in one color pair instead of another (**Ctrl+click** up to four to compare them), see which cards need the right deck around them (*Locutus* wants about eight other artifact creatures), check how cards shift between Sealed and Draft, or search thousands of real 17Lands decks to see how other players built around a card.

<p align="center">
  <img src="docs/showcase/format_explorer.gif" alt="Limited Lab Format Discovery: Star Trek (TRK) Cards by color pair chart with Captain Jean-Luc Picard and U.S.S. Enterprise-A compared side by side" width="900">
</p>

### Edit decks live, test opening hands, and switch to Night mode

Move any card between your deck and sideboard to see win rate, mana curve, and casting odds update right away, and read **why** a deck scores as it does. Press the colors you want to get the best deck in them, or compare **all ten color pairs** of your pool side by side. See which of your cards go together, and which ones other players would leave out of such a deck. Deal practice opening hands with Arena's Best-of-1 hand smoother, practice building blind in **Pool trainer**, track your own runs in **My Events**, and switch between **Day** and **Night** themes anytime.

<p align="center">
  <img src="docs/showcase/showcase_night.png" alt="Limited Lab Deck Builder in Night theme showing a Star Trek (TRK) Black-Green Sealed deck" width="900">
</p>

---

## Get started in 3 steps

**Windows**
1. **Download** `sealed_lab-X.Y.Z.zip` from the [latest release](https://github.com/DuckPato/sealed_lab/releases/latest) and unzip it anywhere (for example `C:\Tools\sealed_lab`).
2. **Double-click** `run_windows.bat` — the first start sets everything up and puts a **sealed_lab** shortcut on your Desktop *(if Windows asks, choose **More info > Run anyway**)*.
3. **Pick your set** — the newest sets are already ready to use right away, or click **Add** on the **Sets** tab for any older set.

**Ubuntu:** unzip the same release (for example to `~/sealed_lab`), run `bash run_linux.sh`, and open **sealed_lab** from your app menu.

*Need help or want automatic update details? See [Install, updates and troubleshooting](docs/GUIDE.md#10-install-updates-and-troubleshooting).*

---

## FAQ

**Is it free?**  
Yes. Limited Lab is free and open source under the [MIT license](LICENSE) — no account, no subscription, and no ads.

**Is it allowed on MTG Arena?**  
Limited Lab runs in its own window and only reads Arena's plain-text log file (`Player.log`, via Arena's built-in *Detailed Logs (Plugin Support)* option). It never hooks into Arena, never draws overlays on top of the game, and never clicks or plays for you.

**Where does the data come from?**  
Public game and draft files published by [17Lands](https://www.17lands.com/public_datasets) (CC BY 4.0), plus card images and set symbols from [Scryfall](https://scryfall.com) cached on your computer. Limited Lab is not affiliated with 17Lands. From the 17Lands website it reads only the public list of these files (when it opens and every few hours), to know when new data is out; it never asks for cards, ratings or anyone's account data.

**Does it see my account or send my data anywhere?**  
No. It never logs in anywhere and never asks for a password or token. Your Arena logs, pools, draft picks, and event history are read on your computer only and never uploaded anywhere. Everything stays in your local app folder; details are in [SECURITY.md](docs/SECURITY.md).

---

**Data:** [17Lands public datasets](https://www.17lands.com/public_datasets) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). Win rates, scores, and reports are Limited Lab's own analysis of that data; Limited Lab is not affiliated with or endorsed by 17Lands, and reads nothing from its website but the list of public files ([usage guidelines](https://www.17lands.com/usage_guidelines)). Card images and metadata come from [Scryfall](https://scryfall.com) and are cached locally.

Limited Lab is unofficial Fan Content permitted under the [Fan Content Policy](https://company.wizards.com/en/legal/fancontentpolicy). Not approved/endorsed by Wizards. Portions of the materials used are property of Wizards of the Coast. ©Wizards of the Coast LLC.

**License:** code is [MIT](LICENSE). 17Lands data, Scryfall data, and card images keep their own terms. *(The program, its folders, and its release zips are named `sealed_lab`.)*

**More docs:** [Getting Started](docs/GETTING_STARTED.md) · [Full Guide](docs/GUIDE.md) · [How It Works](docs/HOW_IT_WORKS.md) · [Changelog](docs/CHANGELOG.md) · [Security](docs/SECURITY.md) · [Developing](docs/DEVELOPING.md) · [Contributing](docs/CONTRIBUTING.md)
