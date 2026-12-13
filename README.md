# Limited Lab

A desktop app for Magic: The Gathering Arena **Limited** (Sealed and Draft), built on [17Lands](https://www.17lands.com) public
data for Windows and Ubuntu. *(The program, its folders, and its release zips are still named `sealed_lab`.)*

New here? Read **[GETTING_STARTED.md](GETTING_STARTED.md)** for a step-by-step walkthrough with screenshots, or see
**[CHANGELOG.md](CHANGELOG.md)** for what changed in each release.

## What it does

- **Sets:** download 17Lands data, install ready-made sets, and calculate Sealed (and optional Draft) models.
- **Report:** plain-language guide to what wins in a set, switching between Sealed and Draft modes.
- **Deck Builder:** build and edit the best 40-card decks from a Sealed or Draft pool, deal sample opening hands, or practice in Pool trainer.
- **Draft Assistant:** live pack ranking (**Live pick**), full set **Pick list**, and **Colors so far** while you draft.
- **Format Explorer:** how each card does in each color pair (**Cards by color pair**, **Pair specialists**) and in Sealed against
  Draft (**Sealed vs Draft**), plus **Deck Search** over real 17Lands decks.
- **My Events:** keep a local journal of your own Sealed and Draft events from Arena's log, with their results and a pick-by-pick draft review.

![Cards by color pair in Format Explorer, with invented example cards](guide_images/19_explorer_pairs.png)

## Install

Download `sealed_lab-X.Y.Z.zip` from the **[Releases](../../releases)** page.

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

## Updates

The app checks for signed updates on startup and every 3 hours (no GitHub account or token needed), or anytime via **Help > Check
for updates…**. Updates are verified against the project's signing key before installing and never touch your data or settings in
`%LOCALAPPDATA%\sealed_lab` (Windows) or `~/.sealed_lab` (Ubuntu). Details: [SECURITY.md](SECURITY.md).

## Something went wrong?

| Problem | Fix |
|---|---|
| Update check fails | Check your internet connection, then use **Help > Check for updates…** |
| App does not start | Run `run_windows.bat` (Windows) or `bash run_linux.sh` (Ubuntu) again |
| An error message | Check `%LOCALAPPDATA%\sealed_lab\logs\` (Windows) or `~/.sealed_lab/logs/` (Ubuntu): `errors.log`, `update.log` |

## More

- [GETTING_STARTED.md](GETTING_STARTED.md) — walkthrough of every tab with screenshots.
- [CHANGELOG.md](CHANGELOG.md) — release notes, newest first.
- [GUIDE.md](GUIDE.md) — detailed reference for every tab, setting, and metric.
- [How it works](docs/HOW_IT_WORKS.md) — how models and the deck builder work and how changes are tested.
- [DEVELOPING.md](DEVELOPING.md) & [CONTRIBUTING.md](CONTRIBUTING.md) — running from source, tests, and contributing.

---

**Data:** [17Lands public datasets](https://www.17lands.com/public_datasets) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).
Win rates, scores, and reports are Limited Lab's own model of that data; Limited Lab is not affiliated with or endorsed by 17Lands
and never calls the 17Lands site API ([usage guidelines](https://www.17lands.com/usage_guidelines)). Card images and metadata come
from [Scryfall](https://scryfall.com) and are cached locally.

Limited Lab is unofficial Fan Content permitted under the [Fan Content Policy](https://company.wizards.com/en/legal/fancontentpolicy).
Not approved/endorsed by Wizards. Portions of the materials used are property of Wizards of the Coast. ©Wizards of the Coast LLC.

**License:** code is [MIT](LICENSE). 17Lands data, Scryfall data, and card images keep their own terms.
