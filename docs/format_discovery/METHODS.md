# Format Discovery: how the numbers are made

Everything on the Format Discovery pages comes from the set's own 17Lands games, one format at a time: **Premier Draft** (Best of 1),
**Sealed Best of 1** or **Sealed Best of 3**. Numbers of one format are never shown for another. The code is `sealed_lab/discovery.py`;
it reuses the Report's calculations, so the same archetype has the same number on the Report and here.

## Archetypes
- **Archetype** = the deck's main colors as 17Lands records them: the ten two-color pairs and the most played three-color decks.
  Splashes stay with their pair.
- **Effect** = how much more often the archetype's decks win a game than the average deck of the format, **for players of the same
  skill** (17Lands' win-rate bracket of the player), on the play or draw and with the same mulligans. One logistic regression, with
  intervals that allow for a player's games being related (clustered by event). Shown with its 95% interval.
- **Observed win rate** = the plain share of games won. It is higher for archetypes good players choose; the effect is not.
- **Popularity** = the archetype's share of the format's decks, with a 95% interval.
- **Meta map categories** ("popular and strong", "niche and weak", ...) are only given when the effect's interval excludes the average
  deck. "Popular" means at least the median share of the archetypes shown. Everything else is "unclear".
- **Trend**: the events are split into an earlier and a later half by date. "Rising" / "falling" means the share changed and its
  interval excludes zero; "steady" otherwise. The effect's change is shown with its interval but gives no verdict on its own.
- **Week by week**: 7-day windows from the first event; weeks with fewer than 600 games join the week before. Each week's effects are
  measured against that week's average deck. Each week shows its players' mean skill: a change in who plays can look like a change in
  the archetype.

## Archetype profiles
- **Deck structure**: the archetype's decks against all decks of the format: creatures, other spells, lands, average mana value of
  spells, the mana curve and, for the five newest sets, card roles from the role study (`docs/role_rules`: removal, card advantage,
  flyers, early attackers and blockers, late-game payoffs, tricks, token makers). Means and the middle half of decks (25th-75th
  percentile).
- **Core cards**: spells in at least 20% of the archetype's decks with a positive value. **Signature cards**: played far more in this
  archetype than elsewhere (the Report's rule). **Best performers**: the Report's best cards for the pair. **Cards to avoid**: in at
  least 25% of the archetype's decks while their value's interval is below zero. Values are the model's card values for the format;
  "in this pair" values are the "Cards by color pair" numbers.
- **What winning decks do differently**: decks with strong results (5+ wins; in Best of 3, 2+ match wins) against decks with weak
  ones (0-2 wins; 0 match wins), with intervals from resampling whole events. Observed differences, not causes: strong players build
  differently too.
- **How it wins**: the effect in short games (7 turns or fewer) and long games (11 or more), adjusted for skill.
- **Variants**: sub-archetypes are only shown when the same split of the decks appears in two independent halves of the data and is
  sharper than a smooth spread of decks would give (the Report's rule). Most pairs have none.
- **Enablers and payoffs are not labeled**: no part of the data tells them apart reliably.

## Card relations
- **In each color pair**: the card's effect when drawn, per pair, adjusted for skill and shrunk toward zero (the "Cards by color pair"
  numbers).
- **Often played with**: how much more often another card is in the same deck than in decks in general. A habit of players, not a sign
  that the two cards are good together.
- **Pairs**: for every game, an expected result from the deck's card values (the model's own, added up), its archetype and splash, and
  the player's skill, play/draw and mulligans. A pair's estimate is how much better games with both cards went than that expectation,
  after taking out each card's own average (so a card the model slightly misjudges doesn't make all its pairs look good), shrunk
  toward zero by how much real spread the card's pairs show. The interval is the unshrunk measurement's (clustered by event): shrinking
  moves the estimate, it does not make it more certain. The note above the list says how
  many pairs differ by more than chance would give. In the five newest sets almost none do: pairs mostly don't add value beyond the
  two cards in this data, or the effect is too small to see.

## Theme cards
- **Which cards**: a card whose rules text counts on a kind of card (a creature type, artifacts, noncreature spells, cards that gain life...),
  read from the texts, together with the cards of the set that are of that kind. The card itself is not counted.
- **The measure**: one logistic regression on all Premier Draft, Traditional Draft and Sealed games of the set (Best of 1 and Best of 3), with
  the player's skill, the queue, play or draw, the shape of the deck and one effect per card, plus one slope per link between a card and
  its kind. The slope is how much the card's worth changes for every 5 more cards of the kind. Slopes share a common average and are pulled
  toward it, more when a card has few games. Bold: more than luck for that card alone.
- **With few / With many**: the count one deck in ten stays under, and the count one in ten goes over, among decks that play the card.
- **Worth it from**: the count at which the card is as good as the set's average nonland card.
- This is the one part of Format Discovery whose effect the draft models also use, fitted and tested on their own, in the sets where it
  predicts later games better ([How it works](../HOW_IT_WORKS.md#why-a-cards-value-depends-on-the-deck-it-is-in)).

## Ask
- The question is read by a fixed grammar on the computer, and counted from the set's games. **Read as** says what was counted.
- **Win rates** are plain shares of games won. The 95% range treats the games of one event as related, so it is wider than games alone would
  give. Neighbouring counts with few games are joined (*11 or fewer*).
- **Shares and averages of decks** count each event once, with the deck it played most.
- **At equal player skill** takes from every game what players of the same 17Lands win rate and number of games win on average, on the
  play or on the draw.
- **Lists of best or worst cards** place a card with few games nearer to the average.

## Not built, and why
- **Matchups between archetypes**: 17Lands records only the colors the opponent showed during the game. Short games show fewer colors
  (TRK Sealed Bo1: games where the opponent showed one color were won 79%, five colors 50%), so a matchup table would mostly measure
  game length.
- **A synergy graph**: it would draw the noise above as lines.
