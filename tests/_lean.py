"""Cheaper model settings for test fixtures that check one component (opponent flags, extras, play/draw, attributes, the child
process...) and not the mana simulation or castability: the v1 mana simulation and no castability test cut a synthetic
calculation from about 90 s to 40 s.  Tests of the mana simulation, castability or the validation cache keep the full settings,
and so does the shared session model (`calc` in conftest)."""
LEAN = dict(manasim="v1", castability="off")
