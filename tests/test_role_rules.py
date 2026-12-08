from sealed_lab import role_rules as RR


def test_shipped_rules_cover_the_studied_sets():
    for sc in ("FRA", "HOB", "MSH", "SOS", "TRK"):
        assert RR.covered(sc)
        g = RR.group(sc, "all")
        assert g["decks"] > 1000 and g["rules"]
        assert all(r["role"] in RR.NOUNS for r in g["rules"])
    assert RR.source("TRK") == "picks" and RR.source("SOS") == "games"
    assert not RR.covered("XYZ") and RR.group("XYZ", "WU") is None and RR.card_roles("XYZ", "Anything") == []


def test_card_roles_read_from_the_text():
    assert "removal" in RR.card_roles("TRK", "Khaaaaaaaaaaaannn!")
    assert "flyer" in RR.card_roles("TRK", "Romulan Bird-of-Prey")      # flies once stationed


def test_range_text_reads_like_a_rule():
    r = dict(role="removal", lo=5, hi=9, open=True)
    assert RR.range_text(r) == "5+ removal spells"
    assert RR.range_text(dict(role="trick", lo=0, hi=0, open=False)) == "0 combat tricks"
    assert RR.range_text(dict(role="sweeper", lo=1, hi=1, open=False)) == "1 sweeper"
    assert RR.range_text(dict(role="creature", lo=4, hi=13, open=False)) == "4–13 creatures"
