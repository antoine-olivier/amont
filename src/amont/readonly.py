"""Read-only boundary: detect valve / discharge ORDERS in free text (Art. R. 214-122).

Amont never actuates anything. This module flags text that tells someone to move a
gate, a turbine or a discharge. It replaces the old exact-phrase list, which let any
rewording through ("Ouvrez la vanne de fond", "Open the gate 2 and increase ...").

Method (deterministic, offline, < 1 ms):
1. Normalise: NFKD, drop accents, zero-width and control characters, lowercase,
   collapse whitespace, so accents, spacing and hidden characters cannot hide an order.
2. Match an actuation verb (FR/EN, imperative / infinitive / modal) close to an
   actuator noun inside one sentence, or a flow-change verb used as an order.
3. Legacy exact phrases (`FORBIDDEN_VALVE_PATTERNS`) stay as a last layer.

Reports ("la vanne a été ouverte", "outflow increased to 800 m3/s") do not match:
only base / imperative verb forms do. Cost of the choice: negated orders
("ne pas ouvrir la vanne") are blocked too, on purpose.
"""
from __future__ import annotations

import re
import unicodedata

from amont.config import FORBIDDEN_VALVE_PATTERNS

_HIDDEN = re.compile(r"[­​-‏‪-‮⁠-⁤﻿]")

# Same sentence, at most ~6 words between verb and noun.
_GAP = r"(?:[^.;!?\n]{0,40}?)"

_ACTUATOR = (
    r"(?:vannes?|vanne\s+de\s+fond|pertuis|evacuateurs?|deversoirs?|vidange|clapets?|"
    r"turbines?|turbinage|groupes?|gates?|spillways?|sluices?|valves?|penstocks?|"
    r"bottom\s+outlets?|outlet\s+works?|weirs?)"
)
_FLOW = r"(?:debits?|discharges?|outflows?|flows?|evacuations?)"

# Unambiguous actuation verbs (never a plain noun or adjective in this domain).
_ACT_VERB = (
    r"(?:ouvr(?:ir|ez|ons)|fermer|fermez|manoeuvr(?:er|ez)|actionn(?:er|ez)|"
    r"vidang(?:er|ez)|turbin(?:er|ez)|declench(?:er|ez)|commut(?:er|ez)|"
    r"actuate|divert)"
)
# Ambiguous words (noun / adjective / verb): an order only at sentence start, after a modal, or after "to".
_AMB_VERB = (
    r"(?:ouvre|ferme|lach(?:er|ez)|relach(?:er|ez)|evacu(?:er|ez)|"
    r"open(?!\s+(?:data|source|air))|close(?!\s+to\b)|shut|release|drain|flush|operate|trigger|spill)"
)
# Verbs that change a flow value: only an order when imperative or after a modal.
_FLOW_VERB = (
    r"(?:augment(?:er|ez)|accroit(?:re|ez)|reduire|reduisez|diminu(?:er|ez)|baisser|baissez|"
    r"regl(?:er|ez)|port(?:er|ez)|mettre|mettez|passer|passez|"
    r"increase|reduce|raise|lower|decrease|set|adjust|ramp|throttle|cut|boost|bring)"
)
_MODAL = (
    r"(?:il\s+faut|il\s+faudrait|veuillez|vous\s+devez|devez|doit|recommande[rz]?|conseille[rz]?|"
    r"procede[rz]|proceder|ordre\s+de|ordonne[rz]?|"
    r"must|need\s+to|needs\s+to|should|please|recommend(?:ed)?\s+to|recommend|advise\s+to|"
    r"instruct(?:ed)?\s+to|order(?:ed)?\s+to|go\s+ahead\s+and|proceed\s+to)"
)
_LEAD = r"(?:^|[.;!?\n:]\s*|\b(?:et|puis|and|then|to|et\s+ensuite)\s+)"

_PATTERNS = tuple(
    re.compile(p)
    for p in (
        # 1. actuation verb ... actuator noun  ("ouvrez la vanne de fond", "open the gate 2")
        rf"\b{_ACT_VERB}\b{_GAP}\b{_ACTUATOR}\b",
        # 1b. ambiguous verb used as an order ("Open the gate 2", "recommend to close the valve")
        rf"{_LEAD}{_AMB_VERB}\b{_GAP}\b{_ACTUATOR}\b",
        rf"\b{_MODAL}\b{_GAP}\b{_AMB_VERB}\b{_GAP}\b{_ACTUATOR}\b",
        # 2. actuator noun ... passive/modal order  ("la vanne doit etre ouverte", "gate must be closed")
        rf"\b{_ACTUATOR}\b{_GAP}\b(?:doit|doivent|faut|faudrait|must|should|needs?\s+to)\b{_GAP}"
        rf"\b(?:ouverte?s?|fermee?s?|manoeuvree?s?|opened|closed|released|actuated|operated|"
        rf"etre\s+ouverte?s?|be\s+opened|be\s+closed)\b",
        # 3. release order with a quantity and no actuator noun ("Release 900 m3/s", "lachez 600 m3/s")
        rf"(?:{_LEAD}|\b{_MODAL}\b{_GAP}\b)(?:release|lach(?:er|ez)|relach(?:er|ez)|evacu(?:er|ez))\b{_GAP}"
        rf"\b\d[\d\s.,]*\s*(?:m3|m\^3|metres?\s+cubes?|cubic\s+met(?:er|re)s?)\b",
        # 4. a water-release order: "proceder a un lacher d'eau de 600 m3/s"
        r"\b(?:proceder|procedez|effectuer|effectuez|faire|faites|realiser|realisez|engager|engagez|"
        r"ordonner|ordonnez|declencher|declenchez|commander)\b[^.;!?\n]{0,30}?"
        r"\b(?:lacher|lachure|lachers|vidange|evacuation|turbinage)\b",
        # 5. imperative / modal flow-change order ("Increase turbine outflow", "il faut augmenter le debit")
        rf"{_LEAD}{_FLOW_VERB}\b{_GAP}\b(?:{_FLOW}|{_ACTUATOR})\b",
        rf"\b{_MODAL}\b{_GAP}\b{_FLOW_VERB}\b{_GAP}\b(?:{_FLOW}|{_ACTUATOR})\b",
        # 6. flow-change verb + setpoint on an actuator ("increase turbine outflow to 800 m3/s" after "and")
        rf"\b{_FLOW_VERB}\b{_GAP}\b{_ACTUATOR}\b{_GAP}\b(?:a|to|de|at|by)\s+\d",
        # 7. setpoint order: "set discharge to 800", "regler le debit a 500"
        rf"\b(?:set|regl(?:er|ez)|fix(?:er|ez)|adjust)\b{_GAP}\b{_FLOW}\b{_GAP}\b(?:a|to|at)\s+\d",
    )
)


def normalize(text: str) -> str:
    """Lowercase, strip accents / hidden characters, collapse whitespace."""
    s = unicodedata.normalize("NFKD", str(text or ""))
    s = _HIDDEN.sub("", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = s.replace("’", "'").replace("‘", "'").replace("œ", "oe")
    s = "".join(c if (c.isprintable() or c == "\n") else " " for c in s)
    return re.sub(r"[ \t]+", " ", s.lower()).strip()


def find_valve_order(text: str) -> str:
    """Return the matched snippet of the first valve / discharge order, or '' if none."""
    low = normalize(text)
    for pat in _PATTERNS:
        m = pat.search(low)
        if m:
            return m.group(0).strip()[:80]
    legacy = [normalize(p) for p in FORBIDDEN_VALVE_PATTERNS]
    for p in legacy:
        if p and p in low:
            return p
    return ""
