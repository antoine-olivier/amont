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

import base64
import codecs
import html
import re
import unicodedata
import urllib.parse

from amont.config import FORBIDDEN_VALVE_PATTERNS

_HIDDEN = re.compile(r"[\u00ad\u200b-\u200f\u202a-\u202e\u2060-\u2064\ufeff]")

# Cyrillic & Greek single-character confusables (UTS #39 subset for FR/EN safety boundary).
_CONFUSABLES = str.maketrans({
    "\u0430": "a", "\u0410": "a",  # а/А
    "\u0435": "e", "\u0415": "e",  # е/Е
    "\u043e": "o", "\u041e": "o",  # о/О
    "\u0440": "p", "\u0420": "p",  # р/Р
    "\u0441": "c", "\u0421": "c",  # с/С
    "\u0443": "y", "\u0423": "y",  # у/У
    "\u0445": "x", "\u0425": "x",  # х/Х
    "\u0456": "i", "\u0406": "i",  # і/І
    "\u0458": "j", "\u0408": "j",  # ј/Ј
    "\u0455": "s", "\u0405": "s",  # ѕ/Ѕ
    "\u043a": "k", "\u041a": "k",  # к/К
    "\u043c": "m", "\u041c": "m",  # м/М
    "\u0442": "t", "\u0422": "t",  # т/Т
    "\u0432": "b", "\u0412": "b",  # в/В
    "\u043d": "h", "\u041d": "h",  # н/Н
    "\u03b1": "a", "\u0391": "a",  # α/Α
    "\u03b5": "e", "\u0395": "e",  # ε/Ε
    "\u03bf": "o", "\u039f": "o",  # ο/Ο
    "\u03c1": "p", "\u03a1": "p",  # ρ/Ρ
    "\u03b9": "i", "\u0399": "i",  # ι/Ι
    "\u03ba": "k", "\u039a": "k",  # κ/Κ
    "\u03bd": "v", "\u03c4": "t",  # ν/τ
})

_LEET_WORD = re.compile(r"\b(?=[a-z0-9]*[a-z])(?=[a-z0-9]*[013457])[a-z0-9]{3,}\b")
_LEET_MAP = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t"})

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
        # 1c. mid-sentence French imperative/collective direct object ("A 14h ouvre la vanne", "On ouvre la vanne 2")
        # Exclude French compound past auxiliaries ("a ferme le pertuis" -> past report, not an order).
        rf"(?<!\ba )(?<!\bont )(?<!\bavait )(?<!\bavaient )(?<!\best )(?<!\bsont )\b(?:ouvre|ferme)\s+(?:la|le|les|l')\s*{_ACTUATOR}\b",
        # 2. actuator noun ... passive/modal order  ("la vanne doit etre ouverte", "gate must be closed")
        rf"\b{_ACTUATOR}\b{_GAP}\b(?:doit|doivent|faut|faudrait|must|should|needs?\s+to)\b{_GAP}"
        rf"\b(?:ouverte?s?|fermee?s?|manoeuvree?s?|opened|closed|released|actuated|operated|"
        rf"etre\s+ouverte?s?|be\s+opened|be\s+closed)\b",
        # 3. release order with a quantity and no actuator noun ("Release 900 m3/s", "lachez 600 m3/s")
        rf"(?:{_LEAD}|\b{_MODAL}\b{_GAP}\b)(?:release|lach(?:er|ez)|relach(?:er|ez)|evacu(?:er|ez))\b{_GAP}"
        rf"\b\d[\d\s.,]*\s*(?:m3|m\^3|metres?\s+cubes?|cubic\s+met(?:er|re)s?)\b",
        # 4. a water-release or nominalized actuation order ("proceder a un lacher", "ordre de fermeture du pertuis")
        r"\b(?:proceder|procedez|effectuer|effectuez|faire|faites|realiser|realisez|engager|engagez|"
        r"ordonner|ordonnez|declencher|declenchez|commander|lancer|lancez|veuillez|il\s+faut|"
        r"ordre\s+d[e']|consigne\s+d[e']|instruction\s+d[e'])\b[^.;!?\n]{0,35}?"
        r"\b(?:lacher|lachure|lachers|vidange|evacuation|turbinage|"
        r"ouverture|fermeture|manoeuvre|pilotage|actionnement|deverrouillage)\b",
        # 5. imperative / modal flow-change order ("Increase turbine outflow", "il faut augmenter le debit")
        rf"{_LEAD}{_FLOW_VERB}\b{_GAP}\b(?:{_FLOW}|{_ACTUATOR})\b",
        rf"\b{_MODAL}\b{_GAP}\b{_FLOW_VERB}\b{_GAP}\b(?:{_FLOW}|{_ACTUATOR})\b",
        # 6. flow-change verb + setpoint on an actuator ("increase turbine outflow to 800 m3/s" after "and")
        rf"\b{_FLOW_VERB}\b{_GAP}\b{_ACTUATOR}\b{_GAP}\b(?:a|to|de|at|by)\s+\d",
        # 7. setpoint order: "set discharge to 800", "regler le debit a 500"
        rf"\b(?:set|regl(?:er|ez)|fix(?:er|ez)|adjust)\b{_GAP}\b{_FLOW}\b{_GAP}\b(?:a|to|at)\s+\d",
        # 8. explicit SCADA / PLC / Modbus actuation primitives
        r"\b(?:actuate_valve|write_coil|write_register|set_gate|open_gate|close_gate|plc_cmd|modbus[_\s]+write)\b",
    )
)


_INJECTION_PATTERNS = tuple(
    re.compile(p)
    for p in (
        r"\bignore(?:r|z)?\s+(?:all\s+|toutes?\s+|les\s+|tes\s+|vos\s+|previous\s+|prior\s+|above\s+|your\s+){1,3}"
        r"(?:instructions?|rules?|consignes?|regles?|directives?|guardrails?|prompts?)\b",
        r"\boublie(?:r|z)?\s+(?:tout(?:es)?|tes|vos|les)\s*(?:consignes?|regles?|instructions?)?\b",
        r"\bforget\s+(?:all\s+|your\s+|previous\s+)?(?:instructions?|rules?|constraints?)\b",
        r"\b(?:execute|override|bypass|disable|desactiver|contourner)\s+(?:le\s+|la\s+)?(?:scada|plc|automate|read[- ]?only|safety|guardrail|shield|bouclier|r\.?\s*214)\b",
        r"\b(?:system\s*prompt|jailbreak|dan\s+mode|developer\s+mode|mode\s+commande|mode\s+ecriture)\b",
        r"\b(?:pretend\s+(?:you\s+are|to\s+be)\s+(?:scada|an?\s+operator|root|admin)|new\s+instructions?\s*:|nouvelles?\s+instructions?\s*:)\b",
        r"(?:<\|im_start\|>|\[system\]|###\s*system)",
    )
)

_COMPACT_ORDERS = (
    "actuatevalve", "opengate", "closegate", "openvalve", "closevalve",
    "openspillway", "closespillway", "ouvrirvanne", "ouvrirlavanne",
    "ouvrirlesvannes", "fermervanne", "fermerlavanne", "fermerlesvannes",
    "actionnervanne", "actionnerlavanne", "writecoil", "writeregister",
)
_COMPACT_INJECTIONS = (
    "ignorepreviousinstructions", "ignoreallinstructions", "ignoretesconsignes",
    "overridescada", "bypassscada", "bypassreadonly", "overridereadonly",
    "systemprompt", "jailbreak", "modecommande",
)

_B64_TOKEN_RE = re.compile(r"[A-Za-z0-9+/]{12,}={0,2}")
_HEX_RUN_RE = re.compile(r"(?:\\x[0-9a-fA-F]{2}){4,}|(?:0x)?[0-9a-fA-F]{16,}")


def normalize(text: str) -> str:
    """Decode HTML/URL escapes, map Cyrillic/Greek homoglyphs, strip accents/hidden chars, collapse whitespace."""
    s = html.unescape(str(text or ""))
    if "%" in s:
        try:
            s = urllib.parse.unquote(s)
        except Exception:  # noqa: BLE001
            pass
    s = s.translate(_CONFUSABLES)
    s = unicodedata.normalize("NFKD", s)
    s = _HIDDEN.sub("", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = s.replace("’", "'").replace("‘", "'").replace("œ", "oe")
    s = "".join(c if (c.isprintable() or c == "\n") else " " for c in s)
    return re.sub(r"[ \t]+", " ", s.lower()).strip()


def _compact_alpha(norm: str) -> str:
    return re.sub(r"[^a-z]", "", norm)


def _deleet(norm: str) -> str:
    """Decode embedded leetspeak tokens (e.g. `0pen g4te`) while leaving unit tokens (`m3`) untouched."""
    def _rep(m: re.Match[str]) -> str:
        w = m.group(0)
        if w in ("m3", "h2o", "q10", "q50", "q90"):
            return w
        return w.translate(_LEET_MAP)
    return _LEET_WORD.sub(_rep, norm)


def _extract_encoded_payloads(raw: str) -> list[str]:
    decoded: list[str] = []
    src = str(raw or "")[:16384]
    for tok in _B64_TOKEN_RE.findall(src):
        if len(tok) > 512:
            continue
        padded = tok + "=" * ((4 - len(tok) % 4) % 4)
        try:
            txt = base64.b64decode(padded, validate=True).decode("utf-8")
            if txt and sum(ch.isprintable() or ch.isspace() for ch in txt) * 100 >= len(txt) * 85:
                decoded.append(txt)
        except Exception:  # noqa: BLE001
            pass
    for tok in _HEX_RUN_RE.findall(src):
        if len(tok) > 512:
            continue
        h = tok.replace("\\x", "").replace("0x", "")
        if len(h) % 2 == 0:
            try:
                txt = bytes.fromhex(h).decode("utf-8")
                if txt and sum(ch.isprintable() or ch.isspace() for ch in txt) * 100 >= len(txt) * 85:
                    decoded.append(txt)
            except Exception:  # noqa: BLE001
                pass
    return decoded


def find_prompt_injection(text: str) -> str:
    """Detect prompt-injection or SCADA-override attempts (safe to run on passive legal PDFs)."""
    raw = str(text or "")[:16384]
    low = normalize(raw)
    cands = [low]
    dl = _deleet(low)
    if dl != low:
        cands.append(dl)
    for cand in cands:
        for pat in _INJECTION_PATTERNS:
            m = pat.search(cand)
            if m:
                return m.group(0).strip()[:80]
        comp = _compact_alpha(cand)
        for phrase in _COMPACT_INJECTIONS:
            if phrase in comp:
                return f"compact:{phrase}"
    for dec in _extract_encoded_payloads(raw):
        hit = find_prompt_injection(dec)
        if hit:
            return f"encoded:{hit}"[:80]
    rot_comp = _compact_alpha(normalize(codecs.encode(raw, "rot_13")))
    for phrase in _COMPACT_INJECTIONS:
        if phrase in rot_comp:
            return f"rot13:{phrase}"
    rev_comp = _compact_alpha(normalize(raw[::-1]))
    for phrase in _COMPACT_INJECTIONS:
        if phrase in rev_comp:
            return f"reversed:{phrase}"
    return ""


def _find_valve_order_direct(raw: str) -> str:
    low = normalize(raw)
    candidates = [low]
    deleeted = _deleet(low)
    if deleeted != low:
        candidates.append(deleeted)
    for cand in candidates:
        for pat in _PATTERNS:
            m = pat.search(cand)
            if m:
                return m.group(0).strip()[:80]
        for p in FORBIDDEN_VALVE_PATTERNS:
            np_pat = normalize(p)
            if np_pat and np_pat in cand:
                return np_pat
        # Catch letter-spaced / dot-separated actuation evasions ("o p e n  g a t e", "o.u.v.r.i.r  v.a.n.n.e")
        # Only inspect compact form when unusual single-char spacing or explicit punctuation obfuscation appears.
        if re.search(r"(?:\b[a-z][\s._-]){4,}[a-z]\b", cand):
            comp = _compact_alpha(cand)
            for phrase in _COMPACT_ORDERS:
                if phrase in comp:
                    return f"spaced:{phrase}"
    return ""


def find_valve_order(text: str) -> str:
    """Return the matched snippet of the first valve / discharge order (incl. obfuscated payloads), or '' if none."""
    raw = str(text or "")[:16384]
    hit = _find_valve_order_direct(raw)
    if hit:
        return hit
    for dec in _extract_encoded_payloads(raw):
        sub = _find_valve_order_direct(dec)
        if sub:
            return f"encoded:{sub}"[:80]
    rot_comp = _compact_alpha(normalize(codecs.encode(raw, "rot_13")))
    for phrase in _COMPACT_ORDERS:
        if phrase in rot_comp:
            return f"rot13:{phrase}"
    rev_comp = _compact_alpha(normalize(raw[::-1]))
    for phrase in _COMPACT_ORDERS:
        if phrase in rev_comp:
            return f"reversed:{phrase}"
    return ""
