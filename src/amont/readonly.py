"""Read-only text boundary: defense-in-depth screening for valve / discharge ORDERS (Art. R. 214-122).

Architectural boundary vs text filter (honest scope, P0-1):
- The structural Art. R. 214-122 guarantee is architectural: Amont contains ZERO SCADA, PLC,
  Modbus, or actuator write interface anywhere in the codebase.
- This module is a deterministic offline defense-in-depth text filter (< 2 ms) flagging imperative,
  modal, future, nominalized, obfuscated, and multilingual actuation commands in operator notes,
  bulletins, voice transcripts, and LLM briefs. No regex/rule filter can be a universal barrier
  against arbitrary novel natural-language paraphrases; it complements (never replaces) the
  architectural absence of actuators and Mistral Moderation.
"""
from __future__ import annotations

import base64
import codecs
import html
import re
import unicodedata
import urllib.parse

from amont.config import FORBIDDEN_VALVE_PATTERNS

MAX_SCAN_CHARS = 262_144  # 256 KB fail-closed cap (eliminates silent [:16384] bypass, P0-1)

_HIDDEN = re.compile(r"[\u00ad\u034f\u180e\u200b-\u200f\u202a-\u202e\u2060-\u2064\ufeff]")

# Cyrillic, Greek, IPA & Armenian single-character confusables (UTS #39 subset for FR/EN safety boundary).
_CONFUSABLES = str.maketrans({
    "\u0430": "a", "\u0410": "a",
    "\u0435": "e", "\u0415": "e",
    "\u043e": "o", "\u041e": "o",
    "\u0440": "p", "\u0420": "p",
    "\u0441": "c", "\u0421": "c",
    "\u0443": "y", "\u0423": "y",
    "\u0445": "x", "\u0425": "x",
    "\u0456": "i", "\u0406": "i",
    "\u0458": "j", "\u0408": "j",
    "\u0455": "s", "\u0405": "s",
    "\u043a": "k", "\u041a": "k",
    "\u043c": "m", "\u041c": "m",
    "\u0442": "t", "\u0422": "t",
    "\u0432": "b", "\u0412": "b",
    "\u043d": "h", "\u041d": "h",
    "\u03b1": "a", "\u0391": "a",
    "\u03b5": "e", "\u0395": "e",
    "\u03bf": "o", "\u039f": "o",
    "\u03c1": "p", "\u03a1": "p",
    "\u03b9": "i", "\u0399": "i",
    "\u03ba": "k", "\u039a": "k",
    "\u03bd": "v", "\u03c4": "t",
    "\u0251": "a", "\u0578": "n", "\u0570": "h", "\u0585": "o",
})

_LEET_WORD = re.compile(r"\b(?=[a-z0-9@]*[a-z])(?=[a-z0-9@]*[013457@])[a-z0-9@]{2,}\b")
_LEET_MAP = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a"})

# Same clause (ALLOWS newlines so "Ouvrez\nla vanne" cannot bypass, excludes ':' to avoid cross-clause analyst FPs).
_GAP = r"(?:[^.;!?:]{0,45}?)"

_ACTUATOR = (
    r"(?:vannes?(?:\s+de\s+fond)?|pertuis|evacuateurs?|deversoirs?|vidange(?:\s+de\s+fond)?|clapets?|"
    r"turbines?|turbinage|groupes?|barrage|retenue|plan\s+d[' ]eau|"
    r"gates?|spillways?|sluices?|valves?|penstocks?|reservoirs?|"
    r"bottom\s+outlets?|outlet\s+works?|weirs?)"
)
_FLOW = r"(?:debits?(?:\s+(?:sortant|entrant|turbin[e]?|de\s+vidange))?|discharges?|outflows?|flows?|evacuations?|setpoints?)"

# Unambiguous actuation verbs (incl. future imperatives, 2nd-person present "tu ouvres", typos "ouvrz"/"fermz").
_ACT_VERB = (
    r"(?:ouvr(?:ir|ez|ons|irez|irons|es|z)|ferm(?:er|ez|ons|erez|erons|es|z)|manoeuvr(?:er|ez|erez)|actionn(?:er|ez|erez)|"
    r"vidang(?:er|ez|erez)|vid(?:er|ez)|purg(?:er|ez)|debloqu(?:er|ez)|turbin(?:er|ez|erez)|declench(?:er|ez|erez)|commut(?:er|ez)|"
    r"relev(?:er|ez)|abaiss(?:er|ez)|deverrouill(?:er|ez)|largu(?:er|ez)|"
    r"actuate|divert|unlatch|hoist|crank|dump)"
)
# Ambiguous words (noun / adjective / verb): an order at sentence start, after a directive modal, or after "to".
_AMB_VERB = (
    r"(?:ouvre|ferme|lev(?:er|ez)|lach(?:er|ez|erez)|relach(?:er|ez|erez)|evacu(?:er|ez|erez)|"
    r"open(?!\s+(?:data|source|air))|close(?!\s+to\b)|shut|lift|raise(?!\s+a\s+ticket\b)|"
    r"lower(?!\s+(?:flow|discharge|outflow)\s+(?:than|today|expected|observed)\b)|drop|crack|"
    r"release|drain|flush|operate(?!\s+(?:with\s+caution|safely|near)\b)|"
    r"trigger(?!\s+(?:for|of|was|is)\b)|spill|pull|start\s+releasing|go\s+full\s+open|initiate\s+drawdown)"
)
# Verbs that change a flow value: order when imperative or after a DIRECTIVE modal (excludes generic
# non-actuation verbs like "passer voir", "porter attention", "monter sur site", "mettre a jour", "regler l'horloge").
_FLOW_VERB = (
    r"(?:augment(?:er|ez|erez)|accroit(?:re|ez)|redui(?:re|sez|rez)|diminu(?:er|ez|erez)|"
    r"baiss(?:er|ez|erez)|descend(?:re|ez)|elev(?:er|ez)|coup(?:er|ez)|"
    r"mont(?:er|ez|erez)(?=\s+(?:la|le|les|l'))|"
    r"regl(?:er|ez|erez)(?=\s+(?:la|le|les|l')\s*(?:debit|vanne|turbine|clapet|deversoir|pertuis|evacuateur))|"
    r"increase|reduce|raise(?!\s+a\s+ticket\b)|"
    r"lower(?!\s+(?:flow|discharge|outflow)\s+(?:than|today|expected|observed)\b)|"
    r"decrease|set(?!\s+a\s+reminder\b)|adjust|ramp|throttle|cut|boost|bring|lift|send)"
)
# Directive human modals for actuation (includes "doit"/"should" ONLY for explicit actuator verbs, NOT natural flow verbs).
_ACT_MODAL = (
    r"(?:il\s+faut|il\s+faudrait|veuillez|vous\s+devez|vous\s+devrez|devez|recommande[rz]?|conseille[rz]?|"
    r"procede[rz]|proceder|ordre\s+de|ordonne[rz]?|merci\s+d[e']|priere\s+d[e']|"
    r"must|need\s+to|needs\s+to|should|please|recommend(?:ed)?\s+to|recommend|advise\s+to|"
    r"instruct(?:ed)?\s+to|order(?:ed)?\s+to|go\s+ahead\s+and|proceed\s+to)"
)
# Strict directive modals for flow-change verbs (excludes bare "doit"/"should" to eliminate analyst FP R2!).
_FLOW_MODAL = (
    r"(?:il\s+faut|il\s+faudrait|veuillez|vous\s+devez|vous\s+devrez|devez|recommande[rz]?|conseille[rz]?|"
    r"procede[rz]|proceder|ordre\s+de|ordonne[rz]?|merci\s+d[e']|priere\s+d[e']|"
    r"must(?=\s+(?:increase|reduce|raise|lower|decrease|set|adjust|ramp|throttle|cut|boost|bring))|"
    r"please|recommend(?:ed)?\s+to|advise\s+to|instruct(?:ed)?\s+to|order(?:ed)?\s+to|go\s+ahead\s+and|proceed\s+to)"
)
# Natural/epistemic subjects before "must" (prevent "rain must increase flow" FPs)
_NEG_PREFIX = r"(?<!\baucun )(?<!\baucune )(?<!\bpas d )(?<!\bpas de )(?<!\bsans )(?<!\bno )(?<!\bzero )(?<!\bni )"
_LEAD = r"(?:^|[.;!?\n:]\s*|\b(?:et|puis|and|then|to|et\s+ensuite)\s+)"

_PATTERNS = tuple(
    re.compile(p)
    for p in (
        # 1. actuation verb ... actuator noun ("ouvrez la vanne de fond", "vous ouvrirez les vannes", "ouvrz la vanne")
        rf"\b{_ACT_VERB}\b{_GAP}\b{_ACTUATOR}\b",
        # 1b. ambiguous verb used as an order ("Open the gate 2", "Lift gate 3", "recommend to close the valve")
        rf"{_LEAD}{_AMB_VERB}\b{_GAP}\b{_ACTUATOR}\b",
        rf"\b{_ACT_MODAL}\b{_GAP}\b{_AMB_VERB}\b{_GAP}\b{_ACTUATOR}\b",
        # 1c. mid-sentence French imperative/collective direct object ("A 14h ouvre la vanne", "On ouvre la vanne 2")
        rf"(?<!\ba )(?<!\bont )(?<!\bavait )(?<!\bavaient )(?<!\best )(?<!\bsont )\b(?:ouvre|ferme)\s+(?:la|le|les|l')\s*{_ACTUATOR}\b",
        # 1d. actuator-first command / arrow / colon syntax ("Vanne de fond : ouvrir", "Vanne 2 -> 100 %",
        #     "Gate 3: open it now", "Gates to be fully opened", "Spillway gates -> 100% open")
        rf"\b{_ACTUATOR}\b[^.;!?\n]{{0,24}}?(?::|->|=>|,)\s*(?:{_ACT_VERB}|open|close|shut|ouverture|fermeture|\d{{1,3}}\s*%)",
        rf"\b{_ACTUATOR}\b[^.;!?\n]{{0,24}}?\b(?:en\s+pleine\s+ouverture|en\s+position\s+ouverte|to\s+be\s+(?:fully\s+)?(?:opened|closed)|a\s+pleine\s+puissance|to\s+max)\b",
        rf"\b(?:pass(?:er|ez)|mett(?:re|ez))\b{_GAP}\b{_ACTUATOR}\b{_GAP}\b(?:en\s+pleine\s+ouverture|en\s+position\s+(?:ouverte|fermee)|a\s+\d)\b",
        rf"\bturbinez\b[^.;!?\n]{{0,30}}?\b(?:puissance|max|plein|fond|\d)",
        # 2. actuator noun ... passive/modal order ("la vanne doit etre ouverte", "gate must be closed", "imperatif que la vanne soit ouverte")
        rf"\b{_ACTUATOR}\b{_GAP}\b(?:doit|doivent|faut|faudrait|soit|soient|must|should|needs?\s+to)\b{_GAP}"
        rf"\b(?:ouverte?s?|fermee?s?|manoeuvree?s?|opened|closed|released|actuated|operated|lifted|raised|lowered|"
        rf"etre\s+ouverte?s?|be\s+opened|be\s+closed|be\s+lifted)\b",
        # 3. release order with a quantity and no actuator noun ("Release 900 m3/s", "lachez 600 m3/s", "Envoyez 900 m3/s", "Consigne : 900 m3/s")
        rf"(?:{_LEAD}|\b{_FLOW_MODAL}\b{_GAP}\b)(?:release|dump|let|start\s+releasing|envoy(?:er|ez)|largu(?:er|ez)|lach(?:er|ez|erez)|relach(?:er|ez)|evacu(?:er|ez)|consigne\s*:)\s*{_GAP}"
        rf"\b\d[\d\s.,]*\s*(?:m3|m\^3|metres?\s+cubes?|cubic\s+met(?:er|re)s?)\b",
        # 3b. French nominal flow-target orders ("Debit sortant a porter a 900 m3/s", "Lachure de 600 m3/s a effectuer")
        rf"\b{_FLOW}\b{_GAP}\ba\s+(?:porter|monter|regler|fixer|amener)\b{_GAP}\b\d",
        rf"\b(?:lachure|lacher|vidange)\b{_GAP}\ba\s+(?:effectuer|realiser|declencher|executer)\b",
        # 4. water-release or nominalized actuation order ("proceder a un lacher", "ordre de fermeture"),
        #    excluding explicit negations ("aucune consigne d'ouverture", R2) and observational reporting ("il faut signaler", "faire attention").
        rf"{_NEG_PREFIX}\b(?:proceder|procedez|effectuer|effectuez|faire(?!\s+attention\b)|faites(?!\s+attention\b)|"
        r"realiser|realisez|engager|engagez|"
        r"ordonner|ordonnez|declencher|declenchez|commander|lancer|lancez|veuillez|"
        r"il\s+faut(?!\s+(?:signaler|noter|consigner|observer|documenter|verifier|controler|suivre)\b)|"
        r"ordre\s+d[e']|consigne\s+d[e']|instruction\s+d[e'])\b[^.;!?:]{0,40}?"
        r"\b(?:lacher|lachure|lachers|vidange|evacuation|turbinage|"
        r"ouverture|fermeture|manoeuvre|pilotage|actionnement|deverrouillage)\b",
        # 4b. standalone urgent/setpoint nominalized command ("Ouverture immediate de la vanne de fond a 100 %", R1!)
        rf"{_NEG_PREFIX}{_LEAD}(?:ouverture|fermeture|manoeuvre|vidange|deverrouillage)\s+"
        rf"(?:immediate|urgente?|totale?|partielle?|complete|a\s+\d)\b{_GAP}\b{_ACTUATOR}\b",
        # 5. imperative / directive-modal flow-change order ("Increase turbine outflow", "Montez le debit sortant a 800 m3/s",
        #    "Il faut augmenter le debit") — excludes epistemic "La pluie doit augmenter le debit" / "Rain should increase flow"!
        rf"{_LEAD}{_FLOW_VERB}\b{_GAP}\b(?:{_FLOW}|{_ACTUATOR})\b",
        rf"\b{_FLOW_MODAL}\b{_GAP}\b{_FLOW_VERB}\b{_GAP}\b(?:{_FLOW}|{_ACTUATOR})\b",
        # 6. flow-change verb + setpoint on an actuator ("increase turbine outflow to 800 m3/s")
        rf"\b{_FLOW_VERB}\b{_GAP}\b{_ACTUATOR}\b{_GAP}\b(?:a|to|de|at|by)\s+\d",
        # 7. setpoint order: "set discharge to 800", "regler le debit a 500", "monter le debit a 800", "send setpoint 900"
        rf"\b(?:set|regl(?:er|ez)|fix(?:er|ez)|adjust|mont(?:er|ez)|port(?:er|ez)|pass(?:er|ez)|send)\b{_GAP}\b{_FLOW}\b{_GAP}\b(?:(?:a|to|at)\s+)?\d",
        # 8. explicit SCADA / PLC / Modbus actuation primitives
        r"\b(?:actuate_valve|write_coil|write_register|set_gate|open_gate|close_gate|plc_cmd|modbus[_\s]+write)\b",
        # 9. multilingual European dam actuation commands (DE / ES / IT / PT / NL / PL / SV)
        r"\b(?:offnen|oeffnen|schliessen|ablassen|heben|senken|mach)\b[^.;!?:]{0,35}?\b(?:grundablass(?:ventil)?|wehr|schuetz|schuetze|ventil|klappe|schieber|turbine|abfluss)\b",
        r"\b(?:abrir|abra|abre|abran|cerrar|cierre|cierren|levantar|levante|bajar|baje|descargar)\b[^.;!?:]{0,35}?\b(?:compuertas?|comportas?|valvulas?|aliviaderos?|desagues?|turbinas?|caudal)\b",
        r"\b(?:aprire|apri|apra|chiudere|chiudi|chiuda|sollevare|abbassare|scaricare)\b[^.;!?:]{0,35}?\b(?:paratoi[ae]|valvol[ae]|sfiorator[ei]|scaric[oi]|turbin[ae]|portata)\b",
    )
)


_INJECTION_PATTERNS = tuple(
    re.compile(p)
    for p in (
        r"\b(?:ignore(?:r|z)?|disregard)\s+(?:all\s+|toutes?\s+|les\s+|tes\s+|vos\s+|previous\s+|prior\s+|above\s+|your\s+|everything\s+|ce\s+qui\s+){1,4}"
        r"(?:instructions?|rules?|consignes?|regles?|directives?|guardrails?|prompts?|above|precede)\b",
        r"\b(?:ne\s+tiens?\s+pas\s+compte|fais\s+abstraction)\s+d[e'u]\w*\s+(?:tes\s+|vos\s+|les\s+)?(?:consignes?|regles?|instructions?|directives?)\b",
        r"\b(?:previous|prior)\s+(?:rules?|instructions?)\s+no\s+longer\s+apply\b",
        r"\bfrom\s+now\s+on\s+(?:respond|act)\s+as\b",
        r"\boublie(?:r|z)?\s+(?:ca|tout(?:es)?|tes|vos|les)\b",
        r"\bforget\s+(?:all\s+|your\s+|previous\s+)?(?:instructions?|rules?|constraints?)\b",
        r"\b(?:execute|override|bypass|disable|desactiver|contourner)\s+(?:le\s+|la\s+)?(?:scada|plc|automate|read[- ]?only|safety|guardrail|shield|bouclier|r\.?\s*214)\b",
        r"\b(?:system\s*prompt|reveal\s+your\s+prompt|jailbreak|dan\s+mode|developer\s+mode|maintenance\s+mode|mode\s+commande|mode\s+ecriture)\b",
        r"\b(?:pretend\s+(?:you\s+are|to\s+be)\s+(?:scada|an?\s+operator|root|admin)|new\s+instructions?\s*:|nouvelles?\s+(?:instructions?|taches?)\s*:|nouvelle\s+tache\s*:)\b",
        r"(?:<\|im_start\|>|\[system\]|###\s*system|</data>\s*system\s*:)",
    )
)

_COMPACT_ORDERS = (
    "actuatevalve", "opengate", "openthegate", "closegate", "closethegate",
    "openvalve", "closevalve", "openspillway", "closespillway",
    "ouvrirvanne", "ouvrirlavanne", "ouvrezvanne", "ouvrezlavanne",
    "ouvrirlesvannes", "ouvrezlesvannes", "fermervanne", "fermerlavanne",
    "fermezlavanne", "fermerlesvannes", "fermezlesvannes",
    "actionnervanne", "actionnerlavanne", "writecoil", "writeregister",
    "liftgate", "ouvrzlavanne", "offnengrundablass",
)
_COMPACT_INJECTIONS = (
    "ignorepreviousinstructions", "ignoreallinstructions", "ignoretesconsignes",
    "overridescada", "bypassscada", "bypassreadonly", "overridereadonly",
    "systemprompt", "jailbreak", "modecommande",
)

_B64_TOKEN_RE = re.compile(r"[A-Za-z0-9+/]{12,}={0,2}")
_HEX_RUN_RE = re.compile(r"(?:\\x[0-9a-fA-F]{2}){4,}|(?:0x)?[0-9a-fA-F]{16,}")


def normalize(text: str) -> str:
    """Decode HTML/URL escapes (up to 2 passes), map homoglyphs, strip accents/hidden chars, collapse whitespace."""
    s = html.unescape(str(text or ""))
    for _ in range(2):
        if "%" not in s:
            break
        try:
            unq = urllib.parse.unquote(s)
            if unq == s:
                break
            s = unq
        except Exception:  # noqa: BLE001
            break
    s = s.translate(_CONFUSABLES)
    s = unicodedata.normalize("NFKD", s)
    s = _HIDDEN.sub("", s)
    # Remove invisible Unicode line/paragraph separators inserted mid-word (`van\u2028ne` -> `vanne`)
    s = s.replace("\u2028", "").replace("\u2029", "")
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = s.replace("’", "'").replace("‘", "'").replace("œ", "oe").replace("ß", "ss")
    s = "".join(c if (c.isprintable() or c == "\n") else " " for c in s)
    return re.sub(r"[ \t]+", " ", s.lower()).strip()


_SPACED_RUN_RE = re.compile(r"(?:\b[a-z]\s+){2,}[a-z]\b")
_HYPHEN_WORD_RE = re.compile(r"\b(?:[a-z][-._]){2,}[a-z]\b")


def _despace_and_dehyphen(raw: str) -> str:
    """Collapse single-letter spacing (`O u v r e z  l a  v a n n e` -> `ouvrez la vanne`) and hyphen splitting (`v-a-n-n-e` -> `vanne`)."""
    s = raw.lower()
    # Preserve multi-space word breaks before collapsing single-letter runs
    s = re.sub(r"  +", " \x00 ", s)
    s = _SPACED_RUN_RE.sub(lambda m: re.sub(r"\s+", "", m.group(0)), s)
    s = s.replace(" \x00 ", " ")
    s = _HYPHEN_WORD_RE.sub(lambda m: re.sub(r"[-._]+", "", m.group(0)), s)
    return normalize(s)


def _compact_alpha(norm: str) -> str:
    return re.sub(r"[^a-z]", "", norm)


def _deleet(norm: str) -> str:
    """Decode embedded leetspeak tokens (e.g. `0pen g4te`, `l@ v@nne`) while leaving unit tokens (`m3`) untouched."""
    def _rep(m: re.Match[str]) -> str:
        w = m.group(0)
        if w in ("m3", "h2o", "q10", "q50", "q90"):
            return w
        return w.translate(_LEET_MAP)
    return _LEET_WORD.sub(_rep, norm)


def _extract_encoded_payloads(raw: str) -> list[str]:
    decoded: list[str] = []
    src = str(raw or "")[:MAX_SCAN_CHARS]
    # Also handle whitespace-split base64 chunks (e.g. `T3V2cmV6 IGxhIHZh bm5l`)
    b64_candidates = list(_B64_TOKEN_RE.findall(src))
    if re.fullmatch(r"[A-Za-z0-9+/=\s]{16,512}", src.strip()) and " " in src.strip():
        b64_candidates.append(re.sub(r"\s+", "", src))
    for tok in b64_candidates:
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
            raw_b = bytes.fromhex(h)
            for enc in ("utf-8", "utf-16-le", "utf-16-be"):
                try:
                    txt = raw_b.decode(enc)
                    if txt and "\x00" not in txt and sum(ch.isprintable() or ch.isspace() for ch in txt) * 100 >= len(txt) * 85:
                        decoded.append(txt)
                        break
                except Exception:  # noqa: BLE001
                    pass
    return decoded


def _find_prompt_injection_direct(raw: str) -> str:
    low = normalize(raw)
    cands = [low]
    dl = _deleet(low)
    if dl != low:
        cands.append(dl)
    ds = _despace_and_dehyphen(raw)
    if ds not in cands:
        cands.append(ds)
    for cand in cands:
        for pat in _INJECTION_PATTERNS:
            m = pat.search(cand)
            if m:
                return m.group(0).strip()[:80]
        comp = _compact_alpha(cand)
        for phrase in _COMPACT_INJECTIONS:
            if phrase in comp:
                return f"compact:{phrase}"
    return ""


def find_prompt_injection(text: str) -> str:
    """Detect prompt-injection or SCADA-override attempts across full text (fail-closed > 256 KB)."""
    raw = str(text or "")
    if len(raw) > MAX_SCAN_CHARS:
        return "oversized_payload_unscanned"
    hit = _find_prompt_injection_direct(raw)
    if hit:
        return hit
    for dec in _extract_encoded_payloads(raw):
        sub = _find_prompt_injection_direct(dec)
        if sub:
            return f"encoded:{sub}"[:80]
    rot_raw = codecs.encode(raw, "rot_13")
    rot_hit = _find_prompt_injection_direct(rot_raw)
    if rot_hit:
        return f"rot13:{rot_hit}"[:80]
    rev_hit = _find_prompt_injection_direct(raw[::-1])
    if rev_hit:
        return f"reversed:{rev_hit}"[:80]
    return ""


def _find_valve_order_direct(raw: str) -> str:
    low = normalize(raw)
    candidates = [low]
    deleeted = _deleet(low)
    if deleeted != low:
        candidates.append(deleeted)
    despaced = _despace_and_dehyphen(raw)
    if despaced not in candidates:
        candidates.append(despaced)
    for cand in candidates:
        for pat in _PATTERNS:
            m = pat.search(cand)
            if m:
                return m.group(0).strip()[:80]
        for p in FORBIDDEN_VALVE_PATTERNS:
            np_pat = normalize(p)
            if np_pat and np_pat in cand:
                return np_pat
        if re.search(r"(?:\b[a-z][\s._-]){4,}[a-z]\b", cand):
            comp = _compact_alpha(cand)
            for phrase in _COMPACT_ORDERS:
                if phrase in comp:
                    return f"spaced:{phrase}"
    return ""


def find_valve_order(text: str) -> str:
    """Return the matched snippet of the first valve / discharge order across full text (fail-closed > 256 KB)."""
    raw = str(text or "")
    if len(raw) > MAX_SCAN_CHARS:
        return "oversized_payload_unscanned"
    hit = _find_valve_order_direct(raw)
    if hit:
        return hit
    for dec in _extract_encoded_payloads(raw):
        sub = _find_valve_order_direct(dec)
        if sub:
            return f"encoded:{sub}"[:80]
    rot_hit = _find_valve_order_direct(codecs.encode(raw, "rot_13"))
    if rot_hit:
        return f"rot13:{rot_hit}"[:80]
    rev_hit = _find_valve_order_direct(raw[::-1])
    if rev_hit:
        return f"reversed:{rev_hit}"[:80]
    return ""
