"""Repère une période dans la question : "la semaine dernière", "il y a 3 semaines"...

    find_period("Quoi de neuf la semaine dernière ?")    ->  (7, 14)
    remove_period("Quoi de neuf la semaine dernière ?")  ->  "Quoi de neuf?"

Le résultat de find_period est (plus_récent, plus_ancien) en jours : on veut les articles
publiés il y a au moins `plus_récent` jours et au plus `plus_ancien` jours (None = sans limite).
Sans période : None. remove_period enlève l'expression de temps : elle ne parle pas du sujet
et brouille la recherche.

Ce sont des motifs écrits d'avance (pas de la compréhension) : une tournure qu'on n'a pas prévue
n'est pas reconnue, et la question est alors traitée sans filtre de dates.
"""
import re
import unicodedata

NOMBRES = {"un": 1, "une": 1, "deux": 2, "trois": 3, "quatre": 4, "cinq": 5, "six": 6,
           "sept": 7, "huit": 8, "neuf": 9, "dix": 10, "onze": 11, "douze": 12}

# Les motifs sont écrits sur du texte sans accents ni majuscules (voir simplify)
NOMBRE = r"(\d+|" + "|".join(sorted(NOMBRES, key=len, reverse=True)) + r")"
UNITE = r"(jours?|semaines?|sem|mois)\b"
IL_Y_A = r"\b(?:il\s+)?y\s*'?\s*a\b"          # "il y a", "il y'a", "y a", "y'a", "ya"

QUELQUES_JOURS = re.compile(rf"{IL_Y_A}\s+quelques\s+jours?\b")
PLUS_DE = re.compile(rf"{IL_Y_A}\s+plus\s+de\s+{NOMBRE}\s*{UNITE}")
MOINS_DE = re.compile(rf"{IL_Y_A}\s+moins\s+de\s+{NOMBRE}\s*{UNITE}")
IL_Y_A_N = re.compile(rf"{IL_Y_A}\s*{NOMBRE}\s*{UNITE}")           # la période autour de ce moment
DEPUIS = re.compile(rf"\bdepuis\s+{NOMBRE}\s*{UNITE}")             # de maintenant à N unités en arrière
DERNIERS = re.compile(rf"\b{NOMBRE}\s+derni(?:er|ere)s?\s+{UNITE}")  # "les 5 derniers jours"

# Expressions fixes, de la plus précise à la moins précise : (plus_récent, plus_ancien)
FIXES = [
    (re.compile(r"\bavant[-\s]hier\b"), (1, 3)),
    (re.compile(r"\bsemaine\s+(?:derniere|passee?|precedente|d'avant)\b"), (7, 14)),
    (re.compile(r"\bmois\s+(?:dernier|passee?|precedent|d'avant)\b"), (30, 60)),
    (re.compile(r"\b(?:cette\s+semaine|derniers\s+jours|dernieres\s+24\s+heures)\b"), (0, 7)),
    (re.compile(r"\bce\s+mois(?:-ci)?(?!\w)"), (0, 30)),
    (re.compile(r"\baujourd'hui\b"), (0, 1)),
    (re.compile(r"\bhier\b"), (0, 2)),
]
# Petits mots collés devant l'expression : "de la semaine dernière", "du mois dernier"...
MOTS_AVANT = re.compile(r"(?:\b(?:depuis|pendant|durant|dans|sur|de|du|des|la|le|les|cette|ces|ce)\s*|\b[ld]')+$",
                        re.IGNORECASE)


def simplify(text):
    """Minuscules, sans accents, apostrophes droites : "Semaine dernière" -> "semaine derniere".
    Renvoie aussi, pour chaque lettre du résultat, sa position dans le texte d'origine."""
    simple, positions = [], []
    for i, char in enumerate(text.lower().replace("’", "'")):
        for c in unicodedata.normalize("NFD", char):
            if unicodedata.category(c) != "Mn":
                simple.append(c)
                positions.append(i)
    return "".join(simple), positions


def to_days(number, unit):
    """"3", "semaines" -> 21."""
    count = int(number) if number.isdigit() else NOMBRES[number]
    return count * (1 if unit.startswith("j") else 7 if unit.startswith("sem") else 30)


def unit_days(unit):
    return to_days("1", unit)


def search_period(question):
    """Renvoie ((plus_récent, plus_ancien), (début, fin)) ou None.
    (début, fin) = où se trouve l'expression dans le texte simplifié."""
    text, _ = simplify(question)

    found = QUELQUES_JOURS.search(text)
    if found:
        return (2, 7), found.span()

    found = PLUS_DE.search(text)
    if found:
        return (to_days(*found.groups()), None), found.span()

    found = MOINS_DE.search(text)
    if found:
        return (0, to_days(*found.groups())), found.span()

    found = IL_Y_A_N.search(text)
    if found:
        days = to_days(*found.groups())
        margin = max(1, unit_days(found.group(2)) // 2)
        return (max(0, days - margin), days + margin), found.span()

    for pattern in (DEPUIS, DERNIERS):
        found = pattern.search(text)
        if found:
            return (0, to_days(*found.groups())), found.span()

    for pattern, period in FIXES:
        found = pattern.search(text)
        if found:
            return period, found.span()
    return None


def find_period(question):
    """Renvoie (plus_récent, plus_ancien) en jours, ou None si la question n'a pas de période."""
    found = search_period(question)
    return found[0] if found else None


def remove_period(question):
    """La question sans son expression de temps. Sans période, elle est renvoyée telle quelle."""
    found = search_period(question)
    if not found:
        return question
    _, (start, end) = found
    _, positions = simplify(question)
    first, last = positions[start], positions[end - 1] + 1  # position dans le texte d'origine
    before = MOTS_AVANT.sub("", question[:first])
    cleaned = re.sub(r"\s+", " ", before + " " + question[last:])
    cleaned = cleaned.replace(" ?", "?").strip(" ,;:")
    return cleaned or question
