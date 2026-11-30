"""Repère une période dans la question : "la semaine dernière", "il y a 3 semaines"...

    find_period("Quoi de neuf la semaine dernière ?")    ->  (7, 14)
    remove_period("Quoi de neuf la semaine dernière ?")  ->  "Quoi de neuf ?"

Le résultat de find_period est (plus_récent, plus_ancien) en jours : on veut les articles
publiés il y a au moins `plus_récent` jours et au plus `plus_ancien` jours. Sans période : None.
remove_period enlève l'expression de temps : elle ne parle pas du sujet et brouille la recherche.
"""
import re
import unicodedata

NOMBRES = {"un": 1, "une": 1, "deux": 2, "trois": 3, "quatre": 4, "cinq": 5, "six": 6,
           "sept": 7, "huit": 8, "neuf": 9, "dix": 10, "onze": 11, "douze": 12}
UNITES = {"jour": 1, "semaine": 7, "mois": 30}  # une unité en nombre de jours

NOMBRE = r"(\d+|" + "|".join(NOMBRES) + r")"
UNITE = r"(jour|semaine|mois)s?"

# "il y a 3 semaines" : la période autour de ce moment-là
IL_Y_A = re.compile(rf"\bil y a {NOMBRE} {UNITE}\b")
# "depuis 2 semaines", "les 5 derniers jours" : de maintenant jusqu'à N unités en arrière
DEPUIS = re.compile(rf"\bdepuis {NOMBRE} {UNITE}\b")
DERNIERS = re.compile(rf"\b{NOMBRE} dernier(?:e)?s? {UNITE}\b")

# Expressions fixes, de la plus précise à la moins précise : (plus_récent, plus_ancien)
FIXES = [
    (re.compile(r"\bsemaine (?:derniere|passee)\b"), (7, 14)),
    (re.compile(r"\bmois (?:dernier|passe)\b"), (30, 60)),
    (re.compile(r"\b(?:cette semaine|derniers jours|dernieres 24 heures)\b"), (0, 7)),
    (re.compile(r"\bce mois(?:-ci)?(?!\w)"), (0, 30)),
    (re.compile(r"\baujourd'hui\b"), (0, 1)),
    (re.compile(r"\bhier\b"), (0, 2)),
]
# Petits mots collés devant l'expression : "de la semaine dernière", "du mois dernier"...
MOTS_AVANT = re.compile(r"(?:\b(?:depuis|pendant|durant|dans|sur|de|du|des|la|le|les|l'|cette|ces|ce)\s*)+$",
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


def to_number(word):
    return int(word) if word.isdigit() else NOMBRES[word]


def search_period(question):
    """Renvoie ((plus_récent, plus_ancien), (début, fin)) ou None.
    (début, fin) = où se trouve l'expression dans le texte simplifié."""
    text, _ = simplify(question)

    found = IL_Y_A.search(text)
    if found:
        days = to_number(found.group(1)) * UNITES[found.group(2)]
        margin = max(1, UNITES[found.group(2)] // 2)
        return (max(0, days - margin), days + margin), found.span()

    for pattern in (DEPUIS, DERNIERS):
        found = pattern.search(text)
        if found:
            return (0, to_number(found.group(1)) * UNITES[found.group(2)]), found.span()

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
