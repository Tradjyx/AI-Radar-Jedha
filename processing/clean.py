"""Nettoyage : raw_articles (brut) -> articles (propre et structuré).

Principe : raw_articles garde la version d'origine renvoyée par la source. Le nettoyage la
relit et écrit une ligne dans articles (reliée par raw_id). On peut donc relancer le script
après avoir changé une règle (--all), sans rien perdre.
Les éléments qui ne passent pas le contrôle qualité restent dans raw_articles uniquement.

Exemples :
    python -m processing.clean --dry-run        # montre les changements, n'écrit rien
    python -m processing.clean                  # traite les bruts pas encore nettoyés
    python -m processing.clean --all            # retraite tout (après un changement de règle)
"""
import argparse
import html
import re
import unicodedata

from processing.themes import assign_theme

# --- LaTeX (fréquent dans les résumés arXiv) --------------------------------------------

# commandes qui entourent du texte : \emph{mot} -> mot
LATEX_TEXT_CMDS = r"\\(?:emph|textbf|textit|texttt|textsc|textrm|text|mathrm|mathbf|mathit|mathcal|mathbb|operatorname|underline)\s*\{([^{}]*)\}"

# symboles courants -> caractère lisible
LATEX_SYMBOLS = {
    r"\ge": "≥", r"\geq": "≥", r"\le": "≤", r"\leq": "≤", r"\neq": "≠", r"\approx": "≈",
    r"\sim": "~", r"\times": "×", r"\cdot": "·", r"\pm": "±", r"\to": "→", r"\rightarrow": "→",
    r"\leftarrow": "←", r"\infty": "∞", r"\in": "∈", r"\sum": "Σ", r"\%": "%", r"\&": "&",
    r"\_": "_", r"\#": "#", r"\$": "$",
    r"\alpha": "α", r"\beta": "β", r"\gamma": "γ", r"\delta": "δ", r"\epsilon": "ε",
    r"\varepsilon": "ε", r"\theta": "θ", r"\lambda": "λ", r"\mu": "μ", r"\pi": "π",
    r"\rho": "ρ", r"\sigma": "σ", r"\tau": "τ", r"\phi": "φ", r"\omega": "ω", r"\Delta": "Δ",
    r"\ell": "ℓ", r"\ldots": "…", r"\dots": "…", r"\cdots": "…",
}
# les plus longues d'abord, pour que \geq passe avant \ge
LATEX_SYMBOL_RE = re.compile(
    "|".join(re.escape(k) for k in sorted(LATEX_SYMBOLS, key=len, reverse=True)) + r"(?![a-zA-Z])"
)


def strip_latex(text):
    for _ in range(3):  # gère les commandes imbriquées : \textbf{\emph{x}}
        text = re.sub(LATEX_TEXT_CMDS, r"\1", text)
    text = LATEX_SYMBOL_RE.sub(lambda m: LATEX_SYMBOLS[m.group(0)], text)
    text = re.sub(r"\\(?:cite|ref|label|url)\s*\{[^{}]*\}", "", text)   # références : inutiles
    # $x$ -> x ; sans toucher aux prix ("$5 to $10" : pas de collage espace/dollar)
    text = re.sub(r"\$(?=\S)([^$\n]{1,200}?)(?<=\S)\$", r"\1", text)
    text = re.sub(r"\\([a-zA-Z]+)", r"\1", text)                        # \cmd restante -> cmd
    text = re.sub(r"[{}]", "", text)
    text = re.sub(r"\^\s*(\w)", r"^\1", text)
    return text


# --- HTML (Hacker News, flux RSS) ----------------------------------------------------------

# liste fermée de balises, pour ne pas abîmer du texte comme "github.com/<org>/repo"
HTML_TAG_RE = re.compile(
    r"</?(?:p|br|a|div|span|b|i|em|strong|code|pre|ul|ol|li|img|h[1-6]|blockquote|figure|figcaption|table|tr|td|th|hr|sup|sub|small)\b[^>]*>",
    re.IGNORECASE,
)


def strip_html(text):
    text = re.sub(r"<(?:script|style)\b.*?</(?:script|style)>", " ", text, flags=re.S | re.I)
    text = re.sub(r"<!--.*?-->", " ", text, flags=re.S)
    text = re.sub(r"<(?:br|/p|/li|/h[1-6])\b[^>]*>", "\n", text, flags=re.I)  # garde les paragraphes
    text = HTML_TAG_RE.sub(" ", text)
    return html.unescape(text)  # &amp; -> &, &#39; -> '


# --- Texte général ---------------------------------------------------------------------------

URL_RE = re.compile(r"https?://[^\s)\]}>,;]+")


def normalize_whitespace(text):
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\u00a0", " ").replace("\u200b", "")
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r" +([,;:!?)\]]|\.(?!\d))", r"\1", text)   # "mot ," -> "mot," (pas ".001")
    text = re.sub(r"([(\[]) +", r"\1", text)          # "( mot" -> "(mot"
    return text.strip()


def clean_text(text):
    if not text:
        return ""
    text = strip_html(text)
    text = strip_latex(text)
    return normalize_whitespace(text)


def extract_links(text):
    return sorted({u.rstrip(".") for u in URL_RE.findall(text or "")})


# --- Langue (heuristique légère, sans dépendance) ---------------------------------------------

STOPWORDS = {
    "en": {"the", "and", "of", "to", "in", "is", "that", "for", "we", "with", "this", "on", "are", "as", "by"},
    "fr": {"le", "la", "les", "et", "des", "est", "une", "pour", "dans", "que", "du", "sur", "nous", "avec", "par"},
}


def detect_language(text):
    words = re.findall(r"[a-zà-ÿ]+", text.lower())
    if len(words) < 20:
        return None  # trop court pour décider
    scores = {lang: sum(w in sw for w in words) / len(words) for lang, sw in STOPWORDS.items()}
    lang, score = max(scores.items(), key=lambda kv: kv[1])
    return lang if score > 0.05 else None


# --- Contrôle qualité ------------------------------------------------------------------------

MIN_CONTENT = 100  # caractères


def quality_issues(title, content):
    issues = []
    if not title:
        issues.append("titre vide")
    if len(content) < MIN_CONTENT:
        issues.append(f"contenu trop court (<{MIN_CONTENT} caractères)")
    if re.search(r"(?i)\b(this|the) (paper|article|submission) (has been|is) withdrawn\b", content):
        issues.append("papier retiré")
    return issues


def clean_article(payload):
    """Prend le payload brut d'une source (dict) et renvoie les champs de la table articles,
    plus des informations de contrôle (language, links, quality_issues) non stockées pour
    l'instant, faute de colonnes dans db/schema.sql."""
    title = clean_text(payload.get("title", "")).replace("\n", " ")
    abstract = clean_text(payload.get("content", ""))
    return {
        "title": title,
        "abstract": abstract,
        "authors": payload.get("authors") or None,
        "categories": payload.get("categories") or None,
        "primary_category": payload.get("primary_category"),
        "url": payload.get("url"),
        "pdf_url": payload.get("pdf_url"),
        "published_at": payload.get("published_at") or None,
        "theme": assign_theme(title, abstract, payload.get("categories")),
        # contrôle
        "language": detect_language(f"{title} {abstract}"),
        "links": extract_links(payload.get("content", "")),
        "quality_issues": quality_issues(title, abstract),
    }


ARTICLE_COLUMNS = ["title", "abstract", "authors", "categories", "primary_category",
                   "url", "pdf_url", "published_at", "theme"]

UPSERT_SQL = f"""
INSERT INTO articles (raw_id, {", ".join(ARTICLE_COLUMNS)})
VALUES (%(raw_id)s, {", ".join(f"%({c})s" for c in ARTICLE_COLUMNS)})
ON CONFLICT (raw_id) DO UPDATE SET
    {", ".join(f"{c} = EXCLUDED.{c}" for c in ARTICLE_COLUMNS)},
    processed_at = now()
"""


def process(conn, reprocess_all=False, source=None, dry_run=False):
    """Nettoie les raw_articles et remplit articles. Renvoie un petit bilan (dict)."""
    where, params = [], []
    if not reprocess_all:
        where.append("a.id IS NULL")          # pas encore de version propre
    if source:
        where.append("r.source = %s")
        params.append(source)
    sql = ("SELECT r.id, r.source, r.payload FROM raw_articles r "
           "LEFT JOIN articles a ON a.raw_id = r.id"
           + (" WHERE " + " AND ".join(where) if where else "") + " ORDER BY r.id")
    rows = conn.execute(sql, params).fetchall()

    to_write, rejected, changed, themes = [], [], 0, {}
    for r in rows:
        c = clean_article(r["payload"])
        if c["quality_issues"]:
            rejected.append((c["title"][:70] or f"raw_id={r['id']}", c["quality_issues"]))
            continue
        if c["abstract"] != " ".join((r["payload"].get("content") or "").split()):
            changed += 1
            if dry_run and changed <= 5:
                show_diff(r["payload"].get("content", ""), c["abstract"], c["title"])
        themes[c["theme"]] = themes.get(c["theme"], 0) + 1
        to_write.append({"raw_id": r["id"], **{k: c[k] for k in ARTICLE_COLUMNS}})

    if not dry_run and to_write:
        with conn.cursor() as cur:
            cur.executemany(UPSERT_SQL, to_write)
    return {"examined": len(rows), "written": 0 if dry_run else len(to_write),
            "changed": changed, "rejected": rejected, "themes": themes}


# --- Script ----------------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Nettoyage raw_articles -> articles")
    parser.add_argument("--all", action="store_true", help="retraite aussi les articles déjà nettoyés")
    parser.add_argument("--dry-run", action="store_true", help="affiche les changements sans écrire")
    parser.add_argument("--source", help="limite à une source (ex. arxiv)")
    args = parser.parse_args()

    from core.db import get_connection

    with get_connection() as conn:
        report = process(conn, args.all, args.source, args.dry_run)

    print(f"{report['examined']} bruts examinés, {report['changed']} textes modifiés par le nettoyage, "
          f"{len(report['rejected'])} rejetés, {report['written']} écrits dans articles")
    if report["themes"]:
        print("Thèmes : " + ", ".join(f"{t} {n}" for t, n in
                                      sorted(report["themes"].items(), key=lambda kv: -kv[1])))
    for title, issues in report["rejected"][:10]:
        print(f"  ⚠ {title} -> {', '.join(issues)}")
    if args.dry_run:
        print("(dry-run : rien n'a été écrit)")


def show_diff(before, after, title):
    """Affiche le premier passage qui change, avant / après."""
    before = " ".join(before.split())
    i = next((k for k, (a, b) in enumerate(zip(before, after)) if a != b), min(len(before), len(after)))
    print(f"\n• {title[:80]}")
    print(f"  avant : …{before[max(0, i - 40):i + 80]}…")
    print(f"  après : …{after[max(0, i - 40):i + 80]}…")


if __name__ == "__main__":
    main()

