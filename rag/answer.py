"""Réponse du radar à une question : on cherche les articles les plus proches (rag/retrieval.py),
puis Qwen répond d'après leurs abstracts seulement, en citant ses sources [1], [2]…

    python -m rag.answer "Comment donner une mémoire à long terme à un agent ?"
"""
import re
import sys
from pathlib import Path

from core import llm
from rag.context import build_context
from rag.period import find_period, remove_period
from rag.retrieval import retrieve_articles
from rag.translate import to_english

MODEL = "qwen/qwen3.7-flash"
PROMPT = Path(__file__).with_name("answer_prompt.txt").read_text()
# Choisis avec une grille de 10 questions : les articles utiles sont au-dessus de 0,45,
# les questions hors sujet (football, MCP) restent en dessous de 0,42. 8 sources : l'article
# attendu n'est pas toujours dans les 5 premiers ; Qwen ne cite ensuite que les utiles.
LIMIT, MIN_SIMILARITY = 8, 0.45
NO_SOURCE = "Le radar n'a pas d'article sur ce sujet."
NO_SOURCE_PERIOD = "Le radar n'a pas d'article sur ce sujet pour cette période."


def cited_numbers(text):
    """Numéros des sources citées dans la réponse : [1], [2, 3], [4; 5], [6-8]…"""
    numbers = set()
    for group in re.findall(r"\[([\d\s,;–-]+)\]", text):
        for first, last in re.findall(r"(\d+)(?:\s*[–-]\s*(\d+))?", group):
            numbers.update(range(int(first), int(last or first) + 1))
    return numbers


def answer(question, limit=LIMIT, min_similarity=MIN_SIMILARITY, max_id=None, now=None):
    """Renvoie {answer, sources, other_sources, cost}. Sans article assez proche, Qwen n'est pas appelé.

    sources = les articles cités dans la réponse ; other_sources = les articles trouvés mais pas
    cités par Qwen (affichés à part : seules les sources citées servent au profil).

    Qwen lit les abstracts (build_context), jamais les fiches françaises, qui résument trop
    et contiennent parfois des erreurs. Les fiches servent seulement à afficher les sources."""
    period = find_period(question)  # ex. "la semaine dernière" -> (7, 14), sinon None
    min_days, days = period or (None, None)
    # On cherche avec la question sans son expression de temps (elle ne parle pas du sujet) et
    # traduite en anglais (les articles sont en anglais) ; Qwen, lui, reçoit la question d'origine.
    search_text, translation_cost = to_english(remove_period(question))
    articles = retrieve_articles(search_text, limit=limit, min_similarity=min_similarity,
                                 days=days, min_days=min_days, max_id=max_id, now=now)
    if not articles:
        return {"answer": NO_SOURCE_PERIOD if period else NO_SOURCE, "sources": [],
                "other_sources": [], "cost": translation_cost}
    messages = [{"role": "system", "content": PROMPT},
                {"role": "user", "content": f"{build_context(articles)}\n\nQuestion : {question}"}]
    text, cost = llm.ask(MODEL, messages, max_tokens=400)
    cited = cited_numbers(text)  # les sources citées dans la réponse ; les autres sont à part
    found = [{"n": n, "id": a["id"], "title": a["title"], "url": a["url"],
              "published_at": a["published_at"], "summary": a["summary"],
              "abstract": a["abstract"], "similarity": round(a["similarity"], 3)}
             for n, a in enumerate(articles, start=1)]
    return {"answer": text.strip(),
            "sources": [s for s in found if s["n"] in cited],
            "other_sources": [s for s in found if s["n"] not in cited],
            "cost": cost + translation_cost}


if __name__ == "__main__":
    result = answer(" ".join(sys.argv[1:]) or input("Pose ta question : "))
    print(result["answer"], "\n")
    for s in result["sources"]:
        print(f"[{s['n']}] ({s['similarity']}) {str(s['published_at'])[:10]} {s['title']}\n    {s['url']}")
    print(f"\nCoût : {result['cost']:.5f} $")
