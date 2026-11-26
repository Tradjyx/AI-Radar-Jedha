"""Teste rapidement chaque source : récupère 10 articles et affiche
les champs du contrat de données (titre, url, date, longueur du texte).

Installation : pip install requests feedparser
Lancement    : python check_sources.py
"""
import time

import feedparser
import requests

HEADERS = {"User-Agent": "ai-radar-student-project"}
N = 10


def show(name, items):
    print(f"\n=== {name} : {len(items)} articles ===")
    for it in items:
        print(f"- {it['published_at'][:10]} | {it['title'][:80]}")
        print(f"  {it['url']} | texte : {len(it['content'])} caractères")


def check_arxiv():
    # API publique, flux Atom. Règle d'usage : 1 requête toutes les 3 s maximum.
    url = (
        "http://export.arxiv.org/api/query?search_query=cat:cs.AI+OR+cat:cs.CL"
        f"&sortBy=submittedDate&sortOrder=descending&max_results={N}"
    )
    feed = feedparser.parse(requests.get(url, headers=HEADERS, timeout=30).text)
    return [
        {"title": e.title.replace("\n", " "), "url": e.link,
         "published_at": e.published, "content": e.summary}
        for e in feed.entries
    ]


def check_hackernews():
    # Recherche Algolia sur Hacker News : histoires récentes contenant "LLM".
    url = "https://hn.algolia.com/api/v1/search_by_date"
    params = {"query": "LLM", "tags": "story", "hitsPerPage": N}
    hits = requests.get(url, params=params, headers=HEADERS, timeout=30).json()["hits"]
    return [
        {"title": h["title"], "url": h.get("url") or f"https://news.ycombinator.com/item?id={h['objectID']}",
         "published_at": h["created_at"], "content": h.get("story_text") or ""}
        for h in hits
    ]


def check_huggingface(date=None):
    # Papiers mis en avant chaque jour sur Hugging Face (endpoint vérifié le 24/11/2026).
    # - date="AAAA-MM-JJ" : tous les papiers de ce jour-là (idéal pour la collecte quotidienne)
    # - sans date : les plus récents, limités à N
    # L'id d'un papier HF est son identifiant arXiv : on le garde pour dédoublonner avec arXiv.
    params = {"date": date} if date else {"limit": N}
    data = requests.get("https://huggingface.co/api/daily_papers", params=params,
                        headers=HEADERS, timeout=30).json()
    items = []
    for p in data:
        paper = p["paper"]
        items.append({
            "title": paper["title"],
            "url": f"https://huggingface.co/papers/{paper['id']}",
            # date de publication du papier ; à défaut, date de mise en avant sur HF
            "published_at": paper.get("publishedAt") or p.get("publishedAt", ""),
            "content": paper.get("summary", ""),
            # champs en plus, utiles pour le traitement (rangés dans la colonne raw)
            "arxiv_id": paper["id"],
            "upvotes": paper.get("upvotes", 0),
            "keywords": paper.get("ai_keywords", []),
            "github": paper.get("githubRepo"),
        })
    return items


def check_rss(feed_url):
    # Pour un blog ou un média : collez l'adresse de son flux RSS.
    feed = feedparser.parse(feed_url)
    return [
        {"title": e.get("title", ""), "url": e.get("link", ""),
         "published_at": e.get("published", e.get("updated", "")),
         "content": e.get("summary", "")}
        for e in feed.entries[:N]
    ]


if __name__ == "__main__":
    checks = {
        "arXiv": check_arxiv,
        "Hacker News": check_hackernews,
        "Hugging Face": check_huggingface,
        # "Blog X": lambda: check_rss("https://.../feed.xml"),
    }
    for name, fn in checks.items():
        try:
            show(name, fn())
        except Exception as err:  # une source qui casse ne doit pas bloquer les autres
            print(f"\n=== {name} : ÉCHEC -> {err!r}")
        time.sleep(3)