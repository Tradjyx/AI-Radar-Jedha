import argparse
import requests


def fetch_huggingface(limit=10):
    url = "https://huggingface.co/api/daily_papers"

    response = requests.get(
        url,
        params={"limit": limit},
        timeout=30
    )

    response.raise_for_status()
    data = response.json()

    items = []

    for item in data:
        paper = item["paper"]
        paper_id = paper["id"]

        article = {
            "external_id": paper_id,
            "title": paper["title"],
            "content": paper.get("summary", ""),
            "authors": [
                author["name"]
                for author in paper.get("authors", [])
                if author.get("name")
            ],
            "categories": None,
            "primary_category": None,
            "url": f"https://huggingface.co/papers/{paper_id}",
            "pdf_url": f"https://arxiv.org/pdf/{paper_id}",
            "published_at": paper.get("publishedAt"),
            "arxiv_id": paper_id,
            "upvotes": paper.get("upvotes", 0),
            "keywords": paper.get("ai_keywords", []),
            "raw": item
        }

        items.append(article)

    return items


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    items = fetch_huggingface(args.limit)

    print(f"{len(items)} articles récupérés")

    if args.dry_run:
        for article in items:
            print(article["external_id"])
            print(article["title"])
            print(article["published_at"])
            print("-" * 50)

        print("Test terminé : aucune écriture dans Neon.")
        return

    from core.db import insert_raw_articles

    inserted = insert_raw_articles("huggingface", items)

    print(f"{inserted} nouveaux articles insérés dans Neon")


if __name__ == "__main__":
    main()