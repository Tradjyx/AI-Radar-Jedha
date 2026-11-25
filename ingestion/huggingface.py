import requests


def fetch_huggingface():
    url = "https://huggingface.co/api/daily_papers"

    response = requests.get(
        url,
        params={"limit": 10},
        timeout=30
    )

    response.raise_for_status()

    return response.json()


if __name__ == "__main__":
    data = fetch_huggingface()

    print(f"{len(data)} articles récupérés")

    for item in data:
        paper = item["paper"]

        print("Titre :", paper["title"])
        print("Identifiant :", paper["id"])
        print("Date :", paper.get("publishedAt"))
        print("-" * 50)