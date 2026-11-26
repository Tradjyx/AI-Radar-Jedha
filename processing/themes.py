"""Classification des articles par thème (une seule étiquette par article).

Principe : un score par thème, calculé sur ce que toutes les sources ont en commun après
le nettoyage (titre + résumé), plus un bonus quand l'article a des catégories arXiv.
- mot-clé trouvé dans le titre : +3 ;
- mot-clé trouvé dans le résumé : +1 (une fois par mot-clé, pas par occurrence) ;
- catégorie de l'article dans les catégories du thème : +2 (un mot du titre pèse plus).
Le thème au plus haut score gagne ; en dessous de MIN_SCORE, l'article va dans « Autre ».
Les mots-clés sont en anglais et en français, pour classer aussi les sources françaises.

Pour ajuster : modifier THEMES, puis vérifier la répartition avec
    python -m processing.themes
et réécrire les thèmes en base avec `python -m processing.clean --all`.
"""
import re

OTHER = "Autre"
MIN_SCORE = 2
TITLE_WEIGHT, ABSTRACT_WEIGHT, CATEGORY_WEIGHT = 3, 1, 2

# Un mot-clé est cherché comme un mot entier, avec un « s » ou « x » final facultatif
# (agent -> agents, réseau -> réseaux). L'ordre départage les égalités.
# « ignore » (facultatif) : expressions retirées du texte avant de compter les mots-clés
# du thème (ex. « hate speech » n'est pas de l'audio).
THEMES = {
    "Agents & robotique": {
        "keywords": ["agent", "agentic", "multi-agent", "tool use", "tool-use", "robot",
                     "robotic", "robotique", "embodied", "manipulation", "autonomous driving",
                     "conduite autonome", "web navigation"],
        "categories": ["cs.RO", "cs.MA"],
    },
    "Vision": {
        "keywords": ["image", "vision", "visual", "computer vision", "vision par ordinateur",
                     "segmentation", "object detection", "détection d'objet", "point cloud",
                     "3d", "depth estimation", "video understanding", "pixel", "camera"],
        "categories": ["cs.CV", "eess.IV"],
    },
    "Audio & parole": {
        "keywords": ["speech", "parole", "voice", "voix", "vocal", "vocale", "vocaux",
                     "audio", "sound", "music",
                     "musique", "speaker", "locuteur", "asr", "speech recognition",
                     "reconnaissance vocale", "text-to-speech", "tts", "speech synthesis",
                     "synthèse vocale", "transcription", "podcast", "spoken"],
        "categories": ["cs.SD", "eess.AS"],
        # expressions qui contiennent un mot-clé mais ne parlent pas d'audio
        "ignore": ["hate speech", "free speech", "freedom of speech", "speech act",
                   "part of speech", "part-of-speech", "discours de haine"],
    },
    "IA générative": {
        "keywords": ["diffusion", "generative", "génératif", "générative", "text-to-image",
                     "image generation", "génération d'image", "video generation",
                     "génération de vidéo", "gan", "deepfake"],
        "categories": ["cs.GR"],
    },
    "Apprentissage par renforcement": {
        "keywords": ["reinforcement learning", "apprentissage par renforcement", "rl",
                     "policy optimization", "policy gradient", "reward", "récompense",
                     "q-learning", "markov decision process", "bandit"],
        "categories": [],
    },
    "Sécurité, éthique & alignement": {
        "keywords": ["safety", "sécurité", "alignment", "alignement", "jailbreak", "adversarial",
                     "privacy", "confidentialité", "fairness", "équité", "bias", "biais",
                     "ethics", "ethical", "éthique", "interpretability", "interprétabilité",
                     "explainability", "explicabilité", "red teaming", "watermark", "regulation",
                     "régulation", "ai act", "ai control", "oversight", "deception",
                     "misalignment", "misinformation", "désinformation", "backdoor"],
        "categories": ["cs.CR", "cs.CY"],
    },
    "Santé & sciences": {
        "keywords": ["medical", "médical", "medicine", "médecine", "clinical", "clinique",
                     "health", "santé", "patient", "drug", "médicament", "protein", "protéine",
                     "molecule", "molécule", "molecular", "genomic", "biology", "biologie",
                     "chemistry", "chimie", "physics", "climate", "climat", "material science",
                     "radiology", "radiologie"],
        "categories": ["q-bio", "physics", "astro-ph", "cond-mat", "eess.SP"],
    },
    "Infrastructure & efficacité": {
        "keywords": ["efficient", "efficiency", "efficacité", "quantization", "quantification",
                     "pruning", "distillation", "inference", "inférence", "latency", "latence",
                     "gpu", "hardware", "matériel", "accelerator", "compression",
                     "distributed training", "serving", "throughput", "kv cache",
                     "mixture of experts", "energy consumption", "consommation d'énergie"],
        "categories": ["cs.DC", "cs.AR", "cs.PF"],
    },
    "LLM & NLP": {
        "keywords": ["llm", "large language model", "language model", "modèle de langage",
                     "grand modèle de langage", "nlp", "natural language", "langage naturel",
                     "traitement du langage", "chatbot", "translation", "traduction",
                     "question answering", "retrieval-augmented", "rag", "prompt",
                     "prompting", "tokenizer", "text generation", "génération de texte",
                     "reasoning", "raisonnement", "chain-of-thought", "gpt", "chatgpt", "claude", "gemini",
                     "mistral", "llama"],
        "categories": ["cs.CL"],
    },
}
# « LLM & NLP » est en dernier : beaucoup de papiers mentionnent un LLM au passage, on
# préfère donc un thème plus précis en cas d'égalité.


def _compile(keyword):
    return re.compile(r"(?<!\w)" + re.escape(keyword) + r"[sx]?(?!\w)", re.IGNORECASE)


_PATTERNS = {theme: [_compile(k) for k in rules["keywords"]] for theme, rules in THEMES.items()}
_IGNORE = {theme: [_compile(k) for k in rules.get("ignore", [])] for theme, rules in THEMES.items()}


def _without(text, patterns):
    for p in patterns:
        text = p.sub(" ", text)
    return text


def _has_category(categories, wanted):
    # "physics" couvre "physics.med-ph", "q-bio" couvre "q-bio.BM", etc.
    return any(c == w or c.startswith(w + ".") for c in categories for w in wanted)


def theme_scores(title, abstract="", categories=None):
    """Renvoie {thème: score} pour un article."""
    title, abstract, categories = title or "", abstract or "", categories or []
    scores = {}
    for theme, patterns in _PATTERNS.items():
        t, a = _without(title, _IGNORE[theme]), _without(abstract, _IGNORE[theme])
        score = sum(TITLE_WEIGHT for p in patterns if p.search(t))
        score += sum(ABSTRACT_WEIGHT for p in patterns if p.search(a))
        if _has_category(categories, THEMES[theme]["categories"]):
            score += CATEGORY_WEIGHT
        scores[theme] = score
    return scores


def assign_theme(title, abstract="", categories=None):
    """Renvoie le thème principal de l'article, ou « Autre »."""
    scores = theme_scores(title, abstract, categories)
    best = max(scores, key=scores.get)  # en cas d'égalité : le premier dans THEMES
    return best if scores[best] >= MIN_SCORE else OTHER


# --- Vérification : répartition des thèmes sur les articles en base (lecture seule) -------

def main():
    from collections import Counter

    from core.db import get_connection

    with get_connection() as conn:
        rows = conn.execute("SELECT title, abstract, categories FROM articles").fetchall()

    themes = [assign_theme(r["title"], r["abstract"], r["categories"]) for r in rows]
    counts = Counter(themes)
    print(f"{len(rows)} articles\n")
    for theme, n in counts.most_common():
        print(f"  {n:4d}  {100 * n / max(len(rows), 1):4.1f} %  {theme}")
    print("\nExemples par thème :")
    for theme in counts:
        print(f"\n[{theme}]")
        for r, t in [(r, t) for r, t in zip(rows, themes) if t == theme][:3]:
            print(f"  - {r['title'][:95]}")


if __name__ == "__main__":
    main()
