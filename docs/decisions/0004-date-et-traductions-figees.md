# DEC-04 · Figer la date de référence et les traductions de l'évaluation

`en vigueur` · 2026-12-01 · évaluation du chat

## Contexte
Le chat a changé depuis la v1 de l'évaluation (DEC-01) : il traduit la question en anglais avant de chercher, et il filtre par période (« la semaine dernière », « il y a 3 semaines »). Deux sources de variation sont apparues :
- **Les périodes se comptent depuis `NOW()`** : « la semaine dernière » ne désigne pas les mêmes articles d'un jour à l'autre.
- **La traduction varie** : sur les 50 questions v1, 25 traductions changent d'un essai à l'autre, et le rang du bon article change pour 4 questions.

## Décision
- **Date de référence** : `retrieve_articles` et `answer()` reçoivent un paramètre optionnel `now`. Sans lui, c'est `NOW()`, et le chat ne change pas. L'évaluation passe la `reference_date` du jeu (le 25/11/2026, lendemain du dernier article du corpus coupé).
- **Traductions figées** : chaque question porte sa traduction anglaise (`search_en`), produite une fois avec la fonction du chat, puis relue. La recherche seule l'utilise. Le run complet passe par `answer()` et traduit en direct, comme le vrai chat.
- **Le run complet mesure ce que le LLM a reçu** : les sources trouvées sont celles de `answer()`, citées ou non, sans recherche séparée.
- **Version 2 du jeu, même coupure** (`max_article_id` 1993) : les 50 questions v1 restent identiques, et 12 questions sur une période s'ajoutent. Les métriques limitées aux questions v1 restent comparables entre les versions. Celles qui portent sur toutes les questions ne le sont pas (README).

## Pourquoi
Sans date figée, une question sur une période ne se rejoue pas. Sans traduction figée, deux runs de recherche seule au même réglage ne donnent pas le même score, et on ne distingue plus l'effet d'un réglage du bruit de la traduction.

## Alternatives écartées
- **Traduire en direct dans la recherche seule** : un appel payant par question, et des scores qui bougent sans changement de réglage.
- **Chercher avec la question en français** (v1) : ce n'est plus ce que fait le chat. Le `hit_rate` passe de 0,69 à 0,86 avec la traduction.
- **Une copie figée des dates de publication** : plus lourd que l'ajout d'un paramètre, pour le même résultat.

## Conséquences
- `rag/retrieval.py` et `rag/answer.py` prennent un paramètre de plus, sans effet par défaut.
- Quand la consigne de traduction change, les `search_en` sont à refaire. Le run enregistre l'empreinte de cette consigne pour le repérer.
- Les traductions de q20 et q23 ont été corrigées à la relecture (« coding agent », « rerank »).
