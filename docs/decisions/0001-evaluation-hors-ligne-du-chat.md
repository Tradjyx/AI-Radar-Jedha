# DEC-01 · Évaluer le chat hors ligne sur un jeu de questions fixe

`en vigueur` · 2026-11-28 · évaluation du chat

## Contexte
Le chat (`rag/`) a été réglé sur une grille de 10 questions vérifiée à la main : seuil de similarité 0,45, 8 sources, consigne de réponse. Plusieurs questions restent sans mesure :
- **Le seuil dérive.** La question sur MCP, sous 0,42 au moment du réglage, fait maintenant passer 3 articles entre 0,45 et 0,48, parce que le corpus a grossi.
- **Le modèle d'embedding ne lit qu'un tiers du texte.** Titre + abstract font 370 tokens en médiane, mais MiniLM coupe à 128.
- **Le nombre de sources** a été fixé par une seule question.

Une vérification à la main ne passe pas à l'échelle et ne se rejoue pas à l'identique. Sans évaluation reproductible, impossible de dire si un changement (seuil, top-k, consigne, modèle) améliore le chat.

## Décision
- **Évaluation hors ligne d'abord.** Un jeu fixe de 50 questions, `eval/golden_dataset.json`, versionné. Pour chaque question : l'énoncé, son type (dans le sujet, hors sujet ou limite), les ids des articles attendus. Le jeu porte aussi une coupure du corpus : l'id du dernier article présent en base à sa création.
- **Les articles attendus sont trouvés sans passer par le chat** (mots-clés dans les titres, fil d'actualité), pour ne pas avantager le modèle d'embedding actuel.
- **Le dossier `eval/` est calqué sur `rag/`** :
  - `retrieval.py` : métriques de recherche ;
  - `answer.py` : règles vérifiables sur la réponse ;
  - `judge.py` et `judge_prompt.txt` : fidélité, voir DEC-03 ;
  - `run.py` : lance l'ensemble et enregistre le run, voir DEC-02.
  
  Pas de `context.py` : `rag/context.py` ne fait que mettre en forme, il n'y a rien à y mesurer.
- **L'évaluation appelle le vrai code du chat.** `answer()` reçoit `limit` et `min_similarity` en paramètres, avec les valeurs par défaut actuelles.
- **Reproductibilité.** `retrieve_articles` reçoit un paramètre optionnel de coupure, sans effet par défaut. L'évaluation ne cherche que parmi les articles dont l'id est inférieur ou égal à la coupure du jeu de questions.
  - On coupe sur l'id et non sur une date. L'id croît à chaque insertion et ne change jamais.
  - La date de publication ne convient pas : de vieux articles sont collectés tard. Au 2026-11-28, 139 des 300 derniers articles insérés avaient été publiés plus de 60 jours plus tôt.
  - `processed_at` ne convient pas non plus : il change quand on retraite les articles.
- **Trois familles de métriques** :
  - recherche : l'article attendu est-il dans les sources, à quel rang, une question hors sujet est-elle bloquée ;
  - règles vérifiables : l'article attendu est-il cité, les citations sont-elles valides, 100 mots au plus, réponse fixe pour le hors sujet, coût, temps de réponse ;
  - juge LLM : fidélité aux abstracts cités.
- **Les fonctions de métriques prennent des entrées simples** (ids trouvés, ids attendus, réponse, abstracts), sans accès à la base.
- **Lancement par script** : `python -m eval.run`.

## Pourquoi
Avec un jeu fixe et une coupure du corpus, la partie recherche donne le même résultat à chaque lancement. Quand deux réglages donnent des scores différents, l'écart vient du réglage, pas d'un corpus qui a changé entre-temps.

## Alternatives écartées
- **Évaluation en ligne d'abord**, sur les vraies questions : la bonne réponse n'y est pas connue, et il faut journaliser chaque appel. Elle viendra ensuite et réutilisera les mêmes fonctions de métriques.
- **Corpus vivant** : le corpus change chaque jour, et un run ne se rejoue pas.
- **Copie figée du corpus** : totalement reproductible, mais n'évalue plus la vraie requête SQL. Elle est réservée à la comparaison de modèles d'embedding.
- **Questions générées par un LLM à partir des abstracts** : elles reprennent les mots de l'abstract et surestiment la recherche.
- **Orchestration Airflow dès le départ** : inutile pour 50 questions lancées à la main.

## Conséquences
- Deux petits changements hors de `eval/`, rétrocompatibles : les paramètres de `answer()` et la coupure de `retrieve_articles`.
- La coupure tient tant que les articles déjà en base ne sont pas revectorisés. Un changement de modèle d'embedding sur toute la base ouvre une nouvelle série de runs.
- Enrichir le jeu de questions, c'est créer une nouvelle version avec une nouvelle coupure. Les scores de deux versions ne se comparent pas entre eux.
- Ouvert pour plus tard : `eval/embed.py` (comparer des modèles d'embedding sur une copie figée), un DAG d'évaluation périodique, l'évaluation en ligne.
