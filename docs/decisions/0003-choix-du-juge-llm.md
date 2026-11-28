# DEC-03 · Choisir le juge LLM par un banc d'essai

`en vigueur` · 2026-11-28 · évaluation du chat

## Contexte
La règle la plus importante du chat, c'est la fidélité : aucun fait absent des abstracts cités. Jusqu'ici, elle était vérifiée à la main, phrase par phrase. Un juge LLM peut automatiser ce contrôle (DEC-01, troisième famille de métriques).

Le chat répond avec Qwen 3.7 Flash.

## Décision
- **Le juge note les réponses, pas la consigne.** Il reçoit la réponse et les abstracts des sources citées, et rend un verdict pour chaque phrase. La consigne est évaluée à travers ses réponses, comme n'importe quel autre réglage.
- **Le juge est d'une autre famille que Qwen**, et ce n'est pas un modèle frontière.
- **Le modèle est choisi par un banc d'essai, avant d'écrire `eval/judge.py`**, sur un jeu de calibration versionné, `eval/judge_calibration.json`. Ce jeu contient :
  - les 7 réponses de la grille de réglage vérifiées à la main, qui comportent 2 défauts connus ;
  - des versions piégées de ces réponses, avec une erreur injectée : un chiffre inventé, « améliore » devenu « garantit », un résultat de benchmark généralisé, une condition supprimée, une citation attribuée à la mauvaise source.
  
  Chaque candidat juge chaque réponse deux fois.
- **La règle de décision est fixée avant de voir les résultats** : le moins cher qui détecte au moins 90 % des erreurs injectées, avec au plus 10 % de fausses alertes, et donne des verdicts stables d'un passage à l'autre.
- **Candidats de départ**, avec les prix OpenRouter du 2026-11-28 :

  | Candidat | Coût estimé d'un run |
  |---|---|
  | Haiku 5.5 (Anthropic) | ~0,013 $ |
  | GPT-6 Luna (OpenAI) | ~0,013 $ |
  | DeepSeek V4.1 Flash | ~0,010 $ |
  | Gemini 3.5 Flash-Lite (Google) | ~0,05 $ |
  | Mistral Large 4 | ~0,07 $ |
- **L'appel passe par `core/llm.ask`** (OpenRouter, même clé), et la consigne du juge est dans `eval/judge_prompt.txt`.

## Pourquoi
Les benchmarks publics ne mesurent pas notre tâche précise : vérifier une phrase en français contre un abstract en anglais. Le banc d'essai la mesure directement. Le jeu de calibration se rejoue à chaque changement de juge ou de consigne du juge, ce qui rend le choix du juge lui-même reproductible.

## Alternatives écartées
- **Qwen comme juge** : un modèle note ses propres réponses avec indulgence, et partage leurs angles morts.
- **Un modèle frontière** : environ 0,26 $ par run contre 0,01 à 0,07 $, sans gain démontré. L'écart compterait surtout en ligne, où le juge tournerait chaque jour.
- **Les juges intégrés de MLflow** : leur comportement est moins visible, et leur compatibilité avec OpenRouter reste à vérifier. MLflow se contente de stocker la note.

## Conséquences
- Le juge arrive dans un second temps, après les métriques de recherche et les règles vérifiables.
- Changer de juge, ou de consigne du juge, impose de rejouer la calibration.
- Le même juge servira à l'évaluation en ligne, sur un échantillon de questions.
- Le modèle retenu et ses résultats de calibration seront ajoutés à cette page.
