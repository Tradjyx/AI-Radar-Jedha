# DEC-02 · Suivre les runs d'évaluation avec MLflow, stocké dans Neon

`en vigueur` · 2026-11-28 · évaluation du chat

## Contexte
Chaque lancement de l'évaluation (DEC-01) produit des paramètres et des métriques. Il faut les garder et pouvoir comparer les runs entre eux.

MLflow tient ce rôle de suivi d'expériences. Il n'orchestre rien : décider quand lancer quoi reste le rôle d'Airflow.

## Décision
- **MLflow enregistre chaque run** :
  - les paramètres : top-k, seuil, modèles d'embedding, de chat et de juge, empreinte de la consigne, version du jeu de questions, coupure du corpus ;
  - les métriques ;
  - le commit git.
- **Paramètres et métriques vont dans Neon**, dans la base de l'application (`neondb`), mais dans un **schéma dédié `mlflow`**, séparé du schéma `public` qui porte les tables métier.
  - `eval/run.py` construit l'adresse de MLflow à partir de `DATABASE_URL`, sans nouvelle variable d'environnement. Il retire `-pooler` de l'hôte et ajoute l'option `search_path=mlflow`.
  - Il faut l'hôte direct : le pooler ne transmet pas l'option de schéma, et MLflow crée et met à jour ses tables lui-même.
- **Les fichiers des runs restent en local** (tableau question par question, réponses complètes, verdicts du juge), dans `data/mlflow/artifacts/`, ajouté au `.gitignore`.
- **`mlflow` va dans `requirements-dev.txt` seulement** : il n'entre ni dans l'image de l'API, ni dans celle d'Airflow.
- **L'interface (`mlflow ui`) tourne sur un port fixé**, indiqué dans le README, pas sur le 5000 par défaut.

## Pourquoi
Dans Neon, les runs ne dépendent pas d'un poste : ils se relisent depuis n'importe quelle machine, et plus tard depuis Airflow ou l'évaluation en ligne. Un schéma dédié tient à l'écart du schéma `public` la vingtaine de tables que MLflow gère lui-même, sans créer de deuxième base.

## Alternatives écartées
- **SQLite en local** : les runs sont perdus avec la machine et visibles d'un seul poste.
- **Nos propres tables** (`eval_runs`, `eval_results`) : pas d'interface de comparaison, ou deux systèmes à maintenir si on garde aussi MLflow.
- **Tables MLflow dans le schéma `public`** : une vingtaine de tables aux noms génériques (`runs`, `metrics`, `params`, `tags`) à côté des 5 tables métier, avec par exemple `runs` à côté de `ingestion_runs`.
- **Une base dédiée `mlflow`** : aussi bien isolée, mais c'est une deuxième base et une deuxième adresse à gérer. Elle reste la solution de repli si MLflow ne respecte pas le schéma.
- **Fichiers des runs dans Neon** : MLflow ne range pas de fichiers dans une base SQL. Il faut un dossier ou un stockage objet.

## Conséquences
- Un schéma `mlflow` à créer une fois dans `neondb` avec `CREATE SCHEMA mlflow;`. On peut tout supprimer d'un coup avec `DROP SCHEMA mlflow CASCADE;`. Aucune nouvelle variable d'environnement.
- Le détail question par question reste sur le poste qui lance l'évaluation. Pour le partager, les fichiers pourront plus tard aller sur S3.
- Une mise à jour de MLflow met aussi à jour les tables du schéma `mlflow`.
