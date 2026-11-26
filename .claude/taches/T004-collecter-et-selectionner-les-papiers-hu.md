---
type: brief-tache
format: 1
projet: AI-Radar-Jedha
chantier: huggingface
titre: Collecter et sélectionner les papiers Hugging Face dans Neon
depend_de:
# Rempli par /brief à l'enregistrement — ne pas remplir à la main :
id: T004
statut: en-cours
branche: feat/T004-collecter-et-selectionner-les-papiers-hu
empreinte: e7e71df620ec
cree_le: 2026-11-26
---

# Collecter et sélectionner les papiers Hugging Face dans Neon

## Objectif
Les *Daily Papers* de Hugging Face alimentent Neon. Le collecteur de Sarah, repris et complété, récolte chaque jour le jour J-3 (votes stabilisés), et l'historique depuis le 1er juin est chargé. Seuls les papiers d'au moins 50 votes arrivent dans `articles`, la table que lisent le fil et le chat, sans doublon avec les papiers arXiv. Un nouveau DAG `ai_radar_huggingface` enchaîne collecte, stockage, nettoyage et embeddings.

## Pourquoi
Remplacer un flux arXiv sans filtre (754 papiers en deux collectes) par les papiers que la communauté a vraiment remarqués, pour que le fil soit lisible et que le chat s'appuie sur un corpus de qualité.

## Contexte
- **Projet** : projet de groupe Jedha (dépôt `Tradjyx/AI-Radar-Jedha`), un MVP présenté devant la promo. Équipe : Elise (collecte arXiv, `processing/clean.py`, thèmes, front), Valentin (schéma, DAG arXiv), Adam (embeddings, API), Sarah (collecteur HF). Marin pilote cette tâche.
- **État de `dev` au 26/11** :
  - une seule source en service : arXiv (cs.AI + cs.CL) ;
  - dans Neon : 754 papiers arXiv (soumis du 21 au 24/11), 10 papiers `huggingface` (test de Sarah du 25/11, `--limit 10`), 764 lignes dans `articles`, toutes avec un embedding, aucune avec un `summary` ;
  - le front affiche `articles` (`summary`, sinon `abstract`).
- **Code de Sarah** : branche `origin/Sarah`, commits `12a1d4f` et `6267d9f`, qui ne touchent que `ingestion/huggingface.py`. Sa branche part d'un ancien `dev`. Comportement actuel : `limit=10` sans date, date `publishedAt`, payload conforme au contrat `REQUIRED_FIELDS` de `core/db.py`.
- **API Hugging Face** (vérifiée sur le 24/11) :
  - `GET https://huggingface.co/api/daily_papers?date=AAAA-MM-JJ` renvoie tous les papiers mis en avant ce jour-là, triés par votes décroissants (73 le 24/11) ;
  - champs de `paper` : `id` (id arXiv sans version, identique à l'`external_id` de la source `arxiv`), `title`, `summary` (l'abstract), `authors`, `upvotes`, `ai_summary` (présent pour 51 papiers sur 73), `ai_keywords`, `githubRepo`, `submittedOnDailyAt` (jour de mise en avant), `publishedAt` (date arXiv) ;
  - **aucun papier le samedi ni le dimanche** (constaté sur 6 mois) ;
  - les jours passés restent servis : l'historique depuis juin a déjà été récupéré ainsi dans un autre projet de Marin ;
  - exemple de réponse brute, en lecture seule : `/home/marin/AI-Radar-Jedha/data/lake/bronze/huggingface/daily_papers/date=2026-11-24.json` (442 Ko).
- **Votes figés** : `insert_raw_articles` ignore un papier déjà présent (`ON CONFLICT DO NOTHING`). Les votes lus à la première récolte restent donc pour toujours. D'où la récolte à J-3 : un papier lu à J-1 a des votes encore jeunes (médiane de 7), contre 13 à 24 une fois mûrs.
- **Implémentation de référence** (autre projet de Marin, lecture seule) :
  - `/home/marin/test-veille-ia/app/ingestion/collectors.py` : `fetch_hf_papers`, `HF_PAPERS_LAG_DAYS` ;
  - `/home/marin/test-veille-ia/app/transformation/normalize.py` : `_hf_paper_fields` ;
  - la décision : `/home/marin/test-veille-ia/docs/decisions/0007-selection-papiers-hf.md`.
- **Seuil : 50 votes** (décision de Marin, 26/11). Mesuré sur juin → novembre : environ 465 papiers, environ 18 par semaine. Avec des votes relus mûrs, le nombre réel peut être un peu plus élevé.
- **Sélection** : on reprend le mécanisme d'Elise dans `processing/clean.py`, où un élément refusé reste dans `raw_articles` uniquement. Le seuil est un réglage par source (par exemple `MIN_UPVOTES = {"huggingface": 50}`), pour pouvoir le changer d'une ligne puis relancer `python -m processing.clean --all`.
- **Dédoublonnage, HF prioritaire** (décision de Marin) : un papier arXiv dont l'id existe aussi dans `raw_articles` avec la source `huggingface` ne doit pas figurer dans `articles`. C'est la version HF, et son seuil, qui décide.
  - Les papiers arXiv arrivent **toujours avant** HF, puisque HF est lu à J-3. La règle doit donc aussi **retirer d'`articles`** les papiers arXiv déjà présents quand le papier HF arrive, à chaque nettoyage, quelle que soit la source traitée.
  - Conséquence assumée : un papier arXiv que HF a mis en avant avec moins de 50 votes disparaît aussi du fil. Mesuré sur le 24/11 : 16 papiers HF sur 73 étaient déjà en base via arXiv, dont 1 seul à 50 votes ou plus.
- **Les 10 papiers du test de Sarah** ont des votes figés le jour même et un payload incomplet. La nouvelle collecte les ignorerait. On les supprime d'`articles` puis de `raw_articles` avant de charger l'historique (porte de validation).
- **DAG** : modèle `dags/arxiv/ai_radar_arxiv.py` (Valentin) :
  - décorateurs `@dag` / `@task`, avec repli d'import Airflow 3 → 2 ;
  - ajout de la racine du projet à `sys.path`, imports du projet dans les tâches ;
  - `max_active_runs=1`, 2 relances espacées de 5 min, `catchup=False`.

  Une différence : **un jour vide n'est pas une erreur**. Le DAG arXiv lève `RuntimeError` sur une collecte vide ; ici, cela ferait échouer le DAG chaque week-end.
- **Airflow** :
  - image `apache/airflow:2.10.5` (Dockerfile de l'équipe) ;
  - l'image locale de Marin a été construite **avant** l'ajout de `sentence-transformers` : la tâche `embed` y échoue tant qu'on n'a pas lancé `docker compose build` ;
  - le conteneur monte le **dossier principal** `/home/marin/AI-Radar-Jedha` (aujourd'hui sur la branche `marin`), pas le worktree de la tâche ;
  - interface sur http://localhost:8900 (override local de Marin, non commité).
- **Python hors conteneur** : `/home/marin/AI-Radar-Jedha/.venv/bin/python`. Il contient `pytest`, `psycopg`, `requests` et `sentence-transformers`, mais pas Airflow. La connexion à Neon se lit dans le `.env` du dossier principal, via `core/db.py`.
- **Tests** : `dev` n'en a aucun. On ajoute un petit fichier de tests hors ligne : ni réseau, ni Neon.
- **Circuit Git** :
  1. **Créer une nouvelle branche de tâche, à partir de `origin/dev`** à jour (après `git fetch`) : ni `marin`, ni `origin/main`. Si `/brief` l'a créée depuis `origin/main` (c'est arrivé pour T003), la recréer depuis `origin/dev` avant tout travail.
  2. Premier geste sur cette branche : `git cherry-pick 12a1d4f 6267d9f`, pour que les commits de Sarah restent à son nom. Les adaptations viennent ensuite, dans des commits séparés.
  3. **Cette branche n'est pas fusionnée dans `marin`**, qui porte le chantier data lake non poussé. Elle ira vers `dev` par une PR, poussée et ouverte uniquement sur accord de Marin. Le lien avec le chantier data lake sera traité après cette tâche.
  4. Marin prévient lui-même Sarah (son code) et Elise (`clean.py`). La session ne contacte personne.

## Périmètre
- **Dans le périmètre :**
  - `ingestion/huggingface.py` :
    - `--date` (J-3 en UTC par défaut), `--since` / `--until` (un appel par jour, 1 s de pause) ;
    - date `submittedOnDailyAt`, avec repli sur `publishedAt` ;
    - dans le payload : `upvotes`, `ai_summary`, `ai_keywords`, `githubRepo`, le jour HF demandé (`hf_date`) et l'élément brut (`raw`) ;
    - jour vide accepté ;
    - `--dry-run` : liste triée par votes, aucune écriture ;
    - User-Agent `ai-radar-student-project`.
  - `processing/clean.py` : le seuil de votes par source et la règle de dédoublonnage HF prioritaire, y compris le retrait des papiers arXiv déjà présents dans `articles`. Chaque refus apparaît dans le bilan (`rejected`) avec sa raison.
  - `dags/huggingface/ai_radar_huggingface.py` : quotidien, `collect` (J-3) → `store` → `clean(source="huggingface")` → `embed`.
  - Le chargement de l'historique, du 1er juin à J-3, dans Neon, puis le nettoyage et les embeddings (porte de validation).
  - `tests/test_huggingface.py`, avec une fixture réduite à quelques papiers tirés du fichier du 24/11 (dont un sans `ai_summary`), et un `requirements-dev.txt` avec `pytest`.
  - Le texte de la PR vers `dev`, rédigé dans la section Résultat. Il dit ce qui change pour l'équipe :
    - la nouvelle source et le seuil ;
    - la règle de dédoublonnage et sa conséquence sur les papiers arXiv ;
    - le nouveau DAG, et l'image à reconstruire pour `embed` ;
    - la commande pour rattraper un jour manqué.
- **Hors périmètre :**
  - la mise en pause du DAG arXiv et le retrait des autres papiers arXiv d'`articles` (décision d'équipe) ;
  - les résumés par LLM, le texte intégral, le data lake (`core/lake.py`, `data/lake/`) ;
  - le front, l'API, le schéma Neon (`db/schema.sql`) ;
  - les catégories arXiv des papiers HF (elles restent `None`).

## Interdits
- Ne pas modifier `dags/arxiv/*`, `processing/embed.py`, `processing/themes.py`, `core/db.py`, `db/schema.sql`, `app/*`, `api/*`, `Dockerfile` ni `docker-compose.yml`.
- Dans `processing/clean.py` : ajouter, ne pas réécrire. Les fonctions existantes d'Elise gardent le même comportement pour les autres sources.
- Ne pas partir de `marin`, ne pas y fusionner, ne pas écrire dans `data/lake/` (la fixture y est seulement lue).
- Ne pas lire ni modifier `.env`.
- Aucune écriture dans Neon (insertion, mise à jour, suppression) sans `--dry-run` préalable et accord de Marin.
- Ne pas pousser, ne pas modifier `origin/Sarah`, ne jamais aller vers `main`. Après la revue de code, ne plus committer : Marin committe et pousse lui-même.
- Ne pas relancer le conteneur, ni déclencher ou tester un DAG, sans l'accord de Marin.

## Critères de réussite (vérifiables)
- [ ] `git merge-base HEAD origin/dev` est égal à `git rev-parse origin/dev`, et `git log --format='%an %s' origin/dev..HEAD` montre les deux commits de Sarah à son nom, puis ceux de la tâche.
- [ ] `python -m ingestion.huggingface --dry-run --date 2026-11-24` affiche environ 73 papiers triés par votes décroissants, sans rien écrire.
- [ ] `python -m ingestion.huggingface --dry-run --date 2026-11-21` (un samedi) affiche 0 papier et se termine normalement (code de sortie 0).
- [ ] `python -m pytest tests/test_huggingface.py` est vert, sans réseau ni Neon.
- [ ] `python -m py_compile dags/huggingface/ai_radar_huggingface.py` réussit.
- [ ] Après l'historique, le nettoyage et les embeddings, dans Neon :
  - `raw_articles` contient les papiers HF du 1er juin à J-3 (nombre noté dans Résultat) ;
  - le nombre de papiers HF dans `articles` est égal au nombre de lignes HF brutes à 50 votes ou plus, à quelques refus de qualité près, listés ;
  - aucun `external_id` n'apparaît deux fois dans `articles` (requête de contrôle donnée dans Résultat) ;
  - aucun papier arXiv d'`articles` n'a son id dans les lignes `huggingface` de `raw_articles` ;
  - tous les papiers HF d'`articles` ont un embedding.
- [ ] Relancer la collecte d'un même jour affiche « 0 nouveaux », et relancer `python -m processing.clean --all` redonne les mêmes comptes.
- [ ] Sur accord de Marin : `docker compose exec airflow airflow dags list-import-errors` ne signale rien pour `ai_radar_huggingface`.
- [ ] Le titre et la description de la PR vers `dev` sont prêts dans la section Résultat.

## Portes de validation
- Chaque écriture dans Neon, après un `--dry-run` montré à Marin :
  - la suppression des 10 lignes du test de Sarah ;
  - le chargement de l'historique ;
  - le nettoyage, les embeddings et le retrait des doublons arXiv d'`articles`.
- Le passage du dossier principal sur la branche de tâche, la relance du conteneur, `docker compose build` et tout test du DAG : faits par Marin, ou avec son accord explicite.
- Le push de la branche et l'ouverture de la PR vers `dev` : par Marin, après avoir prévenu Sarah et Elise.

## Hypothèses
- Le cherry-pick des deux commits de Sarah passe sans conflit : ils ne touchent que `ingestion/huggingface.py`, absent de `dev`.
- L'API sert toujours les jours passés avec `date=`. Environ 125 jours ouvrés depuis juin, soit environ 9 000 lignes brutes et quelques dizaines de Mo dans Neon (offre gratuite : 1 Go par projet).
- `processing.embed` tourne en local avec le `.venv` : l'historique peut être encodé sans le conteneur.
- Marin a prévenu Sarah et Elise avant le lancement. Si l'un d'eux refuse une partie (reprise du code, modification de `clean.py`), Marin adapte le brief.

<!-- ═══════════ Rempli par la session d'exécution — ne pas écrire au-dessous à la rédaction ═══════════ -->

## Reprise
- **Fait (26/11)** : branche recréée depuis `origin/dev` + cherry-pick Sarah ; code commité (collecteur, `clean.py`, DAG, tests : 19 verts hors ligne) ; dry-runs `--date 2026-11-24` (73 papiers) et `--date 2026-11-21` (0, exit 0) OK.
- **Découverte** : sans `limit`, l'API ne renvoie que 50 papiers/jour → le collecteur pagine (`limit=100`, `p`).
- **Prochaine étape exacte — portes Neon, chacune après dry-run montré à Marin** :
  1. purge des 10 lignes de Sarah : `PYTHONPATH=. .venv/bin/python <scratchpad>/purge_sarah_test.py [--apply]` (SQL : `source='huggingface' AND NOT payload ? 'hf_date'`, articles puis raw_articles) ;
  2. historique : `python -m ingestion.huggingface --since 2026-06-01 --until 2026-11-23` (insertion jour par jour, reprenable) ;
  3. **consigne de Marin** : `python -m processing.clean --source huggingface` (pas `--all` : ne pas réécrire les 754 arXiv ; `remove_deselected` retire les doublons arXiv à chaque passage), puis `python -m processing.embed` ; idempotence : `--all --source huggingface` relancé = mêmes comptes, 0 retrait.
- Ensuite : requêtes de contrôle, `/code-review`, Résultat + texte de PR ; **après la revue, Marin committe lui-même**.

## Résultat
