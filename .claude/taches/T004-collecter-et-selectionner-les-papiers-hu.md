---
type: brief-tache
format: 1
projet: AI-Radar-Jedha
chantier: huggingface
titre: Collecter et sélectionner les papiers Hugging Face dans Neon
depend_de:
# Rempli par /brief à l'enregistrement — ne pas remplir à la main :
id: T004
statut: faite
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
- [x] `git merge-base HEAD origin/dev` est égal à `git rev-parse origin/dev`, et `git log --format='%an %s' origin/dev..HEAD` montre les deux commits de Sarah à son nom, puis ceux de la tâche.
- [x] `python -m ingestion.huggingface --dry-run --date 2026-11-24` affiche environ 73 papiers triés par votes décroissants, sans rien écrire.
- [x] `python -m ingestion.huggingface --dry-run --date 2026-11-21` (un samedi) affiche 0 papier et se termine normalement (code de sortie 0).
- [x] `python -m pytest tests/test_huggingface.py` est vert, sans réseau ni Neon.
- [x] `python -m py_compile dags/huggingface/ai_radar_huggingface.py` réussit.
- [x] Après l'historique, le nettoyage et les embeddings, dans Neon :
  - `raw_articles` contient les papiers HF du 1er juin à J-3 (nombre noté dans Résultat) ;
  - le nombre de papiers HF dans `articles` est égal au nombre de lignes HF brutes à 50 votes ou plus, à quelques refus de qualité près, listés ;
  - aucun `external_id` n'apparaît deux fois dans `articles` (requête de contrôle donnée dans Résultat) ;
  - aucun papier arXiv d'`articles` n'a son id dans les lignes `huggingface` de `raw_articles` ;
  - tous les papiers HF d'`articles` ont un embedding.
- [x] Relancer la collecte d'un même jour affiche « 0 nouveaux », et relancer `python -m processing.clean --all` redonne les mêmes comptes.
- [x] Sur accord de Marin : `docker compose exec airflow airflow dags list-import-errors` ne signale rien pour `ai_radar_huggingface`.
- [x] Le titre et la description de la PR vers `dev` sont prêts dans la section Résultat.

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
—

## Résultat
**Terminé le 26/11/2026.** Branche `feat/T004-collecter-et-selectionner-les-papiers-hu`, créée depuis `origin/dev` (b6e9cc5), non poussée.

Commits (`git log --oneline origin/dev..HEAD`) :
```
4411c2d refactor(ingestion): align HF pagination with ingestion/fulltext.py [T004]
e03e053 docs(taches): checkpoint [T004]
ba3dbfe test(huggingface): offline tests for the collector and the selection rules [T004]
6233223 feat(dags): add daily ai_radar_huggingface DAG (collect J-3, store, clean, embed) [T004]
a459ea8 feat(clean): per-source vote threshold and Hugging Face priority over arXiv [T004]
a605884 feat(ingestion): collect Hugging Face daily papers by day, J-3 by default [T004]
5f6a847 docs(taches): register T004 … [T004]
2888712 Adapt Hugging Face ingestion to shared data schema        (Sarah, cherry-pick de 6267d9f)
8fa48f6 Add Hugging Face API ingestion                           (Sarah, cherry-pick de 12a1d4f)
```
Les correctifs de la revue et la clôture de la tâche sont committés par Marin, après la revue.

**Fichiers clés**
- `ingestion/huggingface.py` : collecte HF par jour, paginée, avec rattrapage.
- `processing/clean.py` : seuil de votes et priorité HF (ajouts seulement).
- `dags/huggingface/ai_radar_huggingface.py` : DAG quotidien, qui rattrape les jours manqués.
- `tests/test_huggingface.py` et `tests/fixtures/hf-daily-papers-2026-11-24.json` : 28 tests hors ligne, sur 4 papiers réels.
- `requirements-dev.txt` : pytest. Ses deux premières lignes sont identiques à celles de `marin`.

**État de Neon (26/11)**
- 10 lignes de test de Sarah supprimées (`articles` puis `raw_articles`), avec ce SQL :
  ```sql
  DELETE FROM articles WHERE raw_id IN (SELECT id FROM raw_articles WHERE source = 'huggingface' AND NOT (payload ? 'hf_date'));
  DELETE FROM raw_articles WHERE source = 'huggingface' AND NOT (payload ? 'hf_date');
  ```
- `raw_articles` contient **5 011 papiers HF** pour 176 jours, du 01/06 au 23/11 (J-3). Aucun jour de semaine n'est vide, aucun week-end n'a de papiers, et le 29/09 a demandé deux pages (109 papiers).
- `articles` contient **465 papiers HF**, ce qui correspond exactement aux 465 bruts à 50 votes ou plus : aucun refus de qualité. Tous ont un embedding (calculés en local en 53 s).
- Les 754 papiers arXiv n'ont pas été touchés : dernier `processed_at` le 25/11, embeddings intacts. La base passe à 34 Mo, dont 19 Mo pour `raw_articles`.
- Requêtes de contrôle (toutes à 0 ou vides le 26/11) :
  ```sql
  -- external_id en double dans articles
  SELECT r.external_id, count(*) FROM articles a JOIN raw_articles r ON r.id = a.raw_id GROUP BY 1 HAVING count(*) > 1;
  -- papiers arXiv d'articles dont l'id est aussi en HF
  SELECT count(*) FROM articles a JOIN raw_articles r ON r.id = a.raw_id
  WHERE r.source = 'arxiv' AND EXISTS (SELECT 1 FROM raw_articles h WHERE h.source = 'huggingface' AND h.external_id = r.external_id);
  -- papiers HF sans embedding
  SELECT count(*) FROM articles a JOIN raw_articles r ON r.id = a.raw_id WHERE r.source = 'huggingface' AND a.embedding IS NULL;
  ```
- Idempotence vérifiée :
  - recollecter le 20/11 affiche « 0 nouveaux » ;
  - deux passages de `clean --all --source huggingface` de suite donnent les mêmes comptes (5 011 examinés, 465 écrits, 4 546 refusés, 0 retrait) ;
  - `embed --dry-run` compte ensuite 0 article à encoder.

**Écarts par rapport au brief, et pourquoi**
- **Pagination.** Sans `limit`, l'API ne renvoie que 50 papiers (73 le 24/11), et elle refuse une limite au-delà de 100. Le collecteur demande donc `limit=100` et pagine avec `p`, avec les mêmes constantes et garde-fous que `ingestion/fulltext.py` sur `marin`. L'implémentation de référence de `test-veille-ia` ne lisait que les 50 premiers papiers. Comme ils sont triés par votes, sa sélection n'en est pas affectée.
- **Nettoyage limité à `--source huggingface` (consigne de Marin).** Le chargement et la vérification d'idempotence ont utilisé `--source huggingface` et `--all --source huggingface`, et non `--all`, pour ne pas réécrire les 754 lignes arXiv de l'équipe (thème recalculé, `processed_at`). `remove_deselected` retire les doublons arXiv à chaque passage, quelle que soit la source.
- **Noms de clés du payload.** La clé `github_repo` est en snake_case comme les autres, au lieu de `githubRepo`. La clé `keywords` de Sarah devient `ai_keywords`. Le `--limit` de Sarah est retiré : il ne servait qu'au test sans date.
- **Pas de CLAUDE.md ni de « Carte du code ».** La branche part vers le `dev` de l'équipe, qui n'en a pas.
- **Le retrait des doublons arXiv n'a encore rien retiré pour de vrai.** Aucun id n'est commun aux deux sources aujourd'hui : les papiers arXiv en base datent du 21 au 24/11, et les papiers HF chargés s'arrêtent au 23/11. Les premiers doublons arriveront avec la collecte HF du 24/11 (environ 16 d'après le brief). La règle est couverte par les tests hors ligne.
- **Rattrapage automatique dans le DAG** (suite à la revue). Le brief demandait de collecter J-3 seul. `collect` reprend désormais au lendemain du dernier `hf_date` en base, jusqu'à J-3 : en temps normal, cela revient à J-3 seul. Ainsi :
  - un passage manqué (Airflow éteint) est rattrapé au suivant, sur 14 jours au plus (`MAX_CATCHUP_DAYS`) ;
  - un jour vide est relu tant qu'aucun jour plus récent n'est en base.

**Revue de code (`/code-review`, 13 remarques)**
- **Corrigées :**
  - jour manqué jamais rattrapé (voir le rattrapage ci-dessus) ;
  - pagination tronquée sans prévenir : la page qui répète les précédentes et la 4xx après une page pleine restent alignées sur `fulltext.py`, mais affichent maintenant un avertissement (une page vide après une page pleine reste une fin normale, sans alerte) ;
  - papiers sans id ignorés ;
  - nouvelle tentative sur les erreurs réseau ;
  - `days=[]` ne retombe plus sur J-3 ;
  - message `--since` après J-3 plus clair ;
  - commentaire sur `fulltext.py`, absent de `dev`, reformulé ;
  - docstring de `process()` : elle retire aussi des lignes ;
  - la fausse base des tests applique maintenant les écritures, et un second passage est testé.
- **Non corrigées :**
  - *Lever une erreur sur un jour de semaine vide* : le brief dit qu'un jour vide n'est pas une erreur, et le rattrapage relit ce jour.
  - *Réexamen quotidien des bruts refusés* : voir les points ouverts.
  - *Course possible entre les nettoyages arXiv et HF lancés en même temps* : un doublon peut survivre jusqu'au nettoyage suivant, qui le retire.
  - *Papier HF refusé par le contrôle qualité mais à 50 votes ou plus* : sa copie arXiv est quand même retirée, puisque la règle « HF prioritaire » du brief s'applique. Cela ne concerne aucun des 465 papiers aujourd'hui.
  - *Le DAG arXiv (interdit de modification) n'affiche pas `report["removed"]`* : à proposer à Valentin.

**Comment vérifier**
- `.venv/bin/python -m pytest tests/test_huggingface.py`
- `.venv/bin/python -m ingestion.huggingface --dry-run --date 2026-11-24`
- `.venv/bin/python -m processing.clean --source huggingface --dry-run`
- Les requêtes de contrôle ci-dessus.

**Points ouverts (idées de tâches)**
- **Airflow.** Le 26/11, avec le dossier principal sur `ea5ad18` (en *detached HEAD*) : `ai_radar_huggingface` est listé (en pause) et `list-import-errors` répond « No data found ». **L'image (construite le 25/11) n'a pas `sentence-transformers`** : il faut lancer `docker compose build` avant de réactiver le DAG, sinon la tâche `embed` échoue. Réactiver le DAG écrit dans Neon : c'est la décision de Marin.
- **Jours à rattraper.** Tant que le DAG ne tourne pas, les jours à partir du 24/11 manquent. S'il démarre avant le 07/12, il les rattrape seul (14 jours au plus). Sinon, à la main, de `--since` jusqu'à J-3 :
  `python -m ingestion.huggingface --since 2026-11-24`, puis `python -m processing.clean --source huggingface` et `python -m processing.embed`. Au premier passage, vérifier la ligne « retirés d'articles » (les doublons arXiv, environ 16 pour le 24/11).
- **Coût du nettoyage quotidien.** Il réexamine tous les bruts HF refusés (4 546 aujourd'hui, environ 60 de plus par jour), parce qu'un refusé n'a jamais de ligne dans `articles`. Cela prend environ 6 s aujourd'hui. Si ça devient lent, il faudra un marqueur « déjà examiné », ce qui demande un changement de schéma, donc une décision d'équipe.
- **Votes à J-3 contre votes de l'historique.** Les 465 papiers de l'historique ont des votes lus mûrs, sans doute plus que ceux lus à J-3. Après une semaine de DAG, comparer le nombre de papiers par semaine (environ 18 attendus). Si les votes à J-3 restent nettement plus bas, envisager J-4.
- **Champs stockés mais pas encore exploités.** `ai_summary` (HF) est stocké dans le payload, et `articles.summary` reste vide. On pourrait l'afficher en attendant les résumés par LLM.
- **Rapprochement avec le chantier data lake (`marin`).** Il faudra recoller cette branche avec `marin`, qui porte le chantier data lake et a des constantes HF identiques dans `fulltext.py`.

**PR vers `dev`** (à pousser et ouvrir par Marin, après avoir prévenu Sarah et Elise)

Titre : `[T004] Source Hugging Face : collecte J-3, sélection ≥ 50 votes, DAG quotidien`

Description :
````markdown
## Ce qui change pour l'équipe

### Nouvelle source : Hugging Face Daily Papers
- `ingestion/huggingface.py` reprend le collecteur de Sarah (ses deux commits sont conservés à son nom) et le complète.
- Collecte jour par jour. Par défaut, c'est **J-3** : un papier n'est lu qu'une fois et ses votes restent ceux de la première lecture ; à J-3, ils ont mûri.
- Pagination : sans `limit`, l'API s'arrête à 50 papiers par jour.
- Le payload garde `upvotes`, `ai_summary`, `ai_keywords`, `github_repo`, `hf_date` et l'élément brut (`raw`).
- Historique chargé dans Neon : 5 011 papiers HF du 01/06 au 23/11.

### Sélection : au moins 50 votes
- `processing/clean.py` : `MIN_UPVOTES = {"huggingface": 50}`. Un papier sous le seuil reste dans `raw_articles` uniquement.
- Résultat : 465 papiers HF dans `articles`, soit environ 18 par semaine.
- Pour changer le seuil : modifier `MIN_UPVOTES`, puis lancer `python -m processing.clean --source huggingface`.
  - Un seuil relevé retire aussi d'`articles` les papiers passés en dessous.
  - Un seuil baissé les fait entrer.
- Le bilan du nettoyage regroupe maintenant les refus par raison.

### Dédoublonnage : la version HF est prioritaire
- Un papier arXiv dont l'id existe aussi en source `huggingface` n'entre pas dans `articles`.
- S'il y était déjà, il en est **retiré** à chaque nettoyage, quelle que soit la source traitée : HF étant lu à J-3, arXiv arrive toujours avant.
- **Conséquence :** un papier arXiv que HF a mis en avant avec moins de 50 votes disparaît aussi du fil. Sur le 24/11, cela concernait 15 des 16 papiers communs aux deux sources.
- Les autres règles de `clean.py` (contrôle qualité, nettoyage) ne changent pas.

### Nouveau DAG `ai_radar_huggingface`
- Quotidien : `collect` (J-3) → `store` → `clean(source="huggingface")` → `embed`.
- `collect` reprend au lendemain du dernier jour HF en base : un passage manqué (Airflow éteint) est rattrapé au suivant, sur 14 jours au plus.
- Contrairement au DAG arXiv, **un jour vide n'est pas une erreur** : HF ne publie rien le week-end. Un jour de semaine vide est signalé dans le journal.
- Le `clean` du DAG arXiv retire lui aussi les doublons de `articles`, car la règle s'applique à chaque nettoyage. Il ne les affiche pas (Valentin, à ajouter si tu veux : `report["removed"]`).
- ⚠️ **Reconstruire l'image** (`docker compose build`) si elle date d'avant l'ajout de `sentence-transformers`, sinon la tâche `embed` échoue.

### Rattraper à la main (au-delà de 14 jours de coupure)
```bash
python -m ingestion.huggingface --date AAAA-MM-JJ        # ou --since AAAA-MM-JJ (jusqu'à J-3)
python -m processing.clean --source huggingface
python -m processing.embed
```

### Tests
- `pip install -r requirements-dev.txt`, puis `python -m pytest tests/test_huggingface.py`.
- 28 tests, sans réseau ni base.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
````
