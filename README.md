# AI_OSINT

500 articles
# OSINT NER — Extraction d'entités militaires sur le corpus TASS

Pipeline complet : texte brut → modèle NER fine-tuné → dashboards analytiques.
Projet AI Deployment (MSc 2025-2026), corpus « Military operation in Ukraine »
de tass.com (~4 000 articles, 2022-2025).

> **Cadre OSINT.** TASS est un média d'État russe. On n'extrait jamais « la
> vérité » : on extrait **ce que TASS affirme**. Le biais éditorial de la source
> fait partie de l'analyse et doit être explicite dans la note de renseignement.

## Schéma d'annotation (3 labels)

| Label | Définition | Exemples |
|-------|-----------|----------|
| `WEAPON` | systèmes et matériels | Kalibr, Shahed drones, T-90, S-400 |
| `MIL_UNIT` | unités combattantes | 25th brigade, motorized rifle regiment |
| `MIL_ORG` | organisations de haut niveau | General Staff, Defense Ministry, NATO |

Règle de cohérence : en cas de frontière ambiguë (ex. garde nationale :
UNIT ou ORG ?), choisir une règle et l'appliquer partout.

## Installation

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

## Pipeline

| Étape | Script | Entrée → Sortie |
|-------|--------|-----------------|
| 1. Extraction | `src/1_extract.py` | `data_set.json` → `corpus.jsonl` |
| 2. Annotation LLM | `src/2_annotate.py` | `corpus.jsonl` → `annotations_raw.json` |
| 2b. Validation **(obligatoire)** | `src/2b_validate.py` | `annotations_raw.json` → `annotations.json` + `review_sample.txt` |
| 3. Conversion | `src/3_convert.py` | `annotations.json` → `train.spacy` / `dev.spacy` |
| 3. Entraînement | `src/3_train.py` | `config.cfg` → `output/model-best` |
| 4. Inférence | `src/4_infer.py` | `corpus.jsonl` → `enriched.jsonl` |
| 5. Indexation | `src/5_index.py` | `enriched.jsonl` → Elasticsearch |

### Détail des commandes

```bash
# 1. Extraire et nettoyer le corpus
python src/1_extract.py

# 2. Pré-annoter avec OpenAI (nécessite une clé)
export OPENAI_API_KEY="sk-..."
python src/2_annotate.py

# 2b. Valider — PUIS relire data/review_sample.txt À LA MAIN
python src/2b_validate.py

# 3. Convertir puis entraîner
python src/3_convert.py
python src/3_train.py        # ou la commande spacy train directe

# 4. Inférer sur tout le corpus
python src/4_infer.py

# 5. Indexer dans Elasticsearch
export ES_URL="https://....es.cloud:443"
export ES_API_KEY="..."
python src/5_index.py
```

## Dashboards Kibana (à construire)

- **Top entités** par label (agrégation `terms`) : armes / unités / orgs les plus citées.
- **Histogramme temporel** des mentions (`date_histogram`) : évolution dans le temps.
- **Co-occurrences** d'entités (quelles armes citées avec quelles unités).
- **Filtres** par période.

## Lire les métriques d'entraînement

`ENTS_F` (F-score) est la métrique principale. Elle combine précision
(`ENTS_P`, justesse des prédictions) et rappel (`ENTS_R`, exhaustivité).
Un F-score qui progresse = le modèle apprend. S'il stagne bas, il faut
plus ou de meilleures annotations.

## Sécurité

Aucune clé (OpenAI, Elastic) n'est écrite dans le code : tout passe par des
variables d'environnement. Ne committez jamais vos secrets.
