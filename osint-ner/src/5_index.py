"""
Étape 5 — Ingérer dans Elasticsearch
====================================
Crée l'index avec un mapping adapté et y pousse data/enriched.jsonl.

Prérequis :
  - Un cluster Elastic (https://cloud.elastic.co, 14 jours gratuits).
  - pip install elasticsearch
  - Renseignez ES_URL et ES_API_KEY (variables d'environnement) :
        export ES_URL="https://....es.cloud:443"
        export ES_API_KEY="..."
    Ne jamais écrire ces secrets en dur.

Mapping (cf. cours) :
  text      -> text     (recherche plein texte)
  date      -> date     (histogramme temporel)
  weapons   -> keyword  (agrégation terms : top armes)
  mil_units -> keyword
  mil_orgs  -> keyword

Usage : python src/5_index.py
"""

import json
import os
from pathlib import Path

from elasticsearch import Elasticsearch, helpers

ENRICHED = Path("data/enriched.jsonl")
INDEX = "tass-osint"

MAPPING = {
    "mappings": {
        "properties": {
            "title":     {"type": "text"},
            "text":      {"type": "text"},
            "date":      {"type": "date"},
            "url":       {"type": "keyword"},
            "weapons":   {"type": "keyword"},
            "mil_units": {"type": "keyword"},
            "mil_orgs":  {"type": "keyword"},
        }
    }
}


def main():
    es = Elasticsearch(os.environ["ES_URL"],
                       api_key=os.environ["ES_API_KEY"])

    if es.indices.exists(index=INDEX):
        print(f"L'index {INDEX} existe déjà — suppression.")
        es.indices.delete(index=INDEX)
    es.indices.create(index=INDEX, body=MAPPING)
    print(f"Index {INDEX} créé.")

    def actions():
        for line in ENRICHED.open(encoding="utf-8"):
            doc = json.loads(line)
            yield {"_index": INDEX, "_id": doc["id"], "_source": doc}

    ok, errors = helpers.bulk(es, actions(), raise_on_error=False)
    print(f"Documents indexés : {ok}")
    if errors:
        print(f"Erreurs : {len(errors)} (ex : {errors[0] if errors else None})")

    print("\nOuvrez Kibana -> Data Views (index 'tass-osint') -> Dashboards.")


if __name__ == "__main__":
    main()
