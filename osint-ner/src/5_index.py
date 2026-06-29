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

Mapping (10 catégories hiérarchiques, 45 sous-labels) :
  text, title  -> text     (recherche plein texte)
  date         -> date     (histogramme temporel)
  url          -> keyword
  persons      -> objet    (military, political, intel, diplomat, ceo)
  weapons      -> objet    (missile, drone, artillery, armor, air, naval, bomb, cyber)
  mil_units    -> objet    (infantry, armor, special, air, naval, artillery)
  mil_orgs     -> objet    (command, ministry, alliance, intel, pmc, industry)
  locations    -> objet    (city, region, front, base)
  operations   -> objet    (offensive, defensive, cyber, intel)
  countries    -> objet    (belligerent, supporter, neutral)
  supply       -> objet    (aid, ammo, fuel, intel)
  events       -> objet    (strike, battle, capture, retreat, negotiation)
  tactics      -> objet    (maneuver, siege, recon, ew)

  Chaque sous-champ est de type keyword -> agrégation terms directe dans Kibana.

Usage : python src/5_index.py
"""

import json
import os
from pathlib import Path

from dotenv import load_dotenv
from elasticsearch import Elasticsearch, helpers

load_dotenv()   # charge .env depuis le dossier courant (ou parent)

ENRICHED = Path("data/enriched.jsonl")
INDEX = "tass-osint"

def _kw_obj(*subfields):
    """Génère un mapping ES objet dont chaque sous-champ est keyword."""
    return {"properties": {sub: {"type": "keyword"} for sub in subfields}}


MAPPING = {
    "mappings": {
        "properties": {
            "title":  {"type": "text"},
            "text":   {"type": "text"},
            "date":   {"type": "date"},
            "url":    {"type": "keyword"},
            # --- entités hiérarchiques ---
            "persons":    _kw_obj("military", "political", "intel", "diplomat", "ceo"),
            "weapons":    _kw_obj("missile", "drone", "artillery", "armor", "air", "naval", "bomb", "cyber"),
            "mil_units":  _kw_obj("infantry", "armor", "special", "air", "naval", "artillery"),
            "mil_orgs":   _kw_obj("command", "ministry", "alliance", "intel", "pmc", "industry"),
            "locations":  _kw_obj("city", "region", "front", "base"),
            "operations": _kw_obj("offensive", "defensive", "cyber", "intel"),
            "countries":  _kw_obj("belligerent", "supporter", "neutral"),
            "supply":     _kw_obj("aid", "ammo", "fuel", "intel"),
            "events":     _kw_obj("strike", "battle", "capture", "retreat", "negotiation"),
            "tactics":    _kw_obj("maneuver", "siege", "recon", "ew"),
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
