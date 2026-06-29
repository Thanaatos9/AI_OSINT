"""
Étape 4 — Inférence sur tout le corpus
======================================
Applique le modèle entraîné (./output/model-best) à TOUS les articles du
corpus et produit data/enriched.jsonl : chaque article + ses entités
regroupées par label (weapons / mil_units / mil_orgs), prêtes pour
Elasticsearch.

  Que constatez-vous ? (question du cours)
  -> Comparez les entités trouvées au texte. Le modèle générique seul ne
     trouvait pas WEAPON/MIL_UNIT/MIL_ORG ; le vôtre devrait. Notez les
     faux positifs/négatifs : c'est le matériau de votre analyse critique.

Usage : python src/4_infer.py
"""

import json
from collections import defaultdict
from pathlib import Path

import spacy

MODEL = "./output/model-best"
CORPUS = Path("data/corpus.jsonl")
OUT = Path("data/enriched.jsonl")

# label spaCy -> (champ ES de catégorie, clé de sous-catégorie)
LABEL_MAP = {
    "PERSON_MILITARY":    ("persons",    "military"),
    "PERSON_POLITICAL":   ("persons",    "political"),
    "PERSON_INTEL":       ("persons",    "intel"),
    "PERSON_DIPLOMAT":    ("persons",    "diplomat"),
    "PERSON_CEO":         ("persons",    "ceo"),
    "WEAPON_MISSILE":     ("weapons",    "missile"),
    "WEAPON_DRONE":       ("weapons",    "drone"),
    "WEAPON_ARTILLERY":   ("weapons",    "artillery"),
    "WEAPON_ARMOR":       ("weapons",    "armor"),
    "WEAPON_AIR":         ("weapons",    "air"),
    "WEAPON_NAVAL":       ("weapons",    "naval"),
    "WEAPON_BOMB":        ("weapons",    "bomb"),
    "WEAPON_CYBER":       ("weapons",    "cyber"),
    "UNIT_INFANTRY":      ("mil_units",  "infantry"),
    "UNIT_ARMOR":         ("mil_units",  "armor"),
    "UNIT_SPECIAL":       ("mil_units",  "special"),
    "UNIT_AIR":           ("mil_units",  "air"),
    "UNIT_NAVAL":         ("mil_units",  "naval"),
    "UNIT_ARTILLERY":     ("mil_units",  "artillery"),
    "ORG_COMMAND":        ("mil_orgs",   "command"),
    "ORG_MINISTRY":       ("mil_orgs",   "ministry"),
    "ORG_ALLIANCE":       ("mil_orgs",   "alliance"),
    "ORG_INTEL":          ("mil_orgs",   "intel"),
    "ORG_PMC":            ("mil_orgs",   "pmc"),
    "ORG_INDUSTRY":       ("mil_orgs",   "industry"),
    "LOC_CITY":           ("locations",  "city"),
    "LOC_REGION":         ("locations",  "region"),
    "LOC_FRONT":          ("locations",  "front"),
    "LOC_BASE":           ("locations",  "base"),
    "OP_OFFENSIVE":       ("operations", "offensive"),
    "OP_DEFENSIVE":       ("operations", "defensive"),
    "OP_CYBER":           ("operations", "cyber"),
    "OP_INTEL":           ("operations", "intel"),
    "COUNTRY_BELLIGERENT": ("countries", "belligerent"),
    "COUNTRY_SUPPORTER":  ("countries",  "supporter"),
    "COUNTRY_NEUTRAL":    ("countries",  "neutral"),
    "SUPPLY_AID":         ("supply",     "aid"),
    "SUPPLY_AMMO":        ("supply",     "ammo"),
    "SUPPLY_FUEL":        ("supply",     "fuel"),
    "SUPPLY_INTEL":       ("supply",     "intel"),
    "EVENT_STRIKE":       ("events",     "strike"),
    "EVENT_BATTLE":       ("events",     "battle"),
    "EVENT_CAPTURE":      ("events",     "capture"),
    "EVENT_RETREAT":      ("events",     "retreat"),
    "EVENT_NEGOTIATION":  ("events",     "negotiation"),
    "TACTIC_MANEUVER":    ("tactics",    "maneuver"),
    "TACTIC_SIEGE":       ("tactics",    "siege"),
    "TACTIC_RECON":       ("tactics",    "recon"),
    "TACTIC_EW":          ("tactics",    "ew"),
}

ES_CATEGORIES = ["persons", "weapons", "mil_units", "mil_orgs",
                 "locations", "operations", "countries",
                 "supply", "events", "tactics"]


def main():
    nlp = spacy.load(MODEL)
    articles = [json.loads(l) for l in CORPUS.open(encoding="utf-8")]
    print(f"Inférence sur {len(articles)} articles...")

    with OUT.open("w", encoding="utf-8") as f:
        texts = [a["text"] for a in articles]
        for art, doc in zip(articles, nlp.pipe(texts, batch_size=64)):
            # buckets[catégorie][sous-catégorie] = set de mentions
            buckets: dict[str, dict[str, set]] = {c: defaultdict(set) for c in ES_CATEGORIES}
            for ent in doc.ents:
                mapping = LABEL_MAP.get(ent.label_)
                if mapping:
                    cat, sub = mapping
                    buckets[cat][sub].add(ent.text.strip())

            # sérialise : dict de sous-catégorie -> liste triée
            entities = {
                cat: {sub: sorted(mentions) for sub, mentions in subs.items()}
                for cat, subs in buckets.items()
                if subs
            }
            record = {
                "id":       art["id"],
                "title":    art["title"],
                "date":     art["date"],
                "url":      art["url"],
                "text":     art["text"],
                **entities,
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"Écrit : {OUT}")


if __name__ == "__main__":
    main()
