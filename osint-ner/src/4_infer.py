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

# mapping label spaCy -> champ Elasticsearch
FIELD = {"WEAPON": "weapons", "MIL_UNIT": "mil_units", "MIL_ORG": "mil_orgs"}


def main():
    nlp = spacy.load(MODEL)
    articles = [json.loads(l) for l in CORPUS.open(encoding="utf-8")]
    print(f"Inférence sur {len(articles)} articles...")

    with OUT.open("w", encoding="utf-8") as f:
        # nlp.pipe est bien plus rapide que boucler nlp(text)
        texts = [a["text"] for a in articles]
        for art, doc in zip(articles, nlp.pipe(texts, batch_size=64)):
            buckets = defaultdict(set)          # set -> déduplique les mentions
            for ent in doc.ents:
                if ent.label_ in FIELD:
                    buckets[FIELD[ent.label_]].add(ent.text.strip())
            record = {
                "id": art["id"],
                "title": art["title"],
                "date": art["date"],
                "url": art["url"],
                "text": art["text"],
                "weapons": sorted(buckets["weapons"]),
                "mil_units": sorted(buckets["mil_units"]),
                "mil_orgs": sorted(buckets["mil_orgs"]),
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"Écrit : {OUT}")


if __name__ == "__main__":
    main()
