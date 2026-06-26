"""
Étape 3 (partie conversion) — annotations.json -> .spacy
========================================================
Convertit les annotations validées en fichiers binaires DocBin (.spacy),
le format que `spacy train` attend. Fait aussi le split train/dev (80/20).

  - train.spacy : 80% pour l'apprentissage
  - dev.spacy   : 20% pour l'évaluation honnête

On utilise char_span avec alignment_mode="contract" : si un offset tombe
au milieu d'un token, spaCy ajuste au lieu de jeter l'entité.

Usage : python src/3_convert.py
"""

import json
import random
from pathlib import Path

import spacy
from spacy.tokens import DocBin

IN = Path("data/annotations.json")
TRAIN = Path("data/train.spacy")
DEV = Path("data/dev.spacy")
SPLIT = 0.8
SEED = 42


def build_docbin(records, nlp):
    db = DocBin()
    skipped = 0
    for text, meta in records:
        doc = nlp.make_doc(text)
        ents = []
        for start, end, label in meta["entities"]:
            span = doc.char_span(start, end, label=label,
                                 alignment_mode="contract")
            if span is not None:
                ents.append(span)
            else:
                skipped += 1
        try:
            doc.ents = ents
        except ValueError:
            # chevauchement résiduel : on retombe sur l'ensemble filtré
            doc.ents = spacy.util.filter_spans(ents)
        db.add(doc)
    return db, skipped


def main():
    data = json.loads(IN.read_text(encoding="utf-8"))
    random.seed(SEED)
    random.shuffle(data)

    cut = int(len(data) * SPLIT)
    train_data, dev_data = data[:cut], data[cut:]

    nlp = spacy.blank("en")     # tokenizer anglais seul ; suffit pour DocBin

    db_train, sk1 = build_docbin(train_data, nlp)
    db_dev, sk2 = build_docbin(dev_data, nlp)

    db_train.to_disk(TRAIN)
    db_dev.to_disk(DEV)

    print(f"train : {len(train_data)} articles -> {TRAIN}")
    print(f"dev   : {len(dev_data)} articles -> {DEV}")
    print(f"entités ignorées (mauvais alignement token) : {sk1 + sk2}")


if __name__ == "__main__":
    main()
