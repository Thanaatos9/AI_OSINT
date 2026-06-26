"""
Étape 1 — Extraction du texte
=============================
Part de data_set.json (corpus brut TASS) et produit un corpus propre :
  - parse le JSON
  - filtre sur la rubrique "Military operation in Ukraine"
  - isole le champ texte + garde les métadonnées utiles (date, titre, url, id)
  - nettoyage minimal (espaces, caractères parasites)
  - conserve le découpage PAR ARTICLE (1 ligne JSON = 1 article)

Sortie : data/corpus.jsonl  (format JSON Lines : un objet JSON par ligne)
"""

import json
import re
import datetime
from pathlib import Path

# --- Chemins ---------------------------------------------------------------
SRC = Path("data/data_set.json")
OUT = Path("data/corpus.jsonl")

# Mettre None pour garder TOUT le corpus ; sinon filtre sur la rubrique.
MARK_FILTER = "Military operation in Ukraine"


def clean_text(text: str) -> str:
    """Nettoyage minimal et non destructif.

    On NE supprime PAS de mots et on ne change pas la casse : un NER apprend
    sur des offsets de caractères, donc toute modif doit préserver le texte
    autant que possible. On se contente de normaliser les espaces et de
    retirer quelques artefacts d'encodage.
    """
    if not text:
        return ""
    # Normalise les guillemets/apostrophes typographiques vers ASCII simple
    text = text.replace("\u201c", '"').replace("\u201d", '"')
    text = text.replace("\u2018", "'").replace("\u2019", "'")
    text = text.replace("\u2014", "-").replace("\u2013", "-")
    # Espaces insécables -> espace normal
    text = text.replace("\u00a0", " ")
    # Compacte les espaces multiples / retours ligne
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def main():
    raw = json.loads(SRC.read_text(encoding="utf-8"))
    print(f"Articles bruts : {len(raw)}")

    kept = 0
    with OUT.open("w", encoding="utf-8") as f:
        for art in raw:
            if MARK_FILTER and art.get("mark") != MARK_FILTER:
                continue
            text = clean_text(art.get("text", ""))
            if not text:                      # on saute les textes vides
                continue
            ts = art.get("date")
            record = {
                "id": art.get("id"),
                "title": clean_text(art.get("title", "")),
                "date": datetime.datetime.fromtimestamp(
                            ts, datetime.timezone.utc).isoformat()
                        if ts else None,
                "url": "https://tass.com" + (art.get("link") or ""),
                "text": text,
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            kept += 1

    print(f"Articles conservés : {kept}")
    print(f"Écrit dans : {OUT}")


if __name__ == "__main__":
    main()
