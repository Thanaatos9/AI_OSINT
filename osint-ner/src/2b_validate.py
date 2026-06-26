"""
Étape 2b — Validation des annotations (OBLIGATOIRE)
===================================================
Le cours insiste : la validation humaine est obligatoire. Ce script fait
le travail mécanique pour préparer cette relecture :

  1. Vérifie que chaque offset pointe bien sur le bon texte.
  2. Détecte les entités qui se CHEVAUCHENT (spaCy refuse de s'entraîner
     dessus -> il faut les corriger).
  3. Produit un rapport lisible (review_sample.txt) où chaque entité est
     montrée en contexte, pour que des humains relisent un échantillon.
  4. Écrit annotations.json : la version nettoyée (chevauchements retirés)
     prête pour la conversion en .spacy.

Vous DEVEZ ouvrir review_sample.txt et relire à la main. Corrigez les
erreurs flagrantes dans annotations.json avant l'entraînement.
"""

import json
import random
from pathlib import Path

IN = Path("data/annotations_raw.json")
OUT = Path("data/annotations.json")
REPORT = Path("data/review_sample.txt")
N_REVIEW = 40       # nombre d'articles à présenter pour relecture humaine


def remove_overlaps(entities):
    """Retire les entités qui se chevauchent (garde la première rencontrée).

    spaCy ne sait pas s'entraîner sur des entités qui se chevauchent ;
    on trie par position et on élimine tout ce qui empiète sur une entité
    déjà acceptée.
    """
    ents = sorted(entities, key=lambda e: (e[0], -e[1]))
    accepted = []
    last_end = -1
    for start, end, label in ents:
        if start >= last_end:
            accepted.append([start, end, label])
            last_end = end
    return accepted


def main():
    data = json.loads(IN.read_text(encoding="utf-8"))

    total_ents = 0
    bad_offsets = 0
    overlap_removed = 0
    cleaned = []
    label_counts = {"WEAPON": 0, "MIL_UNIT": 0, "MIL_ORG": 0}

    for text, meta in data:
        ents = meta.get("entities", [])
        # 1. offsets corrects
        valid = []
        for start, end, label in ents:
            total_ents += 1
            if 0 <= start < end <= len(text):
                valid.append([start, end, label])
            else:
                bad_offsets += 1
        # 2. chevauchements
        before = len(valid)
        valid = remove_overlaps(valid)
        overlap_removed += before - len(valid)
        for _, _, lbl in valid:
            if lbl in label_counts:
                label_counts[lbl] += 1
        cleaned.append([text, {"entities": valid,
                               "id": meta.get("id"), "date": meta.get("date")}])

    # Rapport global
    print("=== VALIDATION ===")
    print(f"Articles               : {len(data)}")
    print(f"Entités proposées      : {total_ents}")
    print(f"Offsets invalides      : {bad_offsets} (retirés)")
    print(f"Chevauchements retirés : {overlap_removed}")
    print(f"Répartition par label  : {label_counts}")
    print(f"Entités/article (moy)  : {sum(label_counts.values())/max(len(data),1):.1f}")

    # 3. Échantillon de relecture humaine en contexte
    sample = random.sample(cleaned, min(N_REVIEW, len(cleaned)))
    with REPORT.open("w", encoding="utf-8") as f:
        f.write("RELECTURE HUMAINE — vérifiez que chaque [ENTITÉ](LABEL) est correcte.\n")
        f.write("="*70 + "\n\n")
        for text, meta in sample:
            f.write(f"--- article {meta.get('id')} ---\n")
            # insère des marqueurs visibles dans le texte
            ents = sorted(meta["entities"], key=lambda e: e[0], reverse=True)
            marked = text
            for start, end, label in ents:
                marked = (marked[:start] + f"[{marked[start:end]}]({label})"
                          + marked[end:])
            f.write(marked + "\n\n")

    OUT.write_text(json.dumps(cleaned, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    print(f"\nÉcrit : {OUT}")
    print(f"À relire À LA MAIN : {REPORT}")


if __name__ == "__main__":
    main()
