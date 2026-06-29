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

    ALL_LABELS = {
        "PERSON_MILITARY", "PERSON_POLITICAL", "PERSON_INTEL",
        "PERSON_DIPLOMAT", "PERSON_CEO",
        "WEAPON_MISSILE", "WEAPON_DRONE", "WEAPON_ARTILLERY", "WEAPON_ARMOR",
        "WEAPON_AIR", "WEAPON_NAVAL", "WEAPON_BOMB", "WEAPON_CYBER",
        "UNIT_INFANTRY", "UNIT_ARMOR", "UNIT_SPECIAL", "UNIT_AIR",
        "UNIT_NAVAL", "UNIT_ARTILLERY",
        "ORG_COMMAND", "ORG_MINISTRY", "ORG_ALLIANCE", "ORG_INTEL",
        "ORG_PMC", "ORG_INDUSTRY",
        "LOC_CITY", "LOC_REGION", "LOC_FRONT", "LOC_BASE",
        "OP_OFFENSIVE", "OP_DEFENSIVE", "OP_CYBER", "OP_INTEL",
        "COUNTRY_BELLIGERENT", "COUNTRY_SUPPORTER", "COUNTRY_NEUTRAL",
        "SUPPLY_AID", "SUPPLY_AMMO", "SUPPLY_FUEL", "SUPPLY_INTEL",
        "EVENT_STRIKE", "EVENT_BATTLE", "EVENT_CAPTURE",
        "EVENT_RETREAT", "EVENT_NEGOTIATION",
        "TACTIC_MANEUVER", "TACTIC_SIEGE", "TACTIC_RECON", "TACTIC_EW",
    }

    total_ents = 0
    bad_offsets = 0
    overlap_removed = 0
    cleaned = []
    label_counts = {lbl: 0 for lbl in sorted(ALL_LABELS)}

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
            else:
                label_counts[lbl] = label_counts.get(lbl, 0) + 1
        cleaned.append([text, {"entities": valid,
                               "id": meta.get("id"), "date": meta.get("date")}])

    # Rapport global
    CATEGORIES = {
        "PERSON":  ["PERSON_MILITARY", "PERSON_POLITICAL", "PERSON_INTEL", "PERSON_DIPLOMAT", "PERSON_CEO"],
        "WEAPON":  ["WEAPON_MISSILE", "WEAPON_DRONE", "WEAPON_ARTILLERY", "WEAPON_ARMOR", "WEAPON_AIR", "WEAPON_NAVAL", "WEAPON_BOMB", "WEAPON_CYBER"],
        "UNIT":    ["UNIT_INFANTRY", "UNIT_ARMOR", "UNIT_SPECIAL", "UNIT_AIR", "UNIT_NAVAL", "UNIT_ARTILLERY"],
        "ORG":     ["ORG_COMMAND", "ORG_MINISTRY", "ORG_ALLIANCE", "ORG_INTEL", "ORG_PMC", "ORG_INDUSTRY"],
        "LOC":     ["LOC_CITY", "LOC_REGION", "LOC_FRONT", "LOC_BASE"],
        "OP":      ["OP_OFFENSIVE", "OP_DEFENSIVE", "OP_CYBER", "OP_INTEL"],
        "COUNTRY": ["COUNTRY_BELLIGERENT", "COUNTRY_SUPPORTER", "COUNTRY_NEUTRAL"],
        "SUPPLY":  ["SUPPLY_AID", "SUPPLY_AMMO", "SUPPLY_FUEL", "SUPPLY_INTEL"],
        "EVENT":   ["EVENT_STRIKE", "EVENT_BATTLE", "EVENT_CAPTURE", "EVENT_RETREAT", "EVENT_NEGOTIATION"],
        "TACTIC":  ["TACTIC_MANEUVER", "TACTIC_SIEGE", "TACTIC_RECON", "TACTIC_EW"],
    }
    total_valid = sum(label_counts.values())
    print("=== VALIDATION ===")
    print(f"Articles               : {len(data)}")
    print(f"Entités proposées      : {total_ents}")
    print(f"Offsets invalides      : {bad_offsets} (retirés)")
    print(f"Chevauchements retirés : {overlap_removed}")
    print(f"Entités valides        : {total_valid}")
    print(f"Entités/article (moy)  : {total_valid/max(len(data),1):.1f}")
    print("\nRépartition par catégorie :")
    for cat, sublabels in CATEGORIES.items():
        cat_total = sum(label_counts.get(l, 0) for l in sublabels)
        print(f"  {cat:<8} {cat_total:>5}  ", end="")
        for lbl in sublabels:
            n = label_counts.get(lbl, 0)
            if n:
                short = lbl.split("_", 1)[1]
                print(f"{short}={n} ", end="")
        print()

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
