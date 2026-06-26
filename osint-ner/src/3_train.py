"""
Étape 3 (entraînement) — Ré-entraîner le NER
============================================
Lance l'entraînement spaCy à partir de config.cfg.

Équivaut à la commande du cours :
  python -m spacy train config.cfg \
      --output ./output \
      --paths.train ./data/train.spacy \
      --paths.dev ./data/dev.spacy

Le meilleur modèle est sauvegardé dans ./output/model-best.

Lecture des métriques (affichées pendant l'entraînement) :
  - ENTS_P  : précision  (parmi les entités prédites, combien sont justes)
  - ENTS_R  : rappel     (parmi les entités réelles, combien sont trouvées)
  - ENTS_F  : F-score    (moyenne harmonique P/R) -> LA métrique à regarder
  Un F-score qui monte = le modèle apprend. S'il stagne bas, il faut plus
  (ou de meilleures) annotations.
"""

import subprocess
import sys

CMD = [
    sys.executable, "-m", "spacy", "train", "config.cfg",
    "--output", "./output",
    "--paths.train", "./data/train.spacy",
    "--paths.dev", "./data/dev.spacy",
]


def main():
    print("Lancement de l'entraînement spaCy...\n")
    subprocess.run(CMD, check=True)
    print("\nModèle entraîné : ./output/model-best")


if __name__ == "__main__":
    main()
