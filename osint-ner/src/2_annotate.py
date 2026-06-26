"""
Étape 2 — Pré-annotation du corpus par LLM (OpenAI)
===================================================
Objectif : produire un premier jet d'annotations au format spaCy, que des
humains valideront ENSUITE (étape 2b, OBLIGATOIRE).

Schéma imposé (3 labels) :
  - WEAPON   : systèmes et matériels   (missiles, drones, blindés, lance-roquettes...)
  - MIL_UNIT : unités combattantes     (brigades, bataillons, régiments, divisions...)
  - MIL_ORG  : organisations de haut niveau (états-majors, ministères de la Défense...)

Sortie : data/annotations_raw.json
  Liste de [texte, {"entities": [[start, end, LABEL], ...]}]

IMPORTANT :
  - On n'annote QU'UN ÉCHANTILLON (SAMPLE_SIZE) pour entraîner le NER,
    pas les 4000 articles. Le NER entraîné fera ensuite l'inférence gratuite
    sur tout le corpus.
  - La clé API se lit dans la variable d'environnement OPENAI_API_KEY.
    Ne jamais écrire la clé en dur dans le code.
        export OPENAI_API_KEY="sk-..."
"""

import json
import os
import re
import time
from pathlib import Path

from openai import OpenAI   # pip install openai

# --- Paramètres ------------------------------------------------------------
CORPUS = Path("data/corpus.jsonl")
OUT = Path("data/annotations_raw.json")
MODEL = "gpt-4o-mini"          # bon rapport qualité/prix pour de l'extraction
SAMPLE_SIZE = 400              # nombre d'articles à annoter
MAX_CHARS = 2500              # on tronque les textes très longs (coût + fenêtre)

client = OpenAI()             # lit OPENAI_API_KEY dans l'environnement

# --- Le prompt : c'est LE cœur de la qualité ------------------------------
# Règles : strict sur les 3 labels, sortie JSON pure, offsets de CARACTÈRES.
SYSTEM_PROMPT = """You are a precise Named Entity Recognition annotator for \
military OSINT. You label entities in English news text using EXACTLY three \
labels and nothing else:

- WEAPON: weapon systems and materiel. Examples: Kalibr, Iskander, Shahed \
drones, T-90 tanks, Grad rocket launchers, FAB-500 bombs, S-400.
- MIL_UNIT: combat units that fight on the ground. Examples: the 25th \
brigade, 1st battalion, motorized rifle regiment, airborne division.
- MIL_ORG: high-level military organizations and institutions. Examples: \
the General Staff, Defense Ministry, Armed Forces of Ukraine, NATO, the \
Russian Navy.

STRICT RULES:
1. Use ONLY these three labels. Never invent others. Do NOT label persons, \
cities, countries, or dates.
2. Return character offsets (start, end) into the EXACT text given to you. \
The substring text[start:end] MUST equal the entity surface form.
3. Label the entity span only (e.g. "Kalibr missiles" -> label "Kalibr \
missiles" if both are the system name, otherwise just "Kalibr").
4. If unsure whether something fits, DO NOT label it. Precision over recall.
5. Output ONLY valid JSON. No markdown, no comments, no explanation.

Output format (a JSON object):
{"entities": [[start, end, "LABEL"], ...]}
If there are no entities: {"entities": []}
"""

USER_TEMPLATE = """Annotate this text. Return only the JSON object.

TEXT:
\"\"\"{text}\"\"\""""


def annotate_one(text: str) -> list:
    """Appelle le LLM sur un texte et renvoie une liste [start, end, label]."""
    resp = client.chat.completions.create(
        model=MODEL,
        temperature=0,                       # déterminisme maximal
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": USER_TEMPLATE.format(text=text)},
        ],
    )
    content = resp.choices[0].message.content
    data = json.loads(content)
    ents = data.get("entities", [])
    # Validation immédiate : on ne garde que les offsets corrects
    clean = []
    for item in ents:
        try:
            start, end, label = item[0], item[1], item[2]
        except (IndexError, TypeError):
            continue
        if label not in {"WEAPON", "MIL_UNIT", "MIL_ORG"}:
            continue
        if not (isinstance(start, int) and isinstance(end, int)):
            continue
        if 0 <= start < end <= len(text):
            clean.append([start, end, label])
    return clean


def main():
    articles = [json.loads(l) for l in CORPUS.open(encoding="utf-8")]
    sample = articles[:SAMPLE_SIZE]
    print(f"Annotation de {len(sample)} articles avec {MODEL}...")

    results = []
    for i, art in enumerate(sample, 1):
        text = art["text"][:MAX_CHARS]
        try:
            ents = annotate_one(text)
        except Exception as e:
            print(f"  [{i}] ERREUR : {e} — on saute")
            continue
        results.append([text, {"entities": ents,
                                "id": art["id"], "date": art["date"]}])
        if i % 25 == 0:
            print(f"  {i}/{len(sample)} faits")
        time.sleep(0.2)        # léger throttle pour rester sous les rate limits

    OUT.write_text(json.dumps(results, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    print(f"Écrit {len(results)} annotations dans {OUT}")
    print("\n>>> ÉTAPE SUIVANTE OBLIGATOIRE : validation humaine (2b_validate.py)")


if __name__ == "__main__":
    main()
