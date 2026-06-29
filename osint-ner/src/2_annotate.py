"""
Étape 2 — Pré-annotation du corpus par LLM (OpenAI)
===================================================
Objectif : produire un premier jet d'annotations au format spaCy, que des
humains valideront ENSUITE (étape 2b, OBLIGATOIRE).

Schéma hiérarchique (10 catégories, 45 sous-labels) :

  PERSON      : PERSON_MILITARY  PERSON_POLITICAL  PERSON_INTEL
                PERSON_DIPLOMAT  PERSON_CEO
  WEAPON      : WEAPON_MISSILE   WEAPON_DRONE      WEAPON_ARTILLERY
                WEAPON_ARMOR     WEAPON_AIR        WEAPON_NAVAL
                WEAPON_BOMB      WEAPON_CYBER
  MIL_UNIT    : UNIT_INFANTRY    UNIT_ARMOR        UNIT_SPECIAL
                UNIT_AIR         UNIT_NAVAL        UNIT_ARTILLERY
  MIL_ORG     : ORG_COMMAND      ORG_MINISTRY      ORG_ALLIANCE
                ORG_INTEL        ORG_PMC           ORG_INDUSTRY
  GEO_LOC     : LOC_CITY         LOC_REGION        LOC_FRONT     LOC_BASE
  OPERATION   : OP_OFFENSIVE     OP_DEFENSIVE      OP_CYBER      OP_INTEL
  COUNTRY     : COUNTRY_BELLIGERENT  COUNTRY_SUPPORTER  COUNTRY_NEUTRAL
  SUPPLY      : SUPPLY_AID       SUPPLY_AMMO       SUPPLY_FUEL   SUPPLY_INTEL
  EVENT       : EVENT_STRIKE     EVENT_BATTLE      EVENT_CAPTURE
                EVENT_RETREAT    EVENT_NEGOTIATION
  TACTIC      : TACTIC_MANEUVER  TACTIC_SIEGE      TACTIC_RECON  TACTIC_EW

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

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()   # charge .env depuis le dossier courant (ou parent)

# --- Paramètres ------------------------------------------------------------
CORPUS = Path("data/corpus.jsonl")
OUT = Path("data/annotations_raw.json")
MODEL = "gpt-4o-mini"          # bon rapport qualité/prix pour de l'extraction
SAMPLE_SIZE = 400              # nombre d'articles à annoter
MAX_CHARS = 2500              # on tronque les textes très longs (coût + fenêtre)

client = OpenAI()             # lit OPENAI_API_KEY dans l'environnement

ALL_LABELS = {
    # PERSON
    "PERSON_MILITARY", "PERSON_POLITICAL", "PERSON_INTEL",
    "PERSON_DIPLOMAT", "PERSON_CEO",
    # WEAPON
    "WEAPON_MISSILE", "WEAPON_DRONE", "WEAPON_ARTILLERY", "WEAPON_ARMOR",
    "WEAPON_AIR", "WEAPON_NAVAL", "WEAPON_BOMB", "WEAPON_CYBER",
    # MIL_UNIT
    "UNIT_INFANTRY", "UNIT_ARMOR", "UNIT_SPECIAL", "UNIT_AIR",
    "UNIT_NAVAL", "UNIT_ARTILLERY",
    # MIL_ORG
    "ORG_COMMAND", "ORG_MINISTRY", "ORG_ALLIANCE", "ORG_INTEL",
    "ORG_PMC", "ORG_INDUSTRY",
    # GEO_LOC
    "LOC_CITY", "LOC_REGION", "LOC_FRONT", "LOC_BASE",
    # OPERATION
    "OP_OFFENSIVE", "OP_DEFENSIVE", "OP_CYBER", "OP_INTEL",
    # COUNTRY
    "COUNTRY_BELLIGERENT", "COUNTRY_SUPPORTER", "COUNTRY_NEUTRAL",
    # SUPPLY
    "SUPPLY_AID", "SUPPLY_AMMO", "SUPPLY_FUEL", "SUPPLY_INTEL",
    # EVENT
    "EVENT_STRIKE", "EVENT_BATTLE", "EVENT_CAPTURE",
    "EVENT_RETREAT", "EVENT_NEGOTIATION",
    # TACTIC
    "TACTIC_MANEUVER", "TACTIC_SIEGE", "TACTIC_RECON", "TACTIC_EW",
}

# --- Le prompt : c'est LE cœur de la qualité ------------------------------
# Règles : strict sur les 3 labels, sortie JSON pure, offsets de CARACTÈRES.
SYSTEM_PROMPT = """You are a precise Named Entity Recognition annotator for \
military OSINT. You label entities in English news text using EXACTLY the \
labels listed below — nothing else.

=== LABEL TAXONOMY (10 categories, 45 sub-labels) ===

PERSON subcategories:
- PERSON_MILITARY  : military commanders, generals, officers.
  Ex: Gerasimov, Zaluzhnyi, General Dvornikov
- PERSON_POLITICAL : presidents, ministers, elected officials.
  Ex: Zelensky, Shoigu, Biden, Macron
- PERSON_INTEL     : intelligence chiefs, spy agency heads.
  Ex: CIA Director Burns, FSB chief Bortnikov
- PERSON_DIPLOMAT  : ambassadors, envoys, negotiators.
  Ex: UN envoy, NATO Secretary General Stoltenberg
- PERSON_CEO       : defense industry executives.
  Ex: CEO of Rheinmetall, Lockheed CEO

WEAPON subcategories:
- WEAPON_MISSILE   : ballistic/cruise missiles, rockets.
  Ex: Kalibr, Iskander, ATACMS, Tochka-U
- WEAPON_DRONE     : offensive/kamikaze/ISR drones.
  Ex: Shahed-136, Lancet, Bayraktar TB2, Orlan-10
- WEAPON_ARTILLERY : artillery, MLRS, howitzers.
  Ex: Grad, Caesar, M777, HIMARS, Pion
- WEAPON_ARMOR     : tanks, IFVs, APCs, armored vehicles.
  Ex: T-90, Leopard 2, Bradley, BMP-3
- WEAPON_AIR       : aircraft, jets, helicopters.
  Ex: Su-35, F-16, Ka-52, MiG-31
- WEAPON_NAVAL     : warships, submarines, naval craft.
  Ex: Moskva cruiser, Kilo-class submarine, landing ship
- WEAPON_BOMB      : gravity bombs, glide bombs, munitions.
  Ex: FAB-500, JDAM, cluster munitions, thermobaric bomb
- WEAPON_CYBER     : cyber weapons, malware, hacking tools.
  Ex: Industroyer, Sandworm malware, wiperware

UNIT subcategories (combat units that operate in the field):
- UNIT_INFANTRY    : infantry brigades, battalions, regiments.
  Ex: 25th Airborne Brigade, 3rd battalion, motorized rifle regiment
- UNIT_ARMOR       : armored / tank units.
  Ex: 4th Tank Division, 1st Guards Tank Army
- UNIT_SPECIAL     : special forces, PMC, irregular units.
  Ex: Wagner PMC, Spetsnaz, Delta Force, Azov battalion
- UNIT_AIR         : air force squadrons, air armies.
  Ex: 39th Air Army, 96th Air Brigade
- UNIT_NAVAL       : fleets, flotillas, naval task forces.
  Ex: Black Sea Fleet, Pacific Fleet
- UNIT_ARTILLERY   : dedicated artillery units.
  Ex: 20th Artillery Brigade, HIMARS battery

ORG subcategories (high-level institutions, not field units):
- ORG_COMMAND      : general staffs, joint commands, HQs.
  Ex: General Staff, CENTCOM, Joint Chiefs of Staff
- ORG_MINISTRY     : defense ministries.
  Ex: Russian MoD, the Pentagon, UK MoD
- ORG_ALLIANCE     : military alliances.
  Ex: NATO, CSTO, AUKUS, coalition forces
- ORG_INTEL        : intelligence agencies.
  Ex: GUR, FSB, CIA, MI6, Mossad
- ORG_PMC          : private military companies at the org level.
  Ex: Wagner Group (as organization, not unit)
- ORG_INDUSTRY     : defense contractors and manufacturers.
  Ex: Rostec, Rheinmetall, Lockheed Martin, BAE Systems

LOC subcategories:
- LOC_CITY         : cities, towns, villages.
  Ex: Bakhmut, Kherson, Mariupol, Kyiv
- LOC_REGION       : regions, oblasts, provinces, districts.
  Ex: Zaporizhzhia oblast, Donbas, Crimea, Kharkiv region
- LOC_FRONT        : frontlines, sectors, salients, axes.
  Ex: the eastern front, Avdiivka salient, southern axis
- LOC_BASE         : military bases, installations, depots.
  Ex: Ramstein Air Base, Sevastopol naval base, Hostomel airport

OP subcategories (named or described military operations):
- OP_OFFENSIVE     : offensive campaigns and operations.
  Ex: Operation Z, the Kharkiv counteroffensive, the Kyiv assault
- OP_DEFENSIVE     : defensive operations and stands.
  Ex: the defense of Kyiv, Operation Fortitude
- OP_CYBER         : named cyber operations.
  Ex: Ghostwriter campaign, the Viasat hack, Operation Groundbait
- OP_INTEL         : intelligence / reconnaissance operations.
  Ex: ISR mission, intelligence-gathering operation

COUNTRY subcategories:
- COUNTRY_BELLIGERENT : countries directly at war.
  Ex: Russia, Ukraine
- COUNTRY_SUPPORTER   : countries supplying arms or aid.
  Ex: United States, Germany, Poland, UK
- COUNTRY_NEUTRAL     : mediator or neutral states.
  Ex: Turkey, China, India, Switzerland

SUPPLY subcategories:
- SUPPLY_AID       : military aid packages, lend-lease.
  Ex: $400M aid package, lend-lease shipment
- SUPPLY_AMMO      : ammunition, shells, rounds.
  Ex: 155mm shells, artillery rounds, ammunition stockpile
- SUPPLY_FUEL      : fuel, petroleum logistics.
  Ex: fuel depot, diesel supply convoy
- SUPPLY_INTEL     : intelligence sharing, targeting data.
  Ex: satellite imagery shared, targeting data, signals intelligence

EVENT subcategories (discrete named incidents):
- EVENT_STRIKE     : missile/drone/air strikes, bombardments.
  Ex: the Kramatorsk strike, missile barrage on Kyiv
- EVENT_BATTLE     : battles, engagements, urban fighting.
  Ex: the Battle of Bakhmut, fighting in Kherson
- EVENT_CAPTURE    : territorial captures, falls of cities.
  Ex: fall of Mariupol, capture of Kherson, seizure of the plant
- EVENT_RETREAT    : withdrawals, retreats, pullbacks.
  Ex: Russian withdrawal from Kharkiv, retreat from Kherson
- EVENT_NEGOTIATION: talks, ceasefires, peace negotiations.
  Ex: Istanbul talks, ceasefire agreement, prisoner exchange

TACTIC subcategories:
- TACTIC_MANEUVER  : tactical maneuvers on the battlefield.
  Ex: flanking movement, encirclement, pincer maneuver
- TACTIC_SIEGE     : sieges, blockades, encirclements.
  Ex: siege of Azovstal, naval blockade, city encirclement
- TACTIC_RECON     : reconnaissance and surveillance activities.
  Ex: drone reconnaissance, forward observation, ISR patrol
- TACTIC_EW        : electronic warfare activities.
  Ex: GPS jamming, signal spoofing, electronic warfare system

=== STRICT RULES ===
1. Use ONLY the 45 labels above. Never invent new ones.
2. Return character offsets (start, end) into the EXACT text given. \
The substring text[start:end] MUST equal the entity surface form.
3. Label the minimal meaningful span (e.g. "Kalibr" not "Kalibr missiles" \
unless both words name the system).
4. A country name used geographically (place) -> LOC_REGION, not COUNTRY_*.
5. If unsure whether something fits, DO NOT label it. Precision over recall.
6. Output ONLY valid JSON. No markdown, no comments, no explanation.

Output format:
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
        if label not in ALL_LABELS:
            continue
        if not (isinstance(start, int) and isinstance(end, int)):
            continue
        if 0 <= start < end <= len(text):
            clean.append([start, end, label])
    return clean


def save(results):
    OUT.write_text(json.dumps(results, ensure_ascii=False, indent=2),
                   encoding="utf-8")


def main():
    articles = [json.loads(l) for l in CORPUS.open(encoding="utf-8")]
    sample = articles[:SAMPLE_SIZE]
    print(f"Annotation de {len(sample)} articles avec {MODEL}...")

    # Reprise : si OUT existe déjà, on ne ré-annote pas les articles déjà faits.
    results = []
    done_ids = set()
    if OUT.exists():
        results = json.loads(OUT.read_text(encoding="utf-8"))
        done_ids = {meta.get("id") for _, meta in results}
        print(f"Reprise : {len(results)} annotations déjà présentes dans {OUT}")

    try:
        for i, art in enumerate(sample, 1):
            if art["id"] in done_ids:
                continue
            text = art["text"][:MAX_CHARS]
            try:
                ents = annotate_one(text)
            except Exception as e:
                print(f"  [{i}] ERREUR : {e} — on saute")
                continue
            results.append([text, {"entities": ents,
                                    "id": art["id"], "date": art["date"]}])
            save(results)          # écrit le résultat dès qu'un article est annoté
            if i % 25 == 0:
                print(f"  {i}/{len(sample)} faits")
            time.sleep(0.2)        # léger throttle pour rester sous les rate limits
    except KeyboardInterrupt:
        print(f"\nInterrompu — {len(results)} annotations déjà sauvegardées dans {OUT}.")
        return

    print(f"Écrit {len(results)} annotations dans {OUT}")
    print("\n>>> ÉTAPE SUIVANTE OBLIGATOIRE : validation humaine (2b_validate.py)")


if __name__ == "__main__":
    main()
