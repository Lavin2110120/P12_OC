"""Étape 1 du pipeline : nettoyer les deux jeux de données, les fusionner et contrôler le résultat.

Chaque décision est expliquée et justifiée dans notebooks/P12_notebook_complet.ipynb (parties 2 à 5).
"""

from pathlib import Path

import numpy as np
import pandas as pd

from pipeline.pays import harmoniser

RACINE = Path(__file__).resolve().parents[1]
JEU_1 = RACINE / "Agriculture Crop Yield" / "crop_yield.csv"
JEU_2 = RACINE / "Crop Yield Prediction Dataset"
REFERENCES = Path(__file__).parent / "references"
SORTIE = RACINE / "data" / "dataset_consolide.csv"

PREMIERE_ANNEE, DERNIERE_ANNEE = 1990, 2013
CULTURES = {"Maize": "Maize", "Rice, paddy": "Rice", "Soybeans": "Soybean", "Wheat": "Wheat"}  # nom FAO -> nom du jeu 1
PRATIQUES = ["fertilisation", "irrigation"]
CLIMAT = ["culture", "classe_pluie", "classe_temp"]
COLONNES = ["pays", "annee", "culture", "pluie_mm", "temperature_c", "pesticides_kg_ha", *PRATIQUES, "rendement_t_ha"]


# --------------------------------------------------------------------------- jeu 1 : effet des pratiques
def charger_jeu_1(fichier: Path = JEU_1) -> pd.DataFrame:
    """Parcelles du jeu 1, limitées aux quatre cultures communes et aux rendements possibles."""
    jeu1 = pd.read_csv(fichier).rename(
        columns={
            "Crop": "culture",
            "Rainfall_mm": "pluie_mm",
            "Temperature_Celsius": "temperature_c",
            "Fertilizer_Used": "fertilisation",
            "Irrigation_Used": "irrigation",
            "Yield_tons_per_hectare": "rendement_t_ha",
        }
    )
    return jeu1[(jeu1["rendement_t_ha"] >= 0) & jeu1["culture"].isin(CULTURES.values())]


def ajouter_classes(df: pd.DataFrame) -> pd.DataFrame:
    """Situe chaque ligne dans le tiers sec / intermédiaire / humide et frais / tempéré / chaud de son jeu."""
    return df.assign(
        classe_pluie=pd.qcut(df["pluie_mm"], 3, labels=["sec", "intermédiaire", "humide"]),
        classe_temp=pd.qcut(df["temperature_c"], 3, labels=["frais", "tempéré", "chaud"]),
    )


def indices_de_pratiques(jeu1: pd.DataFrame) -> pd.DataFrame:
    """Rendement de chaque pratique divisé par la moyenne des quatre, par culture et par climat."""
    indices = (
        ajouter_classes(jeu1)
        .groupby(CLIMAT + PRATIQUES, observed=True)["rendement_t_ha"]
        .mean()
        .rename("moyenne")
        .reset_index()
    )
    indices["indice"] = indices["moyenne"] / indices.groupby(CLIMAT, observed=True)["moyenne"].transform("mean")
    return indices[CLIMAT + PRATIQUES + ["indice"]]


# --------------------------------------------------------------------------- jeu 2 : rendements réels
def charger_jeu_2(
    dossier: Path = JEU_2, fichier_surfaces: Path = REFERENCES / "surfaces_cultivees.csv"
) -> pd.DataFrame:
    """Rendements FAO par pays, année et culture, avec pluie, température et pesticides (kg/ha)."""
    cles = ["pays", "annee"]

    rendements = pd.read_csv(dossier / "yield.csv").rename(columns={"Area": "pays", "Year": "annee"})
    # « China » additionne la Chine continentale, Taïwan, Hong Kong et Macao : on garde « China, mainland »
    rendements = rendements[
        (rendements["pays"] != "China")
        & rendements["Item"].isin(CULTURES)
        & rendements["annee"].between(PREMIERE_ANNEE, DERNIERE_ANNEE)
    ]
    jeu2 = pd.DataFrame(
        {
            "pays": harmoniser(rendements["pays"]),
            "annee": rendements["annee"],
            "culture": rendements["Item"].map(CULTURES),
            "rendement_t_ha": rendements["Value"] / 10_000,
        }
    )  # 10 000 hectogrammes = 1 tonne

    # Pesticides : tonnes par pays -> kilos par hectare cultivé
    surfaces = pd.read_csv(fichier_surfaces).sort_values(cles)
    surfaces["surface_cultivee_ha"] = surfaces.groupby("pays")["surface_cultivee_ha"].transform(
        lambda s: s.interpolate(limit_direction="both")
    )
    pesticides = pd.read_csv(dossier / "pesticides.csv").rename(columns={"Area": "pays", "Year": "annee"})
    pesticides = pesticides.assign(pays=harmoniser(pesticides["pays"])).merge(surfaces, on=cles, validate="one_to_one")
    pesticides["pesticides_kg_ha"] = pesticides["Value"] * 1000 / pesticides["surface_cultivee_ha"]

    # Pluie : une moyenne de long terme par pays, la médiane corrige quelques valeurs isolées erronées
    pluie = pd.read_csv(dossier / "rainfall.csv", na_values="..")
    pluie.columns = ["pays", "annee", "pluie_mm"]
    pluie = pluie.assign(pays=harmoniser(pluie["pays"])).groupby("pays")["pluie_mm"].median().dropna().reset_index()

    # Température : moyenne des séries d'un pays ; 2013, année incomplète, est remplacée par la moyenne 2010-2012
    temperature = pd.read_csv(dossier / "temp.csv").rename(columns={"country": "pays", "year": "annee"})
    temperature = temperature[temperature["annee"].between(PREMIERE_ANNEE, DERNIERE_ANNEE)].drop_duplicates()
    temperature = temperature.assign(pays=harmoniser(temperature["pays"])).groupby(cles)["avg_temp"].mean().unstack()
    temperature[2013] = temperature[[2010, 2011, 2012]].mean(axis=1)
    temperature = temperature.stack().rename("temperature_c").reset_index()

    # validate="many_to_one" : arrêt immédiat si une jointure risque de dupliquer des lignes
    jeu2 = (
        jeu2.merge(pesticides[[*cles, "pesticides_kg_ha"]], on=cles, validate="many_to_one")
        .merge(pluie, on="pays", validate="many_to_one")
        .merge(temperature, on=cles, validate="many_to_one")
    )
    return jeu2[(jeu2["rendement_t_ha"] >= 0.1) & (jeu2["pluie_mm"] >= 100)].reset_index(drop=True)


# --------------------------------------------------------------------------- fusion, contrôles, export
def fusionner(indices: pd.DataFrame, jeu2: pd.DataFrame) -> pd.DataFrame:
    """Décline chaque rendement FAO en quatre scénarios (avec ou sans engrais, avec ou sans irrigation)."""
    fusion = ajouter_classes(jeu2).merge(indices, on=CLIMAT)
    fusion["rendement_t_ha"] *= fusion["indice"]
    return (
        fusion[COLONNES]
        .astype({"fertilisation": int, "irrigation": int})
        .round({"pluie_mm": 0, "temperature_c": 2, "pesticides_kg_ha": 4, "rendement_t_ha": 4})
        .sort_values(["pays", "annee", "culture", *PRATIQUES])
        .reset_index(drop=True)
    )


def controler(df: pd.DataFrame) -> None:
    """Contrôles qualité : lève une erreur qui arrête le pipeline si l'un d'eux échoue."""
    controles = {
        "colonnes attendues": list(df.columns) == COLONNES,
        "aucune valeur manquante": df.notna().all().all(),
        "aucun doublon": not df.duplicated(["pays", "annee", "culture", *PRATIQUES]).any(),
        "quatre cultures": set(df["culture"]) == set(CULTURES.values()),
        "quatre scénarios par observation": (df.groupby(["pays", "annee", "culture"]).size() == 4).all(),
        "rendements entre 0 et 25 t/ha": df["rendement_t_ha"].between(0, 25, inclusive="neither").all(),
        "pluie entre 100 et 3 500 mm": df["pluie_mm"].between(100, 3500).all(),
        "température entre 0 et 35 °C": df["temperature_c"].between(0, 35).all(),
        "pesticides entre 0 et 100 kg/ha": df["pesticides_kg_ha"].between(0, 100).all(),
    }
    echecs = [nom for nom, ok in controles.items() if not ok]
    if echecs:
        raise ValueError("Contrôle qualité des données échoué : " + ", ".join(echecs))


def preparer(sortie: Path | None = SORTIE) -> pd.DataFrame:
    """Enchaîne nettoyage, fusion et contrôles, puis écrit le fichier consolidé."""
    manquants = [str(f.relative_to(RACINE)) for f in (JEU_1, JEU_2 / "yield.csv") if not f.exists()]
    if manquants:
        raise FileNotFoundError("Données brutes introuvables : " + ", ".join(manquants))
    final = fusionner(indices_de_pratiques(charger_jeu_1()), charger_jeu_2())
    controler(final)
    if sortie:
        sortie.parent.mkdir(exist_ok=True)
        final.to_csv(sortie, index=False, encoding="utf-8", lineterminator="\n")
    return final


def prix_de_reference(annees: tuple[int, int] = (2020, 2024)) -> dict[str, float]:
    """Prix de vente par culture, en dollars par tonne : moyenne des prix payés aux producteurs sur cinq ans."""
    prix = pd.read_csv(REFERENCES / "prix_producteurs.csv")
    prix = prix[prix["annee"].between(*annees)].groupby("culture")["prix_usd_t"].mean()
    return {culture: float(np.round(valeur)) for culture, valeur in prix.items()}
