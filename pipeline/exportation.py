"""Étape 3 du pipeline : écrire le modèle et sa fiche, les deux seuls fichiers dont l'API a besoin."""

import hashlib
import json
from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd
import sklearn
from sklearn.pipeline import Pipeline

from pipeline.modelisation import PRIX
from pipeline.preparation import DERNIERE_ANNEE, RACINE, REFERENCES

DOSSIER = RACINE / "modele"
NOMS = {"Maize": "Maïs", "Rice": "Riz", "Soybean": "Soja", "Wheat": "Blé"}
CLIMAT = ["pluie_mm", "temperature_c", "pesticides_kg_ha"]
PART_NOTABLE = 0.05  # un pays « pratique » une culture si elle occupe au moins 5 % de la surface des quatre cultures


def decrire_pays(df: pd.DataFrame) -> dict[str, dict]:
    """Climat récent de chaque pays et cultures qui y sont vraiment pratiquées, d'après les surfaces récoltées."""
    climat = df[df["annee"] > DERNIERE_ANNEE - 3].groupby("pays")[CLIMAT].mean().round(2)
    surfaces = pd.read_csv(REFERENCES / "surfaces_recoltees.csv").pivot(
        index="pays", columns="culture", values="surface_ha"
    )
    parts = surfaces.div(surfaces.sum(axis=1), axis=0)
    noms_francais = pd.read_csv(REFERENCES / "pays_francais.csv").set_index("pays")["nom_francais"]
    pays = {
        noms_francais[nom]: {**ligne, "cultures": [c for c in NOMS if parts.loc[nom, c] >= PART_NOTABLE]}
        for nom, ligne in climat.to_dict("index").items()
    }
    return dict(sorted(pays.items()))


def creer_fiche(df: pd.DataFrame, parametres: dict, mesures: dict, marges: dict) -> dict:
    """Carte d'identité du modèle : d'où il vient, ce qu'il vaut, et ce que l'API doit savoir pour l'utiliser."""
    observations = df.drop_duplicates(["pays", "annee"])
    return {
        "entraine_le": datetime.now().isoformat(timespec="minutes"),
        "algorithme": "Extra Trees",
        "hyperparametres": parametres["hyperparametres"],
        "scikit_learn": sklearn.__version__,
        "donnees": {
            "lignes": len(df),
            "pays": df["pays"].nunique(),
            "empreinte": hashlib.sha256(df.to_csv(index=False, lineterminator="\n").encode()).hexdigest()[:12],
        },
        "mesures_test": {nom: round(valeur, 3) for nom, valeur in mesures.items()},
        "annee_de_reference": DERNIERE_ANNEE,
        # Plage des valeurs observées ; le dernier centile de pesticides est écarté (petits territoires atypiques)
        "domaine": {
            nom: [
                float(observations[nom].min()),
                float(observations[nom].quantile(0.99 if nom == "pesticides_kg_ha" else 1).round(1)),
            ]
            for nom in CLIMAT
        },
        "cultures": {
            culture: {"nom": nom, "prix_usd_t": PRIX[culture], "fourchette": list(marges[culture])}
            for culture, nom in NOMS.items()
        },
        "pays": decrire_pays(df),
    }


def exporter(modele: Pipeline, fiche: dict, dossier: Path = DOSSIER) -> None:
    """Écrit d'abord à côté, puis remplace d'un coup : l'ancien modèle reste utilisable si l'écriture échoue."""
    dossier.mkdir(exist_ok=True)
    joblib.dump(modele, dossier / "nouveau.joblib", compress=3)
    (dossier / "nouveau.json").write_text(
        json.dumps(fiche, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n"
    )
    (dossier / "nouveau.joblib").replace(dossier / "modele_rendement.joblib")
    (dossier / "nouveau.json").replace(dossier / "fiche_modele.json")
