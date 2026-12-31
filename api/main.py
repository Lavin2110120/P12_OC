"""API du projet P12 : prédire un rendement et conseiller une culture.

Lancement, depuis la racine du projet : uvicorn api.main:app
Documentation interactive             : http://localhost:8000/docs
"""

import json
from enum import StrEnum
from pathlib import Path
from typing import Annotated

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field

from api import conseil

# Le modèle est chargé une seule fois, au démarrage : s'il manque ou s'il est abîmé, l'API refuse de démarrer
DOSSIER = Path(__file__).resolve().parents[1] / "modele"
MODELE = joblib.load(DOSSIER / "modele_rendement.joblib")
FICHE = json.loads((DOSSIER / "fiche_modele.json").read_text(encoding="utf-8"))
Culture = StrEnum("Culture", {nom: nom for nom in FICHE["cultures"]})

app = FastAPI(
    title="Rendement et recommandation de cultures",
    version="1.0.0",
    description="Prédit le rendement d'une culture et conseille la plus intéressante selon les conditions de la parcelle.",
)


# --------------------------------------------------------------------------- ce que l'API reçoit
class Conditions(BaseModel):
    """Conditions de la parcelle. Toute valeur impossible ou tout champ inconnu est refusé (erreur 422)."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    pluie_mm: float = Field(gt=0, le=5000, description="Pluie annuelle, en mm", examples=[867])
    temperature_c: float = Field(ge=-10, le=45, description="Température moyenne annuelle, en °C", examples=[11.4])
    pesticides_kg_ha: float = Field(ge=0, le=100, description="Pesticides, en kg par hectare", examples=[3.5])
    fertilisation: bool = Field(description="Engrais apporté ?", examples=[True])
    irrigation: bool = Field(description="Parcelle irriguée ?", examples=[False])
    prix_usd_t: dict[Culture, Annotated[float, Field(gt=0, le=100_000)]] = Field(
        default={},
        description="Prix de vente en dollars par tonne ; à défaut, moyenne mondiale",
        examples=[{"Maize": 302}],
    )


class DemandePrediction(Conditions):
    culture: Culture = Field(description="Culture envisagée", examples=["Maize"])


# --------------------------------------------------------------------------- ce que l'API renvoie
class Estimation(BaseModel):
    culture: str
    nom: str
    rendement_t_ha: float
    fourchette_t_ha: tuple[float, float] = Field(
        description="Le rendement réel devrait s'y trouver environ 8 fois sur 10"
    )
    prix_usd_t: float
    recette_usd_ha: int = Field(description="Rendement × prix, avant déduction des coûts")
    pratique: str = Field(
        description="Présence de la culture sous un climat comparable : courante, possible, rare ou inconnue"
    )
    pays_qui_la_cultivent: int
    eau_suffisante: bool


class ReponsePrediction(Estimation):
    pays_comparables: int
    avertissements: list[str]


class Conseil(BaseModel):
    culture: str | None = Field(description="Vide si aucune culture n'est réaliste dans ces conditions")
    nom: str | None
    explication: str


class ReponseRecommandation(BaseModel):
    conseil: Conseil
    classement: list[Estimation] = Field(description="Toutes les cultures, du rendement le plus élevé au plus faible")
    pays_comparables: int
    avertissements: list[str]


# --------------------------------------------------------------------------- calculs
def estimer(conditions: Conditions, cultures: list[str]) -> tuple[list[dict], int, list[str]]:
    """Interroge le modèle pour chaque culture, puis ajoute recette, réalisme et avertissements."""
    saisie = conditions.model_dump(
        include={"pluie_mm", "temperature_c", "pesticides_kg_ha", "fertilisation", "irrigation"}
    )
    parcelles = pd.DataFrame(
        [{**saisie, "culture": culture, "annee": FICHE["annee_de_reference"]} for culture in cultures]
    )
    comparables = conseil.pays_comparables(FICHE["pays"], conditions.pluie_mm, conditions.temperature_c)

    estimations = []
    for culture, rendement in zip(cultures, MODELE.predict(parcelles), strict=True):
        infos = FICHE["cultures"][culture]
        prix = conditions.prix_usd_t.get(culture, infos["prix_usd_t"])
        pratique, nombre = conseil.pratique_locale(culture, FICHE["pays"], comparables)
        estimations.append(
            {
                "culture": culture,
                "nom": infos["nom"],
                "rendement_t_ha": round(rendement, 2),
                "fourchette_t_ha": tuple(round(rendement * borne, 2) for borne in infos["fourchette"]),
                "prix_usd_t": prix,
                "recette_usd_ha": round(rendement * prix),
                "pratique": pratique,
                "pays_qui_la_cultivent": nombre,
                "eau_suffisante": conseil.eau_suffisante(culture, conditions.pluie_mm, conditions.irrigation),
            }
        )
    return (
        estimations,
        len(comparables),
        conseil.avertissements(saisie, FICHE["domaine"], len(comparables), estimations),
    )


# --------------------------------------------------------------------------- points d'accès
@app.get("/health", summary="L'API fonctionne-t-elle ?")
def sante() -> dict:
    return {
        "statut": "ok",
        "modele": FICHE["algorithme"],
        "entraine_le": FICHE["entraine_le"],
        "donnees": FICHE["donnees"]["empreinte"],
    }


@app.get("/referentiel", summary="Cultures, prix, pays et plages de valeurs connus du modèle")
def referentiel() -> dict:
    return {nom: FICHE[nom] for nom in ("cultures", "domaine", "pays", "mesures_test", "annee_de_reference")}


@app.post("/predict", summary="Rendement attendu pour une culture")
def predire(demande: DemandePrediction) -> ReponsePrediction:
    (estimation,), nb_comparables, messages = estimer(demande, [demande.culture.value])
    return ReponsePrediction(**estimation, pays_comparables=nb_comparables, avertissements=messages)


@app.post("/recommend", summary="Classement de toutes les cultures et conseil")
def recommander(conditions: Conditions) -> ReponseRecommandation:
    estimations, nb_comparables, messages = estimer(conditions, list(FICHE["cultures"]))
    choix = conseil.choisir(estimations)
    return ReponseRecommandation(
        conseil=Conseil(
            culture=choix and choix["culture"],
            nom=choix and choix["nom"],
            explication=conseil.expliquer(choix, estimations, nb_comparables),
        ),
        classement=sorted(estimations, key=lambda e: e["rendement_t_ha"], reverse=True),
        pays_comparables=nb_comparables,
        avertissements=messages,
    )
