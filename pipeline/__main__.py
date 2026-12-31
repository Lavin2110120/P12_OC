"""Pipeline MLOps complet. À lancer depuis la racine du projet : python -m pipeline

1. Préparer   nettoyage, fusion et contrôle des données
2. Optimiser  avec --optimiser seulement : recherche de réglages meilleurs que ceux de parametres.json
3. Entraîner  sur 80 % des pays
4. Évaluer    sur les 20 % de pays que le modèle n'a jamais vus
5. Décider    si un seuil de qualité n'est pas atteint : arrêt en erreur, le modèle en service est conservé
6. Exporter   nouvel entraînement sur tous les pays, puis remplacement du modèle en service

Le déroulement est affiché à l'écran et conservé dans logs/pipeline.log.
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import pandas as pd

from pipeline.exportation import DOSSIER, creer_fiche, exporter
from pipeline.modelisation import (
    CIBLE,
    ENTREES,
    FINALISTES,
    evaluer,
    fourchettes,
    modele_retenu,
    optimiser,
    separer,
    valider,
)
from pipeline.preparation import RACINE, preparer
from pipeline.suivi import enregistrer_mesures, enregistrer_recherche, mlflow, ouvrir_experience

PARAMETRES = Path(__file__).parent / "parametres.json"
JOURNAL = RACINE / "logs" / "pipeline.log"
journal = logging.getLogger("pipeline")


class QualiteInsuffisante(Exception):
    """Le nouveau modèle ne mérite pas de remplacer l'ancien."""


def controler_qualite(mesures: dict, seuils: dict, en_service: dict | None = None) -> list[str]:
    """Compare les mesures aux seuils, puis au modèle en service. Renvoie la liste des problèmes (vide si tout va bien)."""
    controles = [
        (mesures["r2"] >= seuils["r2_min"], f"R² de {mesures['r2']:.2f}, minimum {seuils['r2_min']}"),
        (
            mesures["gain_sur_reference_pct"] >= seuils["gain_sur_reference_pct_min"],
            f"erreur réduite de {mesures['gain_sur_reference_pct']:.0f} % par rapport à la référence simple, minimum {seuils['gain_sur_reference_pct_min']} %",
        ),
        (
            mesures["manque_a_gagner_pct"] <= seuils["manque_a_gagner_pct_max"],
            f"manque à gagner de {mesures['manque_a_gagner_pct']:.1f} %, maximum {seuils['manque_a_gagner_pct_max']} %",
        ),
    ]
    if en_service:
        hausse = 100 * (mesures["rmse"] / en_service["rmse"] - 1)
        controles.append(
            (
                hausse <= seuils["hausse_rmse_pct_max"],
                f"erreur en hausse de {hausse:.1f} % par rapport au modèle en service",
            )
        )
    return [message for ok, message in controles if not ok]


def meilleurs_reglages(apprentissage: pd.DataFrame, parametres: dict, essais: int) -> dict:
    """Cherche de nouveaux réglages. Les réglages actuels sont conservés si aucun essai ne fait mieux."""
    actuels = parametres["hyperparametres"]
    resultats = optimiser(apprentissage, essais=essais, graine=parametres["graine"])
    noms = list(FINALISTES["Extra Trees"][1])
    ouvrir_experience("2_optimisation")
    enregistrer_recherche("Extra Trees", resultats, noms)

    if resultats.loc[0, "r2"] <= valider(modele_retenu(parametres), apprentissage)["r2"]:
        journal.info("    Aucun essai ne fait mieux que les réglages actuels : ils sont conservés")
        return actuels
    nouveaux = actuels | resultats.loc[0, noms].to_dict()
    journal.info("    Nouveaux réglages : %s", nouveaux)
    return nouveaux


def executer(essais: int | None = None, dossier: Path = DOSSIER) -> dict:
    parametres = json.loads(PARAMETRES.read_text(encoding="utf-8"))

    journal.info("1/6 Préparation des données")
    df = preparer()
    apprentissage, test = separer(df, parametres["part_test"], parametres["graine"])
    journal.info(
        "    %d lignes, %d pays (dont %d réservés au test)", len(df), df["pays"].nunique(), test["pays"].nunique()
    )

    if essais:
        journal.info("2/6 Optimisation : %d essais", essais)
        parametres["hyperparametres"] = meilleurs_reglages(apprentissage, parametres, essais)
    else:
        journal.info("2/6 Optimisation ignorée : réglages de parametres.json")

    journal.info("3/6 Entraînement")
    modele = modele_retenu(parametres).fit(apprentissage[ENTREES], apprentissage[CIBLE])

    journal.info("4/6 Évaluation sur des pays inconnus du modèle")
    mesures = evaluer(modele, apprentissage, test, fourchettes(modele_retenu(parametres), apprentissage))
    journal.info("    " + ", ".join(f"{nom} = {valeur:.2f}" for nom, valeur in mesures.items()))
    if mesures["couverture_pct"] < 75:
        journal.warning(
            "    La fourchette contient %.0f %% des rendements réels au lieu de 80 %% : elle est trop étroite pour certains pays",
            mesures["couverture_pct"],
        )

    journal.info("5/6 Contrôle qualité")
    fiche_en_service = dossier / "fiche_modele.json"
    en_service = (
        json.loads(fiche_en_service.read_text(encoding="utf-8"))["mesures_test"] if fiche_en_service.exists() else None
    )
    problemes = controler_qualite(mesures, parametres["seuils_qualite"], en_service)

    ouvrir_experience("3_modele_final")
    with mlflow.start_run(
        run_name="Extra Trees - test final",
        description="Modèle noté sur les pays mis de côté, jamais utilisés pour les choix précédents.",
    ):
        enregistrer_mesures(parametres["hyperparametres"], mesures)
        mlflow.set_tag("decision", "refusé : " + " ; ".join(problemes) if problemes else "accepté")
        if problemes:
            raise QualiteInsuffisante(" ; ".join(problemes))
        journal.info("    Seuils atteints")

        journal.info("6/6 Nouvel entraînement sur tous les pays et export")
        modele = modele_retenu(parametres).fit(df[ENTREES], df[CIBLE])
        fiche = creer_fiche(df, parametres, mesures, marges=fourchettes(modele_retenu(parametres), df))
        mlflow.log_dict(fiche, "fiche_modele.json")
        mlflow.sklearn.log_model(
            modele,
            name="modele",
            input_example=df[ENTREES].head(2).astype({nom: float for nom in ENTREES if nom != "culture"}),
            pip_requirements=str(RACINE / "api" / "requirements.txt"),
            skops_trusted_types=["sklearn.tree._tree.Tree"],
        )
    exporter(modele, fiche, dossier)  # en dernier : si une étape précédente échoue, le modèle en service reste intact
    if essais:
        PARAMETRES.write_text(
            json.dumps(parametres, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
        )
    journal.info("Terminé : %s", dossier / "modele_rendement.joblib")
    return fiche


def main() -> int:
    analyseur = argparse.ArgumentParser(
        prog="python -m pipeline", description="Prépare les données, entraîne, évalue et exporte le modèle."
    )
    analyseur.add_argument(
        "--optimiser",
        type=int,
        nargs="?",
        const=40,
        metavar="ESSAIS",
        help="cherche de nouveaux réglages avant l'entraînement (40 essais par défaut)",
    )
    essais = analyseur.parse_args().optimiser

    JOURNAL.parent.mkdir(exist_ok=True)
    logging.basicConfig(
        level=logging.WARNING,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(JOURNAL, encoding="utf-8")],
    )
    journal.setLevel(logging.INFO)
    try:
        executer(essais)
    except Exception:
        journal.exception("ÉCHEC du pipeline : le modèle en service n'a pas été modifié")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
