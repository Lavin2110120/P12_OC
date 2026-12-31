"""Suivi des expériences avec MLflow. Tout est enregistré dans mlflow.db, à la racine du projet.

Pour consulter les résultats : mlflow ui --backend-store-uri sqlite:///mlflow.db, puis http://localhost:5000
"""

import logging
import os

import pandas as pd

from pipeline.preparation import RACINE

os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")  # aucune donnée d'usage envoyée à l'extérieur
import mlflow  # noqa: E402  (après le réglage ci-dessus, lu au chargement de MLflow)

logging.getLogger("mlflow").setLevel(logging.WARNING)  # masque les messages techniques sans intérêt ici

EXPERIENCES = {
    "1_comparaison_modeles": "Quel algorithme prédit le mieux le rendement dans un pays inconnu ? Validation croisée par pays : 5 parts, 3 tirages, graine 42.",
    "2_optimisation": "Recherche aléatoire des meilleurs réglages pour les deux finalistes. Même validation croisée par pays, graine 42.",
    "3_modele_final": "Modèle retenu, noté sur les 23 pays mis de côté depuis le début et jamais utilisés pour les choix.",
}


def ouvrir_experience(nom: str) -> None:
    """Sélectionne l'expérience MLflow, et la crée si besoin."""
    mlflow.set_tracking_uri(f"sqlite:///{(RACINE / 'mlflow.db').as_posix()}")
    if mlflow.get_experiment_by_name(nom) is None:
        mlflow.create_experiment(
            nom, artifact_location=(RACINE / "mlartifacts").as_uri(), tags={"mlflow.note.content": EXPERIENCES[nom]}
        )
    mlflow.set_experiment(nom)


def enregistrer_mesures(reglages: dict, mesures: dict) -> None:
    """Note réglages et mesures dans l'essai en cours. Quatre décimales suffisent et restent lisibles dans l'interface."""
    mlflow.log_params(reglages)
    mlflow.log_metrics({nom: round(float(valeur), 4) for nom, valeur in mesures.items()})


def enregistrer_essai(nom: str, reglages: dict, mesures: dict, note: str = "", imbrique: bool = False) -> None:
    """Un essai = ses réglages, ses mesures et une phrase qui explique à quoi il sert."""
    with mlflow.start_run(run_name=nom, nested=imbrique, description=note):
        enregistrer_mesures(reglages, mesures)


def enregistrer_recherche(nom: str, resultats: pd.DataFrame, reglages: list[str]) -> None:
    """Une recherche de réglages : un essai parent, qui porte le meilleur résultat, et un essai imbriqué par combinaison."""
    mesures = [colonne for colonne in resultats if colonne not in reglages]
    note = f"{len(resultats)} combinaisons de réglages tirées au hasard. Valeurs affichées : celles du meilleur essai."
    with mlflow.start_run(run_name=f"Recherche {nom}", description=note):
        enregistrer_mesures(resultats.loc[0, reglages].to_dict(), resultats.loc[0, mesures].to_dict())
        for rang, essai in resultats.iterrows():
            enregistrer_essai(
                f"{nom} n° {rang + 1:02d}", essai[reglages].to_dict(), essai[mesures].to_dict(), imbrique=True
            )
