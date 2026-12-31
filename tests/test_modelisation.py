"""Tests de la modélisation : pas de fuite entre pays, mesures justes, contrôle qualité qui bloque vraiment."""

import json

import numpy as np
import pandas as pd
import pytest

from pipeline import __main__ as pipeline
from pipeline import modelisation as m


@pytest.fixture
def donnees() -> pd.DataFrame:
    """Petit jeu où le rendement dépend de la culture et de l'engrais."""
    hasard = np.random.default_rng(0)
    base = {"Maize": 4.0, "Rice": 5.0, "Soybean": 2.0, "Wheat": 3.0}
    lignes = [
        {
            "pays": f"Pays {p}",
            "annee": annee,
            "culture": culture,
            "pluie_mm": 300.0 + 50 * p,
            "temperature_c": 5.0 + p,
            "pesticides_kg_ha": p / 5,
            "fertilisation": f,
            "irrigation": i,
            "rendement_t_ha": rendement + f + 0.5 * i + hasard.normal(0, 0.1),
        }
        for p in range(20)
        for annee in (2012, 2013)
        for culture, rendement in base.items()
        for f in (0, 1)
        for i in (0, 1)
    ]
    return pd.DataFrame(lignes)


def test_aucun_pays_des_deux_cotes(donnees):
    apprentissage, test = m.separer(donnees)
    assert not set(apprentissage["pays"]) & set(test["pays"])
    assert test["pays"].nunique() == 4  # 20 % de 20 pays
    for entrainement, validation in m.plis(donnees):
        assert not set(donnees.iloc[entrainement]["pays"]) & set(donnees.iloc[validation]["pays"])


def test_manque_a_gagner_calcule_a_la_main():
    observations = pd.DataFrame(
        {
            "pays": "A",
            "annee": 2013,
            "culture": ["Maize", "Rice", "Wheat"],
            "reel": [4.0, 3.0, 5.0],
            "prevu": [5.0, 3.0, 4.0],
        }
    )
    bilan = m.recommandations(observations, prix={"Maize": 100, "Rice": 200, "Wheat": 100}).iloc[0]
    # Recettes prévues : 500, 600, 400 -> riz conseillé. Recettes réelles : 400, 600, 500 -> le riz était bien le meilleur
    assert (bilan["conseillee"], bilan["meilleure"], bilan["manque_a_gagner_pct"]) == ("Rice", "Rice", 0)
    bilan = m.recommandations(observations, prix={"Maize": 100, "Rice": 100, "Wheat": 100}).iloc[0]
    # Maïs conseillé (500 prévus) : 400 obtenus, contre 500 avec le blé, soit 20 % de perte
    assert (bilan["conseillee"], bilan["meilleure"]) == ("Maize", "Wheat")
    assert bilan["manque_a_gagner_pct"] == pytest.approx(20)


def test_pas_de_recommandation_evaluee_sans_choix():
    seule = pd.DataFrame({"pays": "A", "annee": 2013, "culture": ["Maize"], "reel": [4.0], "prevu": [5.0]})
    assert m.recommandations(seule).empty


def test_un_modele_parfait_obtient_des_notes_parfaites(donnees):
    class Parfait:
        def predict(self, X):
            return donnees.loc[X.index, "rendement_t_ha"].to_numpy()

    notes = m.noter(Parfait(), donnees.drop(columns="rendement_t_ha"), donnees["rendement_t_ha"])
    assert notes["rmse"] == 0 and notes["r2"] == 1
    assert notes["manque_a_gagner_pct"] == pytest.approx(0) and notes["bonne_culture_pct"] == 100


def test_l_entrainement_bat_la_reference_et_reste_reproductible(donnees):
    parametres = {"graine": 42, "hyperparametres": {"n_estimators": 20, "min_samples_leaf": 5}}
    apprentissage, test = m.separer(donnees)
    X, y = apprentissage[m.ENTREES], apprentissage[m.CIBLE]
    premier, second = (m.modele_retenu(parametres).fit(X, y) for _ in range(2))
    assert np.array_equal(premier.predict(test[m.ENTREES]), second.predict(test[m.ENTREES]))
    mesures = m.evaluer(premier, apprentissage, test, m.fourchettes(m.modele_retenu(parametres), apprentissage))
    assert mesures["gain_sur_reference_pct"] > 0
    assert 0 <= mesures["couverture_pct"] <= 100


@pytest.mark.parametrize(("r2_actuel", "feuille_retenue"), [(0.7, 5), (0.5, 20)])
def test_de_nouveaux_reglages_ne_sont_adoptes_que_s_ils_font_mieux(r2_actuel, feuille_retenue, monkeypatch, tmp_path):
    parametres = {"graine": 42, "hyperparametres": {"n_estimators": 200, "min_samples_leaf": 5}}
    essai = {"min_samples_leaf": 20, "max_features": 1.0, "max_depth": None, "bootstrap": True, "r2": 0.6}
    monkeypatch.setattr(pipeline, "optimiser", lambda *a, **k: pd.DataFrame([essai], dtype=object))
    monkeypatch.setattr(pipeline, "valider", lambda *a, **k: {"r2": r2_actuel})
    monkeypatch.setattr("pipeline.suivi.RACINE", tmp_path)

    retenus = pipeline.meilleurs_reglages(None, parametres, essais=1)
    assert (retenus["n_estimators"], retenus["min_samples_leaf"]) == (200, feuille_retenue)
    json.dumps(retenus)  # doit pouvoir être enregistré dans parametres.json
    essais_suivis = pipeline.mlflow.search_runs(experiment_names=["2_optimisation"])
    assert set(essais_suivis["tags.mlflow.runName"]) == {"Recherche Extra Trees", "Extra Trees n° 01"}


# --------------------------------------------------------------------------- contrôle qualité
SEUILS = {"r2_min": 0.4, "gain_sur_reference_pct_min": 15, "manque_a_gagner_pct_max": 10, "hausse_rmse_pct_max": 5}
BONNES_MESURES = {"r2": 0.6, "rmse": 1.5, "gain_sur_reference_pct": 30, "manque_a_gagner_pct": 5}


def test_un_bon_modele_est_accepte():
    assert pipeline.controler_qualite(BONNES_MESURES, SEUILS) == []
    assert pipeline.controler_qualite(BONNES_MESURES, SEUILS, en_service={"rmse": 1.5}) == []


@pytest.mark.parametrize(
    "defaut", [{"r2": 0.1}, {"gain_sur_reference_pct": 2}, {"manque_a_gagner_pct": 25}, {"r2": float("nan")}]
)
def test_un_mauvais_modele_est_refuse(defaut):
    assert len(pipeline.controler_qualite(BONNES_MESURES | defaut, SEUILS)) == 1


def test_un_modele_moins_bon_que_celui_en_service_est_refuse():
    assert "en hausse" in pipeline.controler_qualite(BONNES_MESURES, SEUILS, en_service={"rmse": 1.2})[0]


def test_en_cas_d_echec_le_modele_en_service_n_est_pas_touche(donnees, monkeypatch, tmp_path):
    """Seuil impossible à atteindre : le pipeline doit s'arrêter en erreur, sans rien écrire."""
    parametres = {
        "graine": 42,
        "part_test": 0.2,
        "hyperparametres": {"n_estimators": 5, "min_samples_leaf": 5},
        "seuils_qualite": SEUILS | {"r2_min": 1.1},
    }
    (tmp_path / "parametres.json").write_text(json.dumps(parametres), encoding="utf-8")
    (tmp_path / "modele").mkdir()
    (tmp_path / "modele" / "modele_rendement.joblib").write_text("modèle en service", encoding="utf-8")
    monkeypatch.setattr(pipeline, "PARAMETRES", tmp_path / "parametres.json")
    monkeypatch.setattr(pipeline, "preparer", lambda: donnees)
    monkeypatch.setattr("pipeline.suivi.RACINE", tmp_path)

    with pytest.raises(pipeline.QualiteInsuffisante, match="R²"):
        pipeline.executer(dossier=tmp_path / "modele")
    assert (tmp_path / "modele" / "modele_rendement.joblib").read_text(encoding="utf-8") == "modèle en service"
    assert not (tmp_path / "modele" / "fiche_modele.json").exists()
