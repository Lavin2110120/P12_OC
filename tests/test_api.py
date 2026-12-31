"""Tests des fonctions critiques de l'API : bonnes réponses, tri du classement, saisies refusées, qualité du conseil."""

import pytest
from fastapi.testclient import TestClient

from api import conseil
from api.main import FICHE, app

client = TestClient(app)
PARCELLE = {"pluie_mm": 867, "temperature_c": 11.4, "pesticides_kg_ha": 3.5, "fertilisation": True, "irrigation": False}


def recommander(**changements) -> dict:
    reponse = client.post("/recommend", json=PARCELLE | changements)
    assert reponse.status_code == 200, reponse.text
    return reponse.json()


# --------------------------------------------------------------------------- disponibilité
def test_sante():
    reponse = client.get("/health")
    assert reponse.status_code == 200
    assert reponse.json()["statut"] == "ok"


def test_referentiel_complet_pour_construire_l_application():
    referentiel = client.get("/referentiel").json()
    assert set(referentiel["cultures"]) == {"Maize", "Rice", "Soybean", "Wheat"}
    assert set(referentiel["domaine"]) == {"pluie_mm", "temperature_c", "pesticides_kg_ha"}
    assert "France" in referentiel["pays"]


# --------------------------------------------------------------------------- /predict
@pytest.mark.parametrize("culture", ["Maize", "Rice", "Soybean", "Wheat"])
def test_prediction_plausible(culture):
    reponse = client.post("/predict", json=PARCELLE | {"culture": culture})
    assert reponse.status_code == 200
    estimation = reponse.json()
    bas, haut = estimation["fourchette_t_ha"]
    assert 0 < bas < estimation["rendement_t_ha"] < haut < 25
    assert estimation["recette_usd_ha"] == pytest.approx(
        estimation["rendement_t_ha"] * estimation["prix_usd_t"], rel=0.01
    )


def test_engrais_et_irrigation_augmentent_le_rendement():
    def rendement(**pratiques):
        return client.post("/predict", json=PARCELLE | {"culture": "Maize"} | pratiques).json()["rendement_t_ha"]

    sans_rien = rendement(fertilisation=False, irrigation=False)
    assert rendement(fertilisation=True, irrigation=False) > sans_rien
    assert rendement(fertilisation=False, irrigation=True) > sans_rien


# --------------------------------------------------------------------------- saisies refusées
@pytest.mark.parametrize(
    "erreur",
    [
        {"pluie_mm": -5},
        {"pluie_mm": 99_999},
        {"temperature_c": 80},
        {"temperature_c": "chaud"},
        {"pesticides_kg_ha": -1},
        {"fertilisation": None},
        {"champ_inconnu": 1},
        {"prix_usd_t": {"Maize": -10}},
        {"prix_usd_t": {"Banane": 100}},
    ],
)
def test_saisie_impossible_refusee(erreur):
    assert client.post("/recommend", json=PARCELLE | erreur).status_code == 422


def test_champ_manquant_refuse():
    incomplete = {champ: valeur for champ, valeur in PARCELLE.items() if champ != "pluie_mm"}
    assert client.post("/recommend", json=incomplete).status_code == 422


def test_culture_inconnue_refusee():
    assert client.post("/predict", json=PARCELLE | {"culture": "Banane"}).status_code == 422


# --------------------------------------------------------------------------- /recommend
def test_classement_de_toutes_les_cultures_par_rendement_decroissant():
    classement = recommander()["classement"]
    rendements = [e["rendement_t_ha"] for e in classement]
    assert len(classement) == len(FICHE["cultures"])
    assert rendements == sorted(rendements, reverse=True)


def test_predict_et_recommend_donnent_le_meme_rendement():
    for estimation in recommander()["classement"]:
        seule = client.post("/predict", json=PARCELLE | {"culture": estimation["culture"]}).json()
        assert seule["rendement_t_ha"] == estimation["rendement_t_ha"]


def test_le_prix_change_le_conseil_mais_pas_le_rendement():
    habituel, ble_cher = recommander(), recommander(prix_usd_t={"Wheat": 5000})
    assert ble_cher["conseil"]["culture"] == "Wheat" != habituel["conseil"]["culture"]
    assert [e["rendement_t_ha"] for e in ble_cher["classement"]] == [
        e["rendement_t_ha"] for e in habituel["classement"]
    ]


def test_pas_de_riz_conseille_en_france_sans_irrigation():
    reponse = recommander()
    assert reponse["conseil"]["culture"] == "Maize"
    assert any("riz" in message for message in reponse["avertissements"])


def test_aucun_conseil_si_l_eau_manque_pour_toutes_les_cultures():
    reponse = recommander(pluie_mm=200)
    assert reponse["conseil"]["culture"] is None
    assert "irrigation" in reponse["conseil"]["explication"]
    assert len(reponse["classement"]) == 4  # le classement reste affiché


def test_aucun_conseil_si_le_climat_est_trop_rare():
    reponse = recommander(temperature_c=0, pluie_mm=2000, irrigation=True)
    assert reponse["conseil"]["culture"] is None
    assert "climat comparable" in reponse["conseil"]["explication"]
    assert len(reponse["classement"]) == 4


def test_avertissement_hors_des_valeurs_connues():
    assert any("Température" in message for message in recommander(temperature_c=40)["avertissements"])
    assert recommander(irrigation=True)["avertissements"] == []


# --------------------------------------------------------------------------- règles de conseil
def estimation(culture, recette, pratique="courante", eau=True):
    return {"culture": culture, "recette_usd_ha": recette, "pratique": pratique, "eau_suffisante": eau}


def test_choisir_prefere_une_culture_courante_a_une_culture_rare_plus_rentable():
    assert (
        conseil.choisir([estimation("Rice", 3000, "rare"), estimation("Maize", 2000), estimation("Wheat", 1500)])[
            "culture"
        ]
        == "Maize"
    )


def test_choisir_ecarte_les_cultures_qui_manquent_d_eau():
    assert conseil.choisir([estimation("Rice", 3000, eau=False), estimation("Wheat", 1500)])["culture"] == "Wheat"
    assert conseil.choisir([estimation("Rice", 3000, eau=False)]) is None


@pytest.mark.parametrize("pratique", ["rare", "inconnue"])
def test_choisir_ne_conseille_jamais_une_culture_absente_des_climats_comparables(pratique):
    assert conseil.choisir([estimation("Rice", 3000, pratique)]) is None
    seule_arrosee = [estimation("Rice", 3000, eau=False), estimation("Wheat", 1500, "rare")]
    assert "Une irrigation" in conseil.expliquer(None, seule_arrosee, nb_comparables=10)


def test_pratique_locale():
    pays = {f"pays {i}": {"cultures": ["Maize"] if i < 6 else ["Wheat"]} for i in range(10)}
    assert conseil.pratique_locale("Maize", pays, list(pays)) == ("courante", 6)
    assert conseil.pratique_locale("Wheat", pays, list(pays)) == ("possible", 4)
    assert conseil.pratique_locale("Rice", pays, list(pays)) == ("rare", 0)
    assert conseil.pratique_locale("Maize", pays, ["pays 1", "pays 2"]) == ("inconnue", 2)
