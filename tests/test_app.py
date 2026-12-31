"""Tests de l'application : elle est pilotée comme par un utilisateur, et ses appels sont dirigés vers la vraie API."""

import pytest
import requests
import streamlit
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from api.main import app as api
from pipeline.preparation import RACINE

APPLICATION = str(RACINE / "app" / "app.py")


@pytest.fixture(autouse=True)
def cache_vide():
    """Chaque test repart de zéro : l'application garde sinon en mémoire les réponses du test précédent."""
    streamlit.cache_data.clear()


@pytest.fixture
def page(monkeypatch):
    """Ouvre l'application, reliée directement à l'API sans passer par le réseau."""
    client = TestClient(api)

    def requete(methode, url, timeout=None, **options):
        reponse = client.request(methode, url.removeprefix("http://localhost:8000"), **options)
        reponse.ok = reponse.is_success  # nom utilisé par la bibliothèque requests
        return reponse

    monkeypatch.setattr(requests, "request", requete)
    return AppTest.from_file(APPLICATION, default_timeout=30).run()


def test_la_page_s_ouvre(page):
    assert not page.exception
    assert page.radio[0].options == ["Prédiction", "Recommandation"]
    assert page.selectbox("pays").value == "France"


def test_prediction(page):
    page.button[0].click().run()
    assert not page.exception
    assert page.metric[0].value.endswith("t/ha")
    assert page.metric[1].value.endswith("USD/ha")


def test_recommandation(page):
    page.radio[0].set_value("Recommandation").run()
    page.button[0].click().run()
    assert not page.exception
    assert "maïs" in page.success[0].value
    assert len(page.dataframe[0].value) == 4


def test_choisir_un_pays_remplit_les_curseurs(page):
    pluie_france = page.slider("pluie_mm").value
    page.selectbox("pays").set_value("Brésil").run()
    assert page.slider("pluie_mm").value > pluie_france


def test_aucun_conseil_en_climat_tres_sec_sans_irrigation(page):
    page.radio[0].set_value("Recommandation").run()
    page.slider("pluie_mm").set_value(200)
    page.button[0].click().run()
    assert not page.exception and not page.success
    assert "Pas de conseil possible" in page.warning[0].value


def test_message_clair_si_l_api_est_arretee(monkeypatch):
    def panne(*args, **options):
        raise requests.ConnectionError

    monkeypatch.setattr(requests, "request", panne)
    page = AppTest.from_file(APPLICATION, default_timeout=30).run()
    assert not page.exception
    assert "ne répond pas" in page.error[0].value
