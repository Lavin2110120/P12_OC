"""Tests de la préparation des données, sur de petits jeux fabriqués : ils ne demandent pas les données brutes."""

import numpy as np
import pandas as pd
import pytest

from pipeline import preparation
from pipeline.pays import harmoniser


@pytest.fixture
def parcelles() -> pd.DataFrame:
    """Jeu 1 miniature : l'engrais rapporte 2 t/ha et l'irrigation 1 t/ha, quelle que soit la culture."""
    hasard = np.random.default_rng(0)
    n = 4000
    df = pd.DataFrame(
        {
            "culture": hasard.choice(list(preparation.CULTURES.values()), n),
            "pluie_mm": hasard.uniform(100, 1000, n),
            "temperature_c": hasard.uniform(15, 40, n),
            "fertilisation": hasard.random(n) < 0.5,
            "irrigation": hasard.random(n) < 0.5,
        }
    )
    return df.assign(rendement_t_ha=3 + 2 * df["fertilisation"] + df["irrigation"])


@pytest.fixture
def rendements() -> pd.DataFrame:
    """Jeu 2 miniature : 12 pays, 2 années, 4 cultures."""
    lignes = [
        {
            "pays": f"Pays {p}",
            "annee": annee,
            "culture": culture,
            "rendement_t_ha": 1.0 + p / 4 + i,
            "pesticides_kg_ha": p / 2,
            "pluie_mm": 200.0 + 100 * p,
            "temperature_c": 5.0 + 2 * p,
        }
        for p in range(12)
        for annee in (2012, 2013)
        for i, culture in enumerate(preparation.CULTURES.values())
    ]
    return pd.DataFrame(lignes)


def test_harmonisation_des_noms_de_pays():
    noms = pd.Series(["Viet Nam", " Russian Federation ", "Türkiye", "France"])
    assert harmoniser(noms).tolist() == ["Vietnam", "Russia", "Turkey", "France"]


def test_indices_de_pratiques(parcelles):
    indices = preparation.indices_de_pratiques(parcelles)
    assert len(indices) == 4 * 3 * 3 * 4  # cultures × pluie × température × pratiques
    assert np.allclose(indices.groupby(preparation.CLIMAT, observed=True)["indice"].mean(), 1)
    # Rendements moyens attendus : 3, 4, 5 et 6 t/ha, soit une moyenne de 4,5
    moyennes = indices.groupby(["fertilisation", "irrigation"])["indice"].mean()
    assert moyennes.tolist() == pytest.approx([3 / 4.5, 4 / 4.5, 5 / 4.5, 6 / 4.5])


def test_la_fusion_conserve_les_rendements_reels(parcelles, rendements):
    fusion = preparation.fusionner(preparation.indices_de_pratiques(parcelles), rendements)
    assert len(fusion) == 4 * len(rendements)
    cles = ["pays", "annee", "culture"]
    moyenne_des_scenarios = fusion.groupby(cles)["rendement_t_ha"].mean()
    assert np.allclose(
        moyenne_des_scenarios,
        rendements.set_index(cles)["rendement_t_ha"].reindex(moyenne_des_scenarios.index),
        atol=1e-3,
    )
    preparation.controler(fusion)  # ne lève pas d'erreur


@pytest.mark.parametrize(
    "abimer, message",
    [
        (lambda df: df.assign(pluie_mm=np.nan), "valeur manquante"),
        (lambda df: pd.concat([df, df.head(1)]), "doublon"),
        (lambda df: df[df["culture"] != "Rice"], "quatre cultures"),
        (lambda df: df.assign(rendement_t_ha=-1.0), "rendements"),
        (lambda df: df.iloc[1:], "quatre scénarios"),
        (lambda df: df.drop(columns="pays"), "colonnes"),
    ],
)
def test_les_controles_arretent_le_pipeline(parcelles, rendements, abimer, message):
    fusion = preparation.fusionner(preparation.indices_de_pratiques(parcelles), rendements)
    with pytest.raises((ValueError, KeyError), match=message if message != "colonnes" else None):
        preparation.controler(abimer(fusion))


def test_donnees_brutes_absentes(monkeypatch, tmp_path):
    monkeypatch.setattr(preparation, "JEU_1", preparation.RACINE / "fichier_absent.csv")
    with pytest.raises(FileNotFoundError, match="fichier_absent"):
        preparation.preparer(sortie=tmp_path / "sortie.csv")
    assert not (tmp_path / "sortie.csv").exists()


def test_prix_de_reference():
    prix = preparation.prix_de_reference()
    assert set(prix) == set(preparation.CULTURES.values())
    assert all(100 < valeur < 1500 for valeur in prix.values())
