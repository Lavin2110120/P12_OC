"""Télécharge les trois données externes du projet et les enregistre dans pipeline/references/.

À lancer seulement pour les mettre à jour (environ 1 minute) : python -m pipeline.telecharger_references

- surfaces_cultivees.csv  Banque mondiale : convertir les pesticides d'un pays (tonnes) en kilos par hectare
- prix_producteurs.csv    FAO : prix payés aux agriculteurs, pour estimer la recette par hectare
- surfaces_recoltees.csv  FAO : surface de chaque culture, pour savoir si elle est vraiment pratiquée sous un climat donné
"""

import io
import zipfile

import pandas as pd
import requests

from pipeline.pays import harmoniser
from pipeline.preparation import JEU_2, REFERENCES

URL_BANQUE_MONDIALE = "https://api.worldbank.org/v2/country/all/indicator/{}?date=1990:2013&format=json&per_page=20000"
URL_FAO = "https://bulks-faostat.fao.org/production/{}_E_All_Data_(Normalized).zip"
CULTURES_FAO = {"Maize (corn)": "Maize", "Rice": "Rice", "Soya beans": "Soybean", "Wheat": "Wheat"}


def pays_du_projet() -> set[str]:
    """Pays suivis par le projet ; écarte aussi les regroupements comme « Monde » ou « Zone euro »."""
    return set(harmoniser(pd.read_csv(JEU_2 / "pesticides.csv")["Area"]))


def indicateur(code: str, nom: str) -> pd.DataFrame:
    reponse = requests.get(URL_BANQUE_MONDIALE.format(code), timeout=120)
    reponse.raise_for_status()
    return pd.DataFrame(
        [{"pays": x["country"]["value"], "annee": int(x["date"]), nom: x["value"]} for x in reponse.json()[1]]
    )


def fichier_fao(nom: str, colonnes: list[str]) -> pd.DataFrame:
    reponse = requests.get(URL_FAO.format(nom), timeout=300)
    reponse.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(reponse.content)) as archive:
        csv = next(f for f in archive.namelist() if f.endswith("(Normalized).csv"))
        df = pd.read_csv(
            archive.open(csv), usecols=["Area", "Item", "Element", "Year", "Value", *colonnes], low_memory=False
        )
    df = df[df["Item"].isin(CULTURES_FAO)]
    return df.assign(culture=df["Item"].map(CULTURES_FAO)).rename(columns={"Year": "annee"})


def surfaces_cultivees() -> pd.DataFrame:
    """Terres arables et cultures permanentes de chaque pays, en hectares."""
    cles = ["pays", "annee"]
    df = (
        indicateur("AG.LND.ARBL.HA", "arable_ha")
        .merge(indicateur("AG.LND.CROP.ZS", "permanent_pct"), on=cles)
        .merge(indicateur("AG.LND.TOTL.K2", "pays_km2"), on=cles)
    )
    df["pays"] = harmoniser(df["pays"])
    df["surface_cultivee_ha"] = (df["arable_ha"] + df["permanent_pct"].fillna(0) / 100 * df["pays_km2"] * 100).round(0)
    return df.loc[df["pays"].isin(pays_du_projet()), [*cles, "surface_cultivee_ha"]].sort_values(cles)


def prix_producteurs() -> pd.DataFrame:
    """Prix mondial de chaque culture, en dollars par tonne. La médiane entre pays limite le poids des prix extrêmes."""
    prix = fichier_fao("Prices", ["Months"])
    prix = prix[
        (prix["Element"] == "Producer Price (USD/tonne)")
        & (prix["Months"] == "Annual value")
        & prix["annee"].between(2015, 2024)
    ]
    return prix.groupby(["culture", "annee"])["Value"].agg(prix_usd_t="median", nb_pays="size").round(1).reset_index()


def surfaces_recoltees() -> pd.DataFrame:
    """Surface moyenne de chaque culture par pays entre 2009 et 2013, en hectares."""
    df = fichier_fao("Production_Crops_Livestock", [])
    df = df[(df["Element"] == "Area harvested") & df["annee"].between(2009, 2013) & (df["Area"] != "China")]
    surfaces = df.assign(pays=harmoniser(df["Area"])).groupby(["pays", "culture"])["Value"].mean().round(0)
    surfaces = surfaces.unstack().fillna(0).stack().rename("surface_ha").reset_index()
    return surfaces[surfaces["pays"].isin(pays_du_projet())]


if __name__ == "__main__":
    for fichier, telecharger in {
        "surfaces_cultivees": surfaces_cultivees,
        "prix_producteurs": prix_producteurs,
        "surfaces_recoltees": surfaces_recoltees,
    }.items():
        table = telecharger()
        table.to_csv(REFERENCES / f"{fichier}.csv", index=False, encoding="utf-8", lineterminator="\n")
        print(f"{fichier}.csv : {len(table)} lignes")
