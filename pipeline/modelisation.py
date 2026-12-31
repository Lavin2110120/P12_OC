"""Étape 2 du pipeline : construire le modèle, l'optimiser et le noter sur des pays qu'il n'a jamais vus.

Le notebook et la commande « python -m pipeline » utilisent ces mêmes fonctions : les résultats présentés
dans le notebook sont donc ceux du modèle réellement mis en service.
"""

import numpy as np
import pandas as pd
from sklearn.base import RegressorMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, RandomizedSearchCV, cross_val_predict, cross_validate
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from pipeline.preparation import PRATIQUES, prix_de_reference

ENTREES = ["culture", "annee", "pluie_mm", "temperature_c", "pesticides_kg_ha", *PRATIQUES]
CIBLE = "rendement_t_ha"
OBSERVATION = ["pays", "annee", "culture"]
PRIX = prix_de_reference()

# Les deux algorithmes finalistes, avec les réglages essayés par la recherche aléatoire
FINALISTES = {
    "Extra Trees": (
        ExtraTreesRegressor(random_state=42),
        {
            "min_samples_leaf": [1, 2, 5, 10, 20, 35, 50, 75, 100, 200, 400],
            "max_features": [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
            "max_depth": [None, 6, 10, 14, 20],
            "bootstrap": [False, True],
        },
    ),
    "Gradient Boosting": (
        HistGradientBoostingRegressor(random_state=42),
        {
            "learning_rate": [0.02, 0.05, 0.1, 0.2],
            "max_iter": [50, 100, 150, 200, 300, 500],
            "max_leaf_nodes": [4, 8, 15, 31],
            "min_samples_leaf": [20, 50, 100, 300, 600],
            "l2_regularization": [0, 1, 10, 100],
            "max_features": [0.3, 0.5, 0.7, 1.0],
        },
    ),
}


# --------------------------------------------------------------------------- modèle
def construire_modele(algorithme: RegressorMixin) -> Pipeline:
    """Préparation des variables et algorithme réunis dans un seul objet, qui accepte donc des valeurs brutes."""
    preparation = ColumnTransformer(
        [
            ("culture", OneHotEncoder(), ["culture"]),
            (
                "pesticides",
                make_pipeline(FunctionTransformer(np.log1p, feature_names_out="one-to-one"), StandardScaler()),
                ["pesticides_kg_ha"],
            ),
            ("nombres", StandardScaler(), ["annee", "pluie_mm", "temperature_c", *PRATIQUES]),
        ]
    )
    return Pipeline([("preparation", preparation), ("modele", algorithme)])


def moyenne_par_culture() -> Pipeline:
    """Référence la plus simple possible : toujours prédire le rendement moyen de la culture."""
    return Pipeline(
        [
            ("preparation", ColumnTransformer([("culture", OneHotEncoder(), ["culture"])])),
            ("modele", LinearRegression()),
        ]
    )


def modele_retenu(parametres: dict) -> Pipeline:
    """Extra Trees avec les réglages enregistrés dans parametres.json."""
    return construire_modele(ExtraTreesRegressor(**parametres["hyperparametres"], random_state=parametres["graine"]))


# --------------------------------------------------------------------------- découpage par pays
def separer(df: pd.DataFrame, part_test: float = 0.2, graine: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Met de côté une partie des pays : ils ne servent qu'au test final."""
    apprentissage, test = next(
        GroupShuffleSplit(1, test_size=part_test, random_state=graine).split(df, groups=df["pays"])
    )
    return df.iloc[apprentissage], df.iloc[test]


def plis(df: pd.DataFrame, repetitions: int = 3, graine: int = 42) -> list:
    """Validation croisée en cinq parts, répétée avec plusieurs tirages : un pays n'est jamais des deux côtés à la fois."""
    return [
        pli
        for i in range(repetitions)
        for pli in GroupKFold(5, shuffle=True, random_state=graine + i).split(df, groups=df["pays"])
    ]


# --------------------------------------------------------------------------- mesures
def par_observation(X: pd.DataFrame, y: pd.Series, prediction: np.ndarray) -> pd.DataFrame:
    """Moyenne des quatre scénarios : on retrouve le rendement FAO réel, que l'on compare à la prédiction."""
    return X[OBSERVATION].assign(reel=np.asarray(y), prevu=prediction).groupby(OBSERVATION, as_index=False).mean()


def recommandations(observations: pd.DataFrame, prix: dict[str, float] = PRIX) -> pd.DataFrame:
    """Pour chaque pays et chaque année : culture conseillée par le modèle, meilleure culture réelle et perte de recette."""
    df = observations.assign(prix=observations["culture"].map(prix))
    df["recette"], df["recette_prevue"] = df["reel"] * df["prix"], df["prevu"] * df["prix"]
    groupes = df.groupby(["pays", "annee"])
    conseil, ideal = df.loc[groupes["recette_prevue"].idxmax()], df.loc[groupes["recette"].idxmax()]
    bilan = conseil[["pays", "annee"]].assign(
        conseillee=conseil["culture"].values,
        meilleure=ideal["culture"].values,
        recette=conseil["recette"].values,
        recette_max=ideal["recette"].values,
        choix_possibles=groupes.size().values,
    )
    bilan["manque_a_gagner_pct"] = 100 * (1 - bilan["recette"] / bilan["recette_max"])
    return bilan[bilan["choix_possibles"] >= 2].reset_index(drop=True)  # recommander n'a de sens qu'avec un choix


def noter(modele: Pipeline, X: pd.DataFrame, y: pd.Series) -> dict[str, float]:
    """Erreurs de prédiction, puis qualité de la recommandation."""
    prediction = modele.predict(X)
    observations = par_observation(X, y, prediction)
    conseils = recommandations(observations)
    return {
        "rmse": root_mean_squared_error(y, prediction),
        "mae": mean_absolute_error(y, prediction),
        "r2": r2_score(y, prediction),
        "r2_rendements_reels": r2_score(observations["reel"], observations["prevu"]),
        "manque_a_gagner_pct": conseils["manque_a_gagner_pct"].mean(),
        "bonne_culture_pct": 100 * (conseils["conseillee"] == conseils["meilleure"]).mean(),
    }


def valider(modele: Pipeline, df: pd.DataFrame) -> dict[str, float]:
    """Notes moyennes en validation croisée, écart-type du R² entre les parts et R² sur les données d'apprentissage."""
    notes = cross_validate(
        modele,
        df.drop(columns=CIBLE),
        df[CIBLE],
        cv=plis(df),
        scoring=noter,
        return_train_score=True,
        error_score="raise",
        n_jobs=-1,
    )
    resultat = {
        nom.removeprefix("test_"): float(valeurs.mean()) for nom, valeurs in notes.items() if nom.startswith("test_")
    }
    return {
        **resultat,
        "r2_ecart_type": float(notes["test_r2"].std()),
        "r2_apprentissage": float(notes["train_r2"].mean()),
    }


def evaluer(
    modele: Pipeline, apprentissage: pd.DataFrame, test: pd.DataFrame, marges: dict[str, tuple[float, float]]
) -> dict[str, float]:
    """Note finale sur les pays mis de côté, comparée à celle de la référence simple sur ces mêmes pays."""
    X, y = test.drop(columns=CIBLE), test[CIBLE]
    mesures = noter(modele, X, y)
    reference = noter(moyenne_par_culture().fit(apprentissage[ENTREES], apprentissage[CIBLE]), X, y)
    mesures["gain_sur_reference_pct"] = 100 * (1 - mesures["rmse"] / reference["rmse"])
    mesures["couverture_pct"] = couverture(modele, test, marges)
    return {nom: float(valeur) for nom, valeur in mesures.items()}


# --------------------------------------------------------------------------- optimisation
def optimiser(df: pd.DataFrame, finaliste: str = "Extra Trees", essais: int = 40, graine: int = 42) -> pd.DataFrame:
    """Recherche aléatoire des réglages. Renvoie un essai par ligne, du meilleur R² au moins bon."""
    algorithme, espace = FINALISTES[finaliste]
    recherche = RandomizedSearchCV(
        construire_modele(algorithme),
        {f"modele__{nom}": valeurs for nom, valeurs in espace.items()},
        n_iter=essais,
        scoring=noter,
        refit=False,
        cv=plis(df),
        random_state=graine,
        return_train_score=True,
        error_score="raise",
        n_jobs=-1,
    ).fit(df.drop(columns=CIBLE), df[CIBLE])
    resultats = pd.DataFrame(recherche.cv_results_)
    reglages = pd.DataFrame(resultats["params"].tolist(), dtype=object).rename(
        columns=lambda nom: nom.removeprefix("modele__")
    )
    notes = resultats.filter(like="mean_test_").rename(columns=lambda nom: nom.removeprefix("mean_test_"))
    notes["r2_ecart_type"], notes["r2_apprentissage"] = resultats["std_test_r2"], resultats["mean_train_r2"]
    return pd.concat([reglages, notes], axis=1).sort_values("r2", ascending=False).reset_index(drop=True)


# --------------------------------------------------------------------------- marge d'erreur
def fourchettes(modele: Pipeline, df: pd.DataFrame) -> dict[str, tuple[float, float]]:
    """Marge d'erreur par culture : entre quels multiples de la prévision se trouvent 80 % des rendements réels ?"""
    prevu = cross_val_predict(modele, df[ENTREES], df[CIBLE], cv=plis(df, repetitions=1), n_jobs=-1)
    quantiles = (df[CIBLE] / prevu).groupby(df["culture"]).quantile([0.1, 0.9]).unstack()
    return {culture: (round(bas, 3), round(haut, 3)) for culture, bas, haut in quantiles.itertuples()}


def couverture(modele: Pipeline, df: pd.DataFrame, marges: dict[str, tuple[float, float]]) -> float:
    """Part des rendements réels effectivement tombés dans la fourchette annoncée, en % (objectif : 80)."""
    rapport = df[CIBLE] / modele.predict(df[ENTREES])
    bornes = pd.DataFrame(marges, index=["bas", "haut"]).T.reindex(df["culture"])
    return float(100 * rapport.between(bornes["bas"].values, bornes["haut"].values).mean())
