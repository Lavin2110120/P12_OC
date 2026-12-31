# Projet 12 : recommandation de cultures

[![CI/CD](https://github.com/Lavin2110120/P12_OC/actions/workflows/ci-cd.yml/badge.svg)](https://github.com/Lavin2110120/P12_OC/actions/workflows/ci-cd.yml)

Projet du parcours Data Scientist d'OpenClassrooms, pour l'entreprise fictive Agritech Answers.

**Auteur :** Vincent Girardin

## Objectif

Aider un agriculteur à choisir sa culture à partir des conditions de sa parcelle :

- **Prédire** le rendement d'une culture donnée.
- **Recommander** la culture la plus rentable, en comparant les rendements prédits et les prix de vente.

Quatre cultures sont couvertes : maïs, riz, soja et blé.

## Données

| Jeu | Contenu | Emplacement |
| --- | --- | --- |
| Agriculture Crop Yield | Effet de l'engrais et de l'irrigation sur le rendement | `Agriculture Crop Yield/` |
| Crop Yield Prediction Dataset | Rendements par pays et par an, pluie, température, pesticides | `Crop Yield Prediction Dataset/` |

Les fichiers de `pipeline/references/` complètent ces jeux : surfaces cultivées, surfaces de chaque culture, prix aux producteurs, noms de pays.

Si les deux premiers dossiers manquent, les copier à la racine du projet depuis le fichier zip fourni avec l'énoncé.

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Lancer le pipeline

```bash
python -m pipeline               # prépare les données, entraîne, évalue et exporte le modèle
python -m pipeline --optimiser   # cherche d'abord de meilleurs réglages
```

Le modèle est noté sur des pays qu'il n'a jamais vus. Il ne remplace celui en service que s'il atteint les seuils de qualité de `pipeline/parametres.json`.

## Lancer l'outil

Dans deux terminaux, à la racine du projet :

```bash
uvicorn api.main:app             # l'API ; documentation interactive sur http://localhost:8000/docs
streamlit run app/app.py         # l'application, qui s'ouvre dans le navigateur
```

| Adresse de l'API | Question | Réponse |
| --- | --- | --- |
| `POST /predict` | Une culture et les conditions de la parcelle | Rendement prévu, fourchette, recette |
| `POST /recommend` | Les conditions de la parcelle seulement | Toutes les cultures, classées par rendement, et la culture conseillée |

## Vérifier

```bash
pytest                                                    # tests automatiques
mlflow ui --backend-store-uri sqlite:///mlflow.db         # suivi des expériences, sur http://localhost:5000
```

À chaque envoi sur GitHub, un pipeline CI/CD relance les tests et l'entraînement, construit l'image Docker de l'API et met l'outil en production si tout a réussi : voir [docs/ci_cd.md](docs/ci_cd.md).

## Organisation

- `notebooks/` : tout le projet expliqué pas à pas, des données au conseil
- `pipeline/` : préparation, modélisation, suivi MLflow et export
- `modele/` : modèle en service et sa fiche descriptive
- `api/` : API FastAPI, règles de conseil et Dockerfile
- `app/` : application Streamlit
- `tests/` : tests automatiques
- `docs/` : fonctionnement du CI/CD et mise en ligne
- `rapport/` : [rapport métier](rapport/rapport_metier.pdf), captures de MLflow et de l'application
