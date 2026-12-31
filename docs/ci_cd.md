# Pipeline CI/CD

[![CI/CD](https://github.com/Lavin2110120/P12_OC/actions/workflows/ci-cd.yml/badge.svg)](https://github.com/Lavin2110120/P12_OC/actions/workflows/ci-cd.yml)

À chaque modification envoyée sur GitHub, une machine neuve vérifie tout le projet, puis le met en production **seulement si tout a réussi**. Le badge ci-dessus indique l'état du dernier passage : vert si tout va bien, rouge en cas d'échec.

```mermaid
flowchart LR
    A[Code envoyé<br>sur GitHub] --> B[1. Tests]
    B --> C[2. Entraînement<br>et évaluation]
    C --> D[3. Image Docker<br>de l'API]
    D --> E[4. Mise en<br>production]
    B & C & D & E -. échec .-> F[Alerte]
```

Fichier : [`.github/workflows/ci-cd.yml`](../.github/workflows/ci-cd.yml)

## Quand se déclenche-t-il ?

| Événement | Étapes exécutées |
| --- | --- |
| Envoi sur la branche `main` | Toutes |
| Proposition de modification (*pull request*) | 1 à 3, sans rien publier |
| Lancement à la main, depuis l'onglet **Actions** | Toutes, si la branche choisie est `main` |

## Que fait chaque étape ?

Chaque étape attend la réussite de la précédente.

| Étape | Ce qu'elle fait | Elle échoue si... |
| --- | --- | --- |
| **1. Tests** | Installe l'environnement, contrôle la qualité du code (`ruff`), lance les tests de l'API, des données, du modèle et de l'application (`pytest`) | Un seul test échoue |
| **2. Modèle** | Lance `python -m pipeline` : nettoyage, fusion, entraînement, évaluation. Le modèle et son journal restent téléchargeables | Les données sont abîmées, un seuil de qualité n'est pas atteint, ou le modèle est moins bon que celui en service |
| **3. Image** | Construit l'image Docker, la démarre, lui pose une vraie question, puis la publie sur GitHub Container Registry | L'image ne se construit pas, ne démarre pas, ou répond mal |
| **4. Production** | Copie cette version sur la branche `production`. Render et Streamlit Community Cloud la surveillent et se mettent à jour tout seuls | GitHub refuse la mise à jour |

Le modèle utilisé en production est celui qui est enregistré dans le dossier `modele/`. L'étape 2 vérifie qu'on sait le reproduire. Pour le remplacer, il faut lancer `python -m pipeline`, puis envoyer le nouveau fichier : un modèle n'entre jamais en service sans une décision humaine.

## Que se passe-t-il en cas d'échec ?

1. Les étapes suivantes ne démarrent pas : **la production reste sur la dernière version valide**.
2. Un ticket « Échec du pipeline CI/CD » est ouvert dans l'onglet **Issues**, avec l'étape en cause et un lien vers le journal. S'il est déjà ouvert, un commentaire est ajouté.
3. GitHub envoie aussi un e-mail à l'auteur de la modification (réglage par défaut).
4. Le badge passe au rouge.

Pour comprendre la panne : ouvrir le lien du ticket, puis l'étape marquée d'une croix rouge. Le journal du pipeline est dans le fichier `modele-et-journal`, en bas de la page.

## Et les mots de passe ?

Le projet n'en contient aucun. GitHub crée un jeton temporaire à chaque lancement, et chaque étape ne reçoit que les droits nécessaires : l'étape 3 peut publier une image, l'étape 4 écrire sur la branche `production`, l'alerte ouvrir un ticket. Rien d'autre.

Si un mot de passe devenait nécessaire, il irait dans **Settings > Secrets and variables > Actions**, jamais dans un fichier.

## Mettre l'outil en ligne

À faire une seule fois, avec des offres gratuites.

**1. GitHub.** Envoyer le projet, puis attendre que les quatre étapes soient vertes dans l'onglet **Actions**. La branche `production` est créée automatiquement.

**2. L'API, sur [Render](https://render.com).**
- Se connecter avec son compte GitHub.
- Choisir **New > Blueprint**, puis ce dépôt et la branche `production`. Render lit [`render.yaml`](../render.yaml) et crée le service.
- Noter l'adresse obtenue, du type `https://api-cultures-xxxx.onrender.com`, et vérifier que la page `/health` répond.

**3. L'application, sur [Streamlit Community Cloud](https://share.streamlit.io).**
- Choisir **Create app**, puis ce dépôt, la branche `production` et le fichier `app/app.py`.
- Dans **Advanced settings**, garder Python 3.12 et coller dans **Secrets** l'adresse de l'API : `API_URL = "https://api-cultures-xxxx.onrender.com"`
- Cliquer sur **Deploy**.

> Sur ces offres gratuites, l'API s'endort après 15 minutes sans visite et met environ une minute à se réveiller. L'application s'endort après 12 heures. Avant une démonstration, ouvrir les deux quelques minutes à l'avance.

## Vérifier en local avant d'envoyer

```bash
ruff check .                                       # qualité du code
ruff format .                                      # mise en forme automatique
pytest                                             # tests, environ 15 secondes
python -m pipeline                                 # données, entraînement, évaluation, environ 30 secondes
docker build -f api/Dockerfile -t api-cultures .   # image, si Docker est installé
```
