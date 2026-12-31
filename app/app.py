"""Application pour les agriculteurs. Elle ne fait aucun calcul : elle interroge l'API et met en forme ses réponses.

Lancement, depuis la racine du projet : streamlit run app/app.py
L'adresse de l'API se règle avec la variable d'environnement API_URL (par défaut : http://localhost:8000).
"""

import os

import altair as alt
import pandas as pd
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000").rstrip("/")
DELAI = 90  # secondes : un hébergement gratuit met environ une minute à se réveiller
PRATIQUES = {"courante": "🟢 Courante", "possible": "🟡 Possible", "rare": "🔴 Rare", "inconnue": "⚪ Inconnue"}
VERT, GRIS, ENCRE = "#0b7a5c", "#c2c2c2", "#191919"

st.set_page_config(page_title="Quelle culture pour ma parcelle ?", page_icon="🌾", layout="wide")


# --------------------------------------------------------------------------- échanges avec l'API
def appeler(methode: str, chemin: str, **options) -> dict:
    """Interroge l'API. En cas de problème, affiche un message compréhensible et arrête la page."""
    try:
        reponse = requests.request(methode, API_URL + chemin, timeout=DELAI, **options)
    except requests.RequestException:
        st.error(
            "Le service de calcul ne répond pas. S'il était en veille, il lui faut environ une minute pour redémarrer : réessayez dans un instant.",
            icon="🔌",
        )
        st.stop()
    if reponse.status_code == 422:
        st.error("Une des valeurs saisies n'est pas acceptée. Vérifiez les conditions de la parcelle.", icon="✏️")
        st.stop()
    if not reponse.ok:
        st.error(
            f"Le service de calcul a rencontré un problème (code {reponse.status_code}). Réessayez plus tard.", icon="⚠️"
        )
        st.stop()
    return reponse.json()


@st.cache_data(ttl=3600, show_spinner="Connexion au service de calcul…")
def charger_referentiel() -> dict:
    return appeler("GET", "/referentiel")


# --------------------------------------------------------------------------- mise en forme
def nombre(valeur: float, decimales: int = 0) -> str:
    return f"{valeur:,.{decimales}f}".replace(",", "\u202f").replace(".", ",")


def graphique(df: pd.DataFrame, colonne: str, titre: str, decimales: int, conseillee: str | None) -> alt.LayerChart:
    """Barres horizontales triées ; la culture conseillée est en vert."""
    donnees = df.assign(etiquette=[nombre(v, decimales) for v in df[colonne]], conseil=df["culture"] == conseillee)
    base = alt.Chart(donnees).encode(
        y=alt.Y(
            "nom:N", sort="-x", title=None, axis=alt.Axis(labelFontSize=14, labelColor=ENCRE, ticks=False, domain=False)
        ),
        x=alt.X(f"{colonne}:Q", title=None, axis=None, scale=alt.Scale(domain=[0, df[colonne].max() * 1.2])),
        tooltip=[alt.Tooltip("nom:N", title="Culture"), alt.Tooltip("etiquette:N", title=titre)],
    )
    barres = base.mark_bar(height=26, cornerRadiusEnd=4).encode(
        color=alt.condition("datum.conseil", alt.value(VERT), alt.value(GRIS))
    )
    return (
        barres + base.mark_text(align="left", dx=6, fontSize=14, color=ENCRE).encode(text="etiquette:N")
    ).properties(title=titre, height=190)


def tableau(classement: list[dict], nb_comparables: int) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "Culture": e["nom"],
                "Rendement (t/ha)": nombre(e["rendement_t_ha"], 1),
                "Fourchette (t/ha)": f"{nombre(e['fourchette_t_ha'][0], 1)} à {nombre(e['fourchette_t_ha'][1], 1)}",
                "Recette (USD/ha)": nombre(e["recette_usd_ha"]),
                "Sous ce climat": f"{PRATIQUES[e['pratique']]} ({e['pays_qui_la_cultivent']}/{nb_comparables} pays)",
                "Eau": "Suffisante" if e["eau_suffisante"] else "À irriguer",
            }
            for e in classement
        ]
    )


# --------------------------------------------------------------------------- page
st.title("🌾 Quelle culture pour ma parcelle ?")
referentiel = charger_referentiel()
cultures, domaine, pays = referentiel["cultures"], referentiel["domaine"], referentiel["pays"]


def appliquer_pays() -> None:
    """Recopie dans les curseurs les valeurs moyennes du pays choisi."""
    for champ in ("pluie_mm", "temperature_c", "pesticides_kg_ha"):
        mini, maxi = domaine[champ]
        st.session_state[champ] = min(
            max(round(pays[st.session_state["pays"]][champ], 0 if champ == "pluie_mm" else 1), mini), maxi
        )


if "pays" not in st.session_state:
    st.session_state["pays"] = "France" if "France" in pays else next(iter(pays))
    appliquer_pays()

mode = st.radio(
    "Que voulez-vous savoir ?",
    ["Prédiction", "Recommandation"],
    horizontal=True,
    captions=["Le rendement d'une culture que j'ai choisie", "La culture la plus intéressante pour ma parcelle"],
)

saisie, resultat = st.columns([1, 1.7], gap="large")
with saisie:
    st.subheader("Ma parcelle")
    st.selectbox(
        "Partir des valeurs moyennes d'un pays",
        list(pays),
        key="pays",
        on_change=appliquer_pays,
        help="Préremplit les trois réglages ci-dessous, que vous pouvez ensuite ajuster.",
    )
    with st.form("parcelle", border=False):
        culture = (
            st.selectbox("Culture envisagée", list(cultures), format_func=lambda c: cultures[c]["nom"])
            if mode == "Prédiction"
            else None
        )
        st.slider("Pluie annuelle (mm)", *domaine["pluie_mm"], step=1.0, format="%d", key="pluie_mm")
        st.slider(
            "Température moyenne annuelle (°C)", *domaine["temperature_c"], step=0.1, format="%.1f", key="temperature_c"
        )
        st.number_input(
            "Pesticides (kg par hectare et par an)",
            *domaine["pesticides_kg_ha"],
            step=0.5,
            format="%.1f",
            key="pesticides_kg_ha",
        )
        gauche, droite = st.columns(2)
        fertilisation = gauche.toggle("Engrais", value=True)
        irrigation = droite.toggle("Irrigation", value=False)
        with st.expander("Prix de vente (USD par tonne)"):
            st.caption("Par défaut : prix moyen payé aux agriculteurs dans le monde de 2020 à 2024 (FAO).")
            prix = {
                c: st.number_input(
                    infos["nom"],
                    min_value=1.0,
                    max_value=10_000.0,
                    value=infos["prix_usd_t"],
                    step=10.0,
                    format="%.0f",
                    key=f"prix_{c}",
                )
                for c, infos in cultures.items()
            }
        envoye = st.form_submit_button(
            "Estimer le rendement" if mode == "Prédiction" else "Comparer les cultures", type="primary", width="stretch"
        )

with resultat:
    if not envoye:
        st.info("Réglez les conditions de votre parcelle, puis cliquez sur le bouton vert.", icon="👈")
        st.stop()

    demande = {champ: st.session_state[champ] for champ in ("pluie_mm", "temperature_c", "pesticides_kg_ha")}
    demande |= {"fertilisation": fertilisation, "irrigation": irrigation, "prix_usd_t": prix}

    with st.spinner("Calcul en cours…"):
        reponse = (
            appeler("POST", "/predict", json={**demande, "culture": culture})
            if mode == "Prédiction"
            else appeler("POST", "/recommend", json=demande)
        )

    if mode == "Prédiction":
        st.subheader(f"{reponse['nom']} : rendement attendu")
        rendement, recette = st.columns(2)
        rendement.metric("Rendement", f"{nombre(reponse['rendement_t_ha'], 1)} t/ha", border=True)
        recette.metric(
            "Recette brute, avant déduction des coûts", f"{nombre(reponse['recette_usd_ha'])} USD/ha", border=True
        )
        bas, haut = reponse["fourchette_t_ha"]
        st.markdown(
            f"**Fourchette probable : de {nombre(bas, 1)} à {nombre(haut, 1)} t/ha.** Elle est large, car le sol, les variétés et le savoir-faire comptent aussi, et l'outil ne les connaît pas."
        )
        st.markdown(
            f"**Culture pratiquée sous ce climat ?** {PRATIQUES[reponse['pratique']]} : {reponse['pays_qui_la_cultivent']} pays sur {reponse['pays_comparables']} au climat comparable."
        )
    else:
        conseil = reponse["conseil"]
        (st.success if conseil["culture"] else st.warning)(
            f"**{'Culture conseillée : ' + conseil['nom'].lower() if conseil['culture'] else 'Pas de conseil possible'}.** {conseil['explication']}",
            icon="🌱" if conseil["culture"] else "✋",
        )
        classement = pd.DataFrame(reponse["classement"])
        gauche, droite = st.columns(2)
        gauche.altair_chart(
            graphique(classement, "rendement_t_ha", "Rendement (t/ha)", 1, conseil["culture"]), width="stretch"
        )
        droite.altair_chart(
            graphique(classement, "recette_usd_ha", "Recette brute (USD/ha)", 0, conseil["culture"]), width="stretch"
        )
        st.dataframe(tableau(reponse["classement"], reponse["pays_comparables"]), hide_index=True, width="stretch")

    for message in reponse["avertissements"]:
        st.warning(message, icon="⚠️")

    with st.expander("Comment lire ces résultats ?"):
        st.markdown(f"""
- **D'où viennent les chiffres ?** Des rendements publiés par la FAO pour {len(pays)} pays, de 1990 à {referentiel["annee_de_reference"]}. L'effet de l'engrais et de l'irrigation est une estimation.
- **Fourchette probable** : le rendement réel devrait s'y trouver environ 8 fois sur 10.
- **Recette brute** : rendement × prix de vente. Semences, engrais, eau et travail ne sont pas déduits.
- **Climat comparable** : température à moins de 4 °C d'écart, et pluie à moins de 50 % d'écart.
- Cet outil donne un ordre de grandeur. Il ne remplace pas l'avis d'un conseiller agricole qui connaît votre sol.
""")
