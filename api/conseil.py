"""Règles de conseil ajoutées à la prévision du modèle, pour que la recommandation soit réaliste.

Sans elles, l'outil conseillerait du riz partout, y compris en Finlande : c'est la culture qui se vend le mieux.
Leur efficacité est mesurée dans notebooks/P12_notebook_complet.ipynb (partie 8).
"""

ECART_TEMPERATURE = 4  # °C  : deux climats sont comparables s'ils diffèrent de moins de 4 °C...
ECART_PLUIE = 0.5  # ± 50 % : ... et si la pluie varie de moins de moitié
MINIMUM_PAYS = 3  # en dessous, trop peu d'exemples pour juger
REALISTES = ["courante", "possible"]  # seules ces cultures peuvent être conseillées, les courantes en priorité

# Eau nécessaire à un cycle de culture, en mm (borne basse de la FAO : https://www.fao.org/4/s2022e/s2022e02.htm).
# Riz : 450 mm pour la plante, plus 660 mm pour inonder la rizière (https://www.fao.org/4/s2022e/s2022e08.htm).
BESOIN_EAU_MM = {"Maize": 500, "Rice": 1100, "Soybean": 450, "Wheat": 450}


def pays_comparables(pays: dict, pluie_mm: float, temperature_c: float) -> list[str]:
    """Pays dont le climat ressemble à celui de la parcelle."""
    return [
        nom
        for nom, p in pays.items()
        if abs(p["temperature_c"] - temperature_c) <= ECART_TEMPERATURE
        and abs(p["pluie_mm"] - pluie_mm) <= ECART_PLUIE * pluie_mm
    ]


def pratique_locale(culture: str, pays: dict, comparables: list[str]) -> tuple[str, int]:
    """La culture est-elle vraiment pratiquée sous ce climat ? Renvoie un niveau et le nombre de pays concernés."""
    nombre = sum(culture in pays[nom]["cultures"] for nom in comparables)
    if len(comparables) < MINIMUM_PAYS:
        return "inconnue", nombre
    part = nombre / len(comparables)
    return "courante" if part >= 0.5 else "possible" if part >= 0.1 else "rare", nombre


def eau_suffisante(culture: str, pluie_mm: float, irrigation: bool) -> bool:
    """Sans irrigation, la pluie couvre-t-elle au moins le besoin minimal de la culture ?"""
    return irrigation or pluie_mm >= BESOIN_EAU_MM[culture]


def choisir(estimations: list[dict]) -> dict | None:
    """La plus rentable des cultures réalistes, c'est-à-dire assez arrosées et déjà pratiquées sous ce climat.

    Renvoie None si aucune ne l'est : mieux vaut ne rien conseiller qu'un mauvais choix.
    """
    for niveau in REALISTES:
        candidates = [e for e in estimations if e["eau_suffisante"] and e["pratique"] == niveau]
        if candidates:
            return max(candidates, key=lambda e: e["recette_usd_ha"])
    return None


def expliquer(choix: dict | None, estimations: list[dict], nb_comparables: int) -> str:
    """Quelques phrases qui justifient le conseil, ou son absence, auprès de l'agriculteur."""
    if choix is None:
        if not any(e["eau_suffisante"] for e in estimations):
            return "Sans irrigation, la pluie ne couvre les besoins en eau d'aucune de ces cultures."
        if nb_comparables < MINIMUM_PAYS:
            return "Trop peu de pays ont un climat comparable pour choisir une culture avec sérieux : demandez l'avis d'un conseiller local."
        return "Les cultures qui auraient assez d'eau ne sont presque jamais pratiquées sous ce climat. Une irrigation ouvrirait d'autres choix."
    contexte = f"Le {choix['nom'].lower()} est cultivé dans {choix['pays_qui_la_cultivent']} des {nb_comparables} pays au climat comparable."
    meilleure = max(estimations, key=lambda e: e["recette_usd_ha"])
    if choix is meilleure:
        return f"C'est la culture qui rapporterait le plus. {contexte}"
    raison = (
        "il est peu cultivé sous ce climat"
        if meilleure["eau_suffisante"]
        else "la pluie ne lui suffit pas sans irrigation"
    )
    return f"C'est le choix réaliste le plus rentable. {contexte} Le {meilleure['nom'].lower()} rapporterait plus sur le papier, mais {raison}."


def avertissements(conditions: dict, domaine: dict, nb_comparables: int, estimations: list[dict]) -> list[str]:
    """Signale les situations où l'estimation est fragile."""
    messages = []
    libelles = {
        "pluie_mm": ("Pluie", "mm"),
        "temperature_c": ("Température", "°C"),
        "pesticides_kg_ha": ("Pesticides", "kg/ha"),
    }
    for champ, (nom, unite) in libelles.items():
        mini, maxi = domaine[champ]
        if not mini <= conditions[champ] <= maxi:
            messages.append(
                f"{nom} : {conditions[champ]:g} {unite} sort des valeurs connues du modèle ({mini:g} à {maxi:g} {unite}). Estimation peu fiable."
            )
    if nb_comparables < MINIMUM_PAYS:
        messages.append(
            "Climat rare : moins de trois pays comparables dans les données. Estimation à prendre avec prudence."
        )
    assoiffees = [
        f"{e['nom'].lower()} (besoin : {BESOIN_EAU_MM[e['culture']]} mm)"
        for e in estimations
        if not e["eau_suffisante"]
    ]
    if assoiffees:
        messages.append(
            f"Sans irrigation, {conditions['pluie_mm']:g} mm de pluie ne suffisent pas pour : {', '.join(assoiffees)}. Le rendement réel sera sans doute plus bas."
        )
    return messages
