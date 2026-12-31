"""Harmonisation des noms de pays : une même graphie pour toutes les sources."""

# Variantes rencontrées dans les fichiers -> nom unique
NOMS_PAYS = {
    "Bahamas, The": "Bahamas",
    "Bolivia (Plurinational State of)": "Bolivia",
    "Bosnia And Herzegovina": "Bosnia and Herzegovina",
    "China, mainland": "China",
    "Congo (Democratic Republic Of The)": "Democratic Republic of the Congo",
    "Congo, Dem. Rep.": "Democratic Republic of the Congo",
    "Congo, Rep.": "Congo",
    "Cote d'Ivoire": "Côte d'Ivoire",
    "Czechia": "Czech Republic",
    "Côte D'Ivoire": "Côte d'Ivoire",
    "Egypt, Arab Rep.": "Egypt",
    "Guinea Bissau": "Guinea-Bissau",
    "Iran (Islamic Republic of)": "Iran",
    "Iran, Islamic Rep.": "Iran",
    "Korea, Rep.": "South Korea",
    "Kyrgyz Republic": "Kyrgyzstan",
    "Lao PDR": "Laos",
    "Lao People's Democratic Republic": "Laos",
    "Netherlands (Kingdom of the)": "Netherlands",
    "North Macedonia": "Macedonia",
    "Republic of Korea": "South Korea",
    "Republic of Moldova": "Moldova",
    "Russian Federation": "Russia",
    "Slovak Republic": "Slovakia",
    "Sudan (former)": "Sudan",
    "Syrian Arab Republic": "Syria",
    "The former Yugoslav Republic of Macedonia": "Macedonia",
    "Turkiye": "Turkey",
    "Türkiye": "Turkey",
    "United Kingdom of Great Britain and Northern Ireland": "United Kingdom",
    "United Republic of Tanzania": "Tanzania",
    "United States of America": "United States",
    "Venezuela (Bolivarian Republic of)": "Venezuela",
    "Venezuela, RB": "Venezuela",
    "Viet Nam": "Vietnam",
}


def harmoniser(noms):
    """Supprime les espaces parasites et remplace chaque variante par le nom unique."""
    return noms.str.strip().replace(NOMS_PAYS)
