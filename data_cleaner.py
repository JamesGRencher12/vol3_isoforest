# fdsa

# pip install pandas numpy requests country_converter


import pandas as pd
import numpy as np
import requests
import country_converter as coco
from pathlib import Path


# 1. SETTINGS

START_YEAR = 1989
END_YEAR = 2025

UCDP_FILE = "GEDEvent_v26_1.csv"
OUTPUT_FILE = "war_prediction_cleaned.csv"

# 20 World Bank Development Indicators
indicators = {
    "NY.GDP.PCAP.KD": "gdp_per_capita",
    "NY.GDP.MKTP.KD.ZG": "gdp_growth",
    "SL.UEM.TOTL.ZS": "unemployment",
    "FP.CPI.TOTL.ZG": "inflation",
    "SL.UEM.1524.ZS": "youth_unemployment",
    "SP.POP.GROW": "population_growth",
    "SP.POP.TOTL": "population",
    "SP.URB.TOTL.IN.ZS": "urban_population",
    "SP.RUR.TOTL.ZS": "rural_population",
    "SI.POV.GINI": "gini_index",
    "SI.POV.DDAY": "poverty",
    "NE.CON.GOVT.ZS": "government_spending",
    "MS.MIL.XPND.GD.ZS": "military_spending",
    "NE.TRD.GNFS.ZS": "trade",
    "BX.KLT.DINV.WD.GD.ZS": "foreign_investment",
    "NY.GDP.TOTL.RT.ZS": "natural_resource_rents",
    "TM.VAL.FOOD.ZS.UN": "food_imports",
    "NV.AGR.TOTL.ZS": "agriculture",
    "SE.SEC.ENRR": "secondary_education",
    "SP.DYN.LE00.IN": "life_expectancy"
}

# 2. DOWNLOAD WORLD BANK DATA

def get_world_bank_indicator(code, name):
    url = (
        f"https://api.worldbank.org/v2/country/all/"
        f"indicator/{code}"
    )

    params = {
        "format": "json",
        "date": f"{START_YEAR}:{END_YEAR}",
        "per_page": 20000
    }

    response = requests.get(url, params=params, timeout=120)
    response.raise_for_status()
    data = response.json()

    if not isinstance(data, list) or len(data) < 2:
        raise ValueError(f"Invalid response for {code}: {data}")

    if data[1] is None:
        raise ValueError(f"No observations returned for {code}")

    rows = []

    for observation in data[1]:
        rows.append({
            "country_code": observation["countryiso3code"],
            "year": int(observation["date"]),
            name: observation["value"]
        })

    df = pd.DataFrame(rows)

    df = df.dropna(subset=["country_code", "year"])
    df = df[df["country_code"].str.len() == 3]

    df = df.drop_duplicates(
        subset=["country_code", "year"]
    )

    return df


# Download country metadata to remove regional aggregates
url = "https://api.worldbank.org/v2/country"
response = requests.get(
    url,
    params={"format": "json", "per_page": 500},
    timeout=120
)
response.raise_for_status()

country_data = response.json()[1]

valid_countries = {
    country["id"]
    for country in country_data
    if country["region"]["value"] != "Aggregates"
}

# Download and merge the 20 indicators
world_bank = None

for code, name in indicators.items():
    print(f"Downloading {name}...")

    try:
        df = get_world_bank_indicator(code, name)

        df = df[df["country_code"].isin(valid_countries)]

        if world_bank is None:
            world_bank = df
        else:
            world_bank = world_bank.merge(
                df,
                on=["country_code", "year"],
                how="outer",
                validate="one_to_one"
            )

    except Exception as error:
        print(f"Failed to download {name}: {error}")

        if world_bank is None:
            raise RuntimeError(
                "The first indicator could not be downloaded."
            ) from error

        world_bank[name] = np.nan

world_bank = world_bank.sort_values(
    ["country_code", "year"]
).reset_index(drop=True)

# Ensure all requested indicators exist
for name in indicators.values():
    if name not in world_bank.columns:
        world_bank[name] = np.nan

print("World Bank observations:", len(world_bank))


# 3. CLEAN UCDP CONFLICT DATA

if not Path(UCDP_FILE).exists():
    raise FileNotFoundError(
        f"Download UCDP GED and save it as {UCDP_FILE}"
    )

ucdp = pd.read_csv(UCDP_FILE, low_memory=False)

# Check required GED columns
required = [
    "year",
    "country",
    "type_of_violence",
    "best"
]

missing = [col for col in required if col not in ucdp.columns]

if missing:
    raise ValueError(
        f"Missing UCDP columns: {missing}. "
        "Check that you downloaded the GED event dataset."
    )

# Keep state-based violence only
# UCDP GED: 1 = state-based, 2 = non-state, 3 = one-sided
ucdp["type_of_violence"] = pd.to_numeric(
    ucdp["type_of_violence"],
    errors="coerce"
)

ucdp = ucdp[ucdp["type_of_violence"] == 1].copy()

# Clean year and fatalities
ucdp["year"] = pd.to_numeric(
    ucdp["year"], errors="coerce"
)

ucdp["best"] = pd.to_numeric(
    ucdp["best"], errors="coerce"
)

ucdp = ucdp.dropna(subset=["year", "country", "best"])

ucdp = ucdp[
    ucdp["year"].between(START_YEAR, END_YEAR)
    & (ucdp["best"] >= 0)
].copy()

ucdp["year"] = ucdp["year"].astype(int)

# Convert country names to ISO3 codes
ucdp["country_code"] = coco.convert(
    names=ucdp["country"].astype(str).tolist(),
    to="ISO3",
    not_found=None
)

ucdp["country_code"] = ucdp["country_code"].replace(
    "not found", np.nan
)

# Handle common historical and alternative names
country_fixes = {
    "DR Congo (Zaire)": "COD",
    "DR Congo": "COD",
    "Democratic Republic of the Congo": "COD",
    "Ivory Coast": "CIV",
    "Cote d'Ivoire": "CIV",
    "Myanmar (Burma)": "MMR",
    "East Timor": "TLS",
    "Kosovo": "XKX"
}

ucdp["country_code"] = ucdp["country"].map(
    country_fixes
).fillna(ucdp["country_code"])

# Report unmatched countries instead of silently dropping them
unmatched = ucdp[
    ~ucdp["country_code"].isin(valid_countries)
]["country"].drop_duplicates()

if len(unmatched) > 0:
    print("\nUCDP countries without a World Bank match:")
    print(unmatched.to_list())

# Aggregate deaths to country-year
conflict = (
    ucdp.groupby(["country_code", "year"], as_index=False)
    .agg(
        battle_deaths=("best", "sum"),
        conflict_events=("best", "size")
    )
)

conflict["conflict"] = (
    conflict["battle_deaths"] > 0
).astype(int)

print("UCDP country-year observations:", len(conflict))


# 4. MERGE WORLD BANK AND UCDP

data = world_bank.merge(
    conflict,
    on=["country_code", "year"],
    how="left",
    validate="one_to_one"
)

# No recorded GED events are treated as zero deaths
# within the UCDP observation period.
data["battle_deaths"] = data["battle_deaths"].fillna(0)
data["conflict_events"] = data["conflict_events"].fillna(0)

# Recalculate conflict indicator
data["conflict"] = (
    data["battle_deaths"] > 0
).astype(int)

data = data.sort_values(
    ["country_code", "year"]
).reset_index(drop=True)

# 5. CREATE CONFLICT HISTORY AND PREDICTION TARGETS

# Previous year's conflict information
data["previous_conflict"] = (
    data.groupby("country_code")["conflict"].shift(1)
)

data["previous_deaths"] = (
    data.groupby("country_code")["battle_deaths"].shift(1)
)

# Next year's outcomes
data["next_year_conflict"] = (
    data.groupby("country_code")["conflict"].shift(-1)
)

data["next_year_deaths"] = (
    data.groupby("country_code")["battle_deaths"].shift(-1)
)

# Log-transformed severity target
data["log_next_year_deaths"] = np.log1p(
    data["next_year_deaths"]
)

# Remove observations without next-year conflict data
# UCDP GED version 26.1 covers through 2025
data = data[data["year"] <= 2024].copy()

# Remove rows without next-year targets
data = data.dropna(
    subset=["next_year_conflict", "next_year_deaths"]
)

# 6. CLEAN AND VALIDATE

# Convert economic indicators to numeric
for name in indicators.values():
    data[name] = pd.to_numeric(
        data[name], errors="coerce"
    )

    data[name] = data[name].replace(
        [np.inf, -np.inf], np.nan
    )

# Remove invalid population values
data.loc[data["population"] <= 0, "population"] = np.nan

# Verify unique country-year observations
assert not data.duplicated(
    ["country_code", "year"]
).any()

# Verify no negative fatalities
assert (data["battle_deaths"] >= 0).all()


# 7. EXPORT CLEANED DATA

data.to_csv(OUTPUT_FILE, index=False)

print("\nCleaning and merging complete.")
print("Output:", OUTPUT_FILE)
print("Observations:", len(data))
print("Countries:", data["country_code"].nunique())
print("Years:", data["year"].min(), "-", data["year"].max())

print("\nMissing economic observations (%):")
print(
    (data[list(indicators.values())].isna().mean() * 100)
    .sort_values(ascending=False)
    .round(2)
)

print("\nConflict occurrence:")
print(data["conflict"].value_counts())

print("\nFirst five rows:")
print(data.head())


