# fdsa

# pip install pandas numpy requests country_converter


# pip install pandas numpy requests country_converter

import pandas as pd
import numpy as np
import requests
import country_converter as coco

from pathlib import Path
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry



# 1. SETTINGS


START_YEAR = 1989
END_YEAR = 2025

UCDP_FILE = "GEDEvent_v26_1.csv"

OUTPUT_FILE = "war_prediction_cleaned.csv"
QUALITY_FILE = "war_prediction_quality.csv"
ERROR_FILE = "war_prediction_errors.csv"
ATTRITION_FILE = "war_prediction_attrition.csv"

# Cleaning settings
DROP_MISSING_ECONOMIC = True
STRICT_DOWNLOADS = True

# 1 = any recorded state-based battle death
# 25 = at least 25 recorded deaths in a country-year
# Neither is identical to UCDP's conflict-level definition.
CONFLICT_THRESHOLD = 1


# 2. WORLD BANK INDICATORS


# ADD NEW VARIABLES HERE.
#
# name: column name in final dataset
# min: minimum allowed value (None = unrestricted)
# max: maximum allowed value (None = unrestricted)
#
# Invalid values are converted to NaN.
# Observations with missing economic data are removed later.

indicators = {
    "NY.GDP.PCAP.KD": {
        "name": "gdp_per_capita",
        "min": 0,
        "max": None
    },
    "NY.GDP.MKTP.KD.ZG": {
        "name": "gdp_growth",
        "min": None,
        "max": None
    },
    "SL.UEM.TOTL.ZS": {
        "name": "unemployment",
        "min": 0,
        "max": 100
    },
    "FP.CPI.TOTL.ZG": {
        "name": "inflation",
        "min": None,
        "max": None
    },
    "SL.UEM.1524.ZS": {
        "name": "youth_unemployment",
        "min": 0,
        "max": 100
    },
    "SP.POP.GROW": {
        "name": "population_growth",
        "min": None,
        "max": None
    },
    "SP.POP.TOTL": {
        "name": "population",
        "min": 1,
        "max": None
    },
    "SP.URB.TOTL.IN.ZS": {
        "name": "urban_population",
        "min": 0,
        "max": 100
    },
    "SP.RUR.TOTL.ZS": {
        "name": "rural_population",
        "min": 0,
        "max": 100
    },
    "SI.POV.GINI": {
        "name": "gini_index",
        "min": 0,
        "max": 100
    },
    "SI.POV.DDAY": {
        "name": "poverty",
        "min": 0,
        "max": 100
    },
    "NE.CON.GOVT.ZS": {
        "name": "government_spending",
        "min": 0,
        "max": None
    },
    "MS.MIL.XPND.GD.ZS": {
        "name": "military_spending",
        "min": 0,
        "max": None
    },
    "NE.TRD.GNFS.ZS": {
        "name": "trade",
        "min": 0,
        "max": None
    },
    "BX.KLT.DINV.WD.GD.ZS": {
        "name": "foreign_investment",
        "min": None,
        "max": None
    },
    "NY.GDP.TOTL.RT.ZS": {
        "name": "natural_resource_rents",
        "min": None,
        "max": None
    },
    "TM.VAL.FOOD.ZS.UN": {
        "name": "food_imports",
        "min": 0,
        "max": 100
    },
    "NV.AGR.TOTL.ZS": {
        "name": "agriculture",
        "min": 0,
        "max": None
    },
    "SE.SEC.ENRR": {
        "name": "secondary_education",
        "min": 0,
        "max": None
    },
    "SP.DYN.LE00.IN": {
        "name": "life_expectancy",
        "min": 0,
        "max": None
    }
}

economic_variables = [
    config["name"]
    for config in indicators.values()
]

if len(economic_variables) != len(set(economic_variables)):
    raise ValueError("Duplicate indicator names detected.")



# 3. API CONNECTION


session = requests.Session()

retry = Retry(
    total=5,
    backoff_factor=1,
    status_forcelist=[429, 500, 502, 503, 504]
)

session.mount(
    "https://",
    HTTPAdapter(max_retries=retry)
)


def request_world_bank(url, params=None):

    response = session.get(
        url,
        params=params,
        timeout=120
    )

    response.raise_for_status()

    data = response.json()

    if (
        not isinstance(data, list)
        or len(data) < 2
        or not isinstance(data[0], dict)
    ):
        raise ValueError(
            f"Invalid World Bank response: {url}"
        )

    return data


def get_world_bank_pages(url, params=None):

    params = dict(params or {})
    params["format"] = "json"
    params["per_page"] = 20000

    data = request_world_bank(url, params)

    rows = list(data[1] or [])
    pages = int(data[0].get("pages", 1))

    for page in range(2, pages + 1):

        params["page"] = page

        data = request_world_bank(url, params)

        rows.extend(data[1] or [])

    return rows



# 4. DOWNLOAD COUNTRY METADATA

def get_valid_countries():

    url = "https://api.worldbank.org/v2/country"

    country_data = get_world_bank_pages(url)

    # World Bank metadata uses ISO2 country IDs.
    # Indicator observations use ISO3 codes.
    valid_countries = set()

    for country in country_data:

        if country["region"]["value"] == "Aggregates":
            continue

        code = country.get("id")

        iso3 = coco.convert(
            names=code,
            src="ISO2",
            to="ISO3",
            not_found=None
        )

        if (
            isinstance(iso3, str)
            and len(iso3) == 3
            and iso3 != "not found"
        ):
            valid_countries.add(iso3)

    print("Valid World Bank countries:",
          len(valid_countries))

    return valid_countries


# 5. DOWNLOAD INDIVIDUAL INDICATOR


def get_world_bank_indicator(code, name):

    url = (
        "https://api.worldbank.org/v2/country/all/"
        f"indicator/{code}"
    )

    observations = get_world_bank_pages(
        url,
        {
            "date": f"{START_YEAR}:{END_YEAR}"
        }
    )

    rows = []

    for observation in observations:

        rows.append({
            "country_code": observation.get(
                "countryiso3code"
            ),
            "year": observation.get("date"),
            name: observation.get("value")
        })

    df = pd.DataFrame(
        rows,
        columns=["country_code", "year", name]
    )

    df["year"] = pd.to_numeric(
        df["year"],
        errors="coerce"
    )

    df[name] = pd.to_numeric(
        df[name],
        errors="coerce"
    )

    df = df.dropna(
        subset=["country_code", "year"]
    )

    df = df[
        df["country_code"].astype(str).str.len() == 3
    ].copy()

    df["year"] = df["year"].astype(int)

    if df.duplicated(
        ["country_code", "year"]
    ).any():

        raise ValueError(
            f"Duplicate country-year observations: {name}"
        )

    return df



# 6. CLEAN INDICATOR VALUES


def clean_indicator(df, name, config):

    df = df.copy()

    df[name] = pd.to_numeric(
        df[name],
        errors="coerce"
    )

    df[name] = df[name].replace(
        [np.inf, -np.inf],
        np.nan
    )

    minimum = config.get("min")
    maximum = config.get("max")

    invalid = pd.Series(
        False,
        index=df.index
    )

    if minimum is not None:
        invalid |= df[name] < minimum

    if maximum is not None:
        invalid |= df[name] > maximum

    invalid_count = int(invalid.sum())

    df.loc[invalid, name] = np.nan

    return df, invalid_count



# 7. DOWNLOAD AND CLEAN WORLD BANK DATA


def download_world_bank(valid_countries):

    print("\nDownloading World Bank indicators...")

    # Complete country-year panel
    years = range(START_YEAR, END_YEAR + 1)

    world_bank = pd.MultiIndex.from_product(
        [sorted(valid_countries), years],
        names=["country_code", "year"]
    ).to_frame(index=False)

    errors = []
    invalid_counts = {}

    for code, config in indicators.items():

        name = config["name"]

        print(f"Downloading {name}...")

        try:

            df = get_world_bank_indicator(
                code,
                name
            )

            df = df[
                df["country_code"].isin(
                    valid_countries
                )
            ].copy()

            df, invalid_count = clean_indicator(
                df,
                name,
                config
            )

            invalid_counts[name] = invalid_count

            world_bank = world_bank.merge(
                df,
                on=["country_code", "year"],
                how="left",
                validate="one_to_one"
            )

        except Exception as error:

            errors.append({
                "source": "World Bank",
                "variable": name,
                "issue": str(error)
            })

            print(f"ERROR: {name}: {error}")

            if STRICT_DOWNLOADS:
                pd.DataFrame(errors).to_csv(
                    ERROR_FILE,
                    index=False
                )

                raise RuntimeError(
                    f"Failed to download {name}"
                ) from error

            world_bank[name] = np.nan
            invalid_counts[name] = 0

    print("World Bank panel observations:",
          len(world_bank))

    return world_bank, errors, invalid_counts



# 8. CLEAN UCDP CONFLICT DATA


def clean_ucdp(valid_countries):

    print("\nCleaning UCDP conflict data...")

    if not Path(UCDP_FILE).exists():
        raise FileNotFoundError(
            f"UCDP file not found: {UCDP_FILE}"
        )

    ucdp = pd.read_csv(
        UCDP_FILE,
        low_memory=False
    )

    required = [
        "year",
        "country",
        "type_of_violence",
        "best"
    ]

    missing = [
        col for col in required
        if col not in ucdp.columns
    ]

    if missing:
        raise ValueError(
            f"Missing UCDP columns: {missing}"
        )

    # Keep state-based violence
    ucdp["type_of_violence"] = pd.to_numeric(
        ucdp["type_of_violence"],
        errors="coerce"
    )

    ucdp = ucdp[
        ucdp["type_of_violence"] == 1
    ].copy()

    # Convert year and fatalities
    ucdp["year"] = pd.to_numeric(
        ucdp["year"],
        errors="coerce"
    )

    ucdp["best"] = pd.to_numeric(
        ucdp["best"],
        errors="coerce"
    )

    ucdp = ucdp.dropna(
        subset=["year", "country", "best"]
    )

    ucdp = ucdp[
        ucdp["year"].between(
            START_YEAR,
            END_YEAR
        )
        & (ucdp["best"] >= 0)
        & (ucdp["year"] % 1 == 0)
    ].copy()

    ucdp["year"] = ucdp["year"].astype(int)

    # Historical and alternative names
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

    # Convert unique country names once
    countries = ucdp["country"].dropna().unique()

    country_mapping = {}

    for country in countries:

        if country in country_fixes:
            country_mapping[country] = (
                country_fixes[country]
            )

        else:
            country_mapping[country] = coco.convert(
                names=country,
                to="ISO3",
                not_found=None
            )

    ucdp["country_code"] = (
        ucdp["country"].map(country_mapping)
    )

    # Report unmatched countries
    unmatched = ucdp[
        ~ucdp["country_code"].isin(
            valid_countries
        )
    ]

    errors = []

    if not unmatched.empty:

        for country in sorted(
            unmatched["country"].unique()
        ):

            errors.append({
                "source": "UCDP",
                "variable": "country",
                "issue": f"Unmatched country: {country}"
            })

        print(
            "Unmatched UCDP countries:",
            unmatched["country"].nunique()
        )

    # Exclude countries outside the World Bank panel
    ucdp = ucdp[
        ucdp["country_code"].isin(
            valid_countries
        )
    ].copy()

    # Aggregate fatalities and events
    conflict = (
        ucdp.groupby(
            ["country_code", "year"],
            as_index=False
        )
        .agg(
            battle_deaths=("best", "sum"),
            conflict_events=("best", "size")
        )
    )

    conflict["conflict"] = (
        conflict["battle_deaths"]
        >= CONFLICT_THRESHOLD
    ).astype(int)

    print("UCDP country-year observations:",
          len(conflict))

    return conflict, errors


# ============================================================
# 9. MERGE DATASETS
# ============================================================

def merge_datasets(world_bank, conflict):

    print("\nMerging datasets...")

    data = world_bank.merge(
        conflict,
        on=["country_code", "year"],
        how="left",
        validate="one_to_one"
    )

    # Assumption:
    # No recorded UCDP state-based events = zero
    # recorded deaths for that country-year.
    # This requires complete UCDP temporal coverage.

    data["battle_deaths"] = (
        data["battle_deaths"].fillna(0)
    )

    data["conflict_events"] = (
        data["conflict_events"].fillna(0)
    )

    data["conflict"] = (
        data["battle_deaths"]
        >= CONFLICT_THRESHOLD
    ).astype(int)

    data = data.sort_values(
        ["country_code", "year"]
    ).reset_index(drop=True)

    return data



# 10. CREATE HISTORICAL VARIABLES AND TARGETS


def create_targets(data):

    print("\nCreating prediction targets...")

    data = data.copy()

    # Build history from the complete panel BEFORE
    # removing rows with missing economic data.

    previous = data[
        ["country_code", "year",
         "conflict", "battle_deaths"]
    ].copy()

    previous["year"] += 1

    previous = previous.rename(
        columns={
            "conflict": "previous_conflict",
            "battle_deaths": "previous_deaths"
        }
    )

    data = data.merge(
        previous,
        on=["country_code", "year"],
        how="left",
        validate="one_to_one"
    )

    # Next calendar year's outcome
    future = data[
        ["country_code", "year",
         "conflict", "battle_deaths"]
    ].copy()

    future["year"] -= 1

    future = future.rename(
        columns={
            "conflict": "next_year_conflict",
            "battle_deaths": "next_year_deaths"
        }
    )

    data = data.merge(
        future,
        on=["country_code", "year"],
        how="left",
        validate="one_to_one"
    )

    data["log_next_year_deaths"] = np.log1p(
        data["next_year_deaths"]
    )

    # Last year cannot have a next-year target
    data = data[
        data["year"] < END_YEAR
    ].copy()

    data = data.dropna(
        subset=[
            "next_year_conflict",
            "next_year_deaths"
        ]
    )

    return data



# 11. GENERATE DATA QUALITY REPORT


def generate_quality_report(data, invalid_counts):

    print("\nGenerating data quality report...")

    rows = []

    for code, config in indicators.items():

        name = config["name"]

        missing_count = int(
            data[name].isna().sum()
        )

        rows.append({
            "variable": name,
            "indicator_code": code,
            "total_observations": len(data),
            "missing_count": missing_count,
            "missing_percent": round(
                100 * missing_count / len(data),
                2
            ) if len(data) else np.nan,
            "invalid_values": invalid_counts.get(
                name, 0
            ),
            "available_count": int(
                data[name].notna().sum()
            )
        })

    quality = pd.DataFrame(rows)

    quality = quality.sort_values(
        "missing_percent",
        ascending=False
    )

    quality.to_csv(
        QUALITY_FILE,
        index=False
    )

    print("\nMissing economic data (%):")

    print(
        quality[
            ["variable", "missing_percent"]
        ].to_string(index=False)
    )

    return quality



# # 12. REMOVE MISSING ECONOMIC OBSERVATIONS


# def remove_missing_economic(data):

#     print("\nRemoving incomplete economic observations...")

#     before = len(data)

#     # Record the first variable responsible for each
#     # removal, using the order in the dictionary.

#     remaining = data.copy()
#     attrition = []

#     for name in economic_variables:

#         missing = int(
#             remaining[name].isna().sum()
#         )

#         attrition.append({
#             "variable": name,
#             "observations_removed": missing,
#             "observations_remaining": (
#                 len(remaining) - missing
#             )
#         })

#         remaining = remaining.dropna(
#             subset=[name]
#         )

#     pd.DataFrame(attrition).to_csv(
#         ATTRITION_FILE,
#         index=False
#     )

#     if DROP_MISSING_ECONOMIC:
#         data = remaining.copy()

#     print("Observations before:", before)
#     print("Observations after:", len(data))
#     print("Observations removed:",
#           before - len(data))

#     if data.empty:
#         raise ValueError(
#             "No complete observations remain. "
#             "Review missingness in "
#             f"{QUALITY_FILE} and {ATTRITION_FILE}."
#         )

#     return data


# 13. FINAL VALIDATION


def validate_data(data):

    print("\nValidating final dataset...")

    if data.empty:
        raise ValueError("Final dataset is empty.")

    if data.duplicated(
        ["country_code", "year"]
    ).any():
        raise ValueError(
            "Duplicate country-year observations."
        )

    if data["battle_deaths"].isna().any():
        raise ValueError(
            "Missing battle-death values."
        )

    if (data["battle_deaths"] < 0).any():
        raise ValueError(
            "Negative battle-death values."
        )

    if DROP_MISSING_ECONOMIC:

        if data[economic_variables].isna().any().any():
            raise ValueError(
                "Missing economic values remain."
            )

    numeric_columns = data.select_dtypes(
        include="number"
    )

    if np.isinf(numeric_columns.to_numpy()).any():
        raise ValueError(
            "Infinite values detected."
        )

    if not data["next_year_conflict"].isin(
        [0, 1]
    ).all():
        raise ValueError(
            "Invalid prediction targets."
        )

    print("All validation checks passed.")


# ============================================================
# 14. MAIN PIPELINE
# ============================================================

def main():

    print("=" * 60)
    print("ARMED CONFLICT PREDICTION DATA PIPELINE")
    print("=" * 60)

    # Step 1: Countries
    valid_countries = get_valid_countries()

    # Step 2: Economic data
    world_bank, wb_errors, invalid_counts = (
        download_world_bank(valid_countries)
    )

    # Step 3: Conflict data
    conflict, ucdp_errors = clean_ucdp(
        valid_countries
    )

    # Step 4: Merge
    data = merge_datasets(
        world_bank,
        conflict
    )

    # Step 5: Prediction targets
    data = create_targets(data)

    # Step 6: Quality report BEFORE dropping rows
    generate_quality_report(
        data,
        invalid_counts
    )

    # Step 7: Remove missing economic data
    data = remove_missing_economic(data)

    # Step 8: Validate
    validate_data(data)

    # Step 9: Export errors
    errors = wb_errors + ucdp_errors

    pd.DataFrame(
        errors,
        columns=["source", "variable", "issue"]
    ).to_csv(
        ERROR_FILE,
        index=False
    )

    # Step 10: Export cleaned dataset
    data = data.sort_values(
        ["country_code", "year"]
    ).reset_index(drop=True)

    data.to_csv(
        OUTPUT_FILE,
        index=False
    )

    # Summary
    print("\n" + "=" * 60)
    print("PIPELINE COMPLETE")
    print("=" * 60)

    print("Output:", OUTPUT_FILE)
    print("Observations:", len(data))
    print("Countries:", data["country_code"].nunique())
    print("Years:",
          data["year"].min(),
          "-",
          data["year"].max())

    print("Economic variables:",
          len(economic_variables))

    print("\nNext-year conflict distribution:")
    print(data["next_year_conflict"].value_counts())

    print("\nGenerated files:")
    print(OUTPUT_FILE)
    print(QUALITY_FILE)
    print(ERROR_FILE)
    print(ATTRITION_FILE)

    print("\nFirst five rows:")
    print(data.head())


if __name__ == "__main__":
    main()
