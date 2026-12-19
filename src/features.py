"""Data cleaning and feature engineering for the Pune house price project.

Everything that turns the raw scraped listing table into model-ready columns
lives here, so the training script, the notebook-style report and the web app
all use exactly the same logic.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

TARGET = "price_lakh"
REFERENCE_YEAR = 2026

# Locality spellings that refer to the same place on the listing site.
LOCALITY_ALIASES = {
    "hinjawadi": "Hinjewadi",
    "hinjewadi": "Hinjewadi",
    "keshav nagar mundhwa": "Mundhwa",
    "laxmi nagar balewadi": "Balewadi",
    "new kalyani nagar": "Kalyani Nagar",
    "nibm annexe area": "NIBM Road",
    "manjri budruk": "Manjri",
    "mohammed wadi": "Mohammadwadi",
    "mohamadwadi settlement": "Mohammadwadi",
}

PROPERTY_TYPE_MAP = {
    "Apartment": "Apartment",
    "Flat": "Apartment",
    "Villa": "Villa",
    "House": "House",
    "Penthouse": "Penthouse",
    "Builder": "Builder Floor",
}

NUMERIC_FEATURES = [
    "bhk",
    "carpet_area",
    "bathrooms",
    "balconies",
    "floor_no",
    "total_floors",
    "floor_ratio",
    "covered_parking",
    "open_parking",
    "years_to_possession",
    "area_per_bhk",
    "bath_per_bhk",
]
BINARY_FEATURES = [
    "under_construction",
    "near_park",
    "near_pool",
    "near_main_road",
]
CATEGORICAL_FEATURES = [
    "locality",
    "property_type",
    "furnishing",
    "transaction",
    "ownership",
    "facing",
]
FEATURES = NUMERIC_FEATURES + BINARY_FEATURES + CATEGORICAL_FEATURES


def parse_price_lakh(value: str) -> float:
    """'1.75 Cr' -> 175.0 and '61.6 Lac' -> 61.6 (price in lakh rupees)."""
    number, unit = str(value).split()
    number = float(number.replace(",", ""))
    return number * 100 if unit.lower().startswith("cr") else number


def parse_locality(title: str) -> str:
    """Pull the locality out of titles like
    '3 BHK Apartment for Sale in Kharadi Society, Kharadi Pune'."""
    title = re.sub(r"\s+", " ", str(title))
    match = re.search(r"for Sale in (.*)$", title)
    text = match.group(1) if match else title
    text = re.sub(r",? ?Pune$", "", text)
    text = re.sub(r",? ?Pimpri Chinchwad$", "", text)
    locality = text.split(",")[-1].strip()
    if "hinjawadi" in locality.lower() or "hinjewadi" in locality.lower():
        return "Hinjewadi"
    return LOCALITY_ALIASES.get(locality.lower(), locality)


def _parse_floor(value):
    """'6 out of 12' -> (6, 12); 'Ground out of 5' -> (0, 5)."""
    if pd.isna(value):
        return np.nan, np.nan
    m = re.match(r"\s*(\w+)\s+out of\s+(\d+)", str(value))
    if not m:
        return np.nan, np.nan
    floor = 0 if m.group(1).lower() in {"ground", "lower"} else (
        int(m.group(1)) if m.group(1).isdigit() else np.nan
    )
    return floor, int(m.group(2))


def _parse_parking(value):
    """'2 Covered, 1 Open' -> (2, 1)."""
    if pd.isna(value):
        return 0, 0
    text = str(value)
    cov = re.search(r"(\d+)\s*Covered", text)
    opn = re.search(r"(\d+)\s*Open", text)
    return (int(cov.group(1)) if cov else 0, int(opn.group(1)) if opn else 0)


def clean_listings(raw: pd.DataFrame) -> pd.DataFrame:
    """Raw scraped table -> tidy table with model features and the target."""
    df = raw.copy()
    df = df.drop_duplicates().reset_index(drop=True)

    out = pd.DataFrame(index=df.index)
    out[TARGET] = df["Price"].map(parse_price_lakh)

    out["bhk"] = df["Title"].str.extract(r"^\s*(\d+)\s*BHK")[0].astype(float)
    ptype = df["Title"].str.extract(r"BHK\s+(\w+)")[0]
    out["property_type"] = ptype.map(PROPERTY_TYPE_MAP).fillna("Apartment")
    out["locality"] = df["Title"].map(parse_locality)

    area = (
        df["Carpet_Area"].str.extract(r"([\d,\.]+)")[0].str.replace(",", "").astype(float)
    )
    # Scraping errors: tiny or absurd areas are treated as missing.
    out["carpet_area"] = area.where(area.between(250, 8000))

    out["bathrooms"] = df["Bathroom"].astype(float)
    out["balconies"] = df["Balcony"].astype(float)

    floors = df["Floor"].map(_parse_floor)
    out["floor_no"] = floors.map(lambda t: t[0])
    out["total_floors"] = floors.map(lambda t: t[1])
    out["floor_ratio"] = out["floor_no"] / out["total_floors"]

    parking = df["Car_Parking"].map(_parse_parking)
    out["covered_parking"] = parking.map(lambda t: t[0]).clip(upper=4)
    out["open_parking"] = parking.map(lambda t: t[1]).clip(upper=4)

    out["under_construction"] = df["Under_Construction"].notna().astype(int)
    year = df["Under_Construction"].str.extract(r"'(\d{2})")[0].astype(float)
    # Years until handover (0 = ready to move). Reference year = year of the scrape.
    out["years_to_possession"] = (2000 + year - REFERENCE_YEAR).clip(lower=0).fillna(0)

    over = df["overlooking"].fillna("")
    out["near_park"] = over.str.contains("Garden|Park", case=False).astype(int)
    out["near_pool"] = over.str.contains("Pool", case=False).astype(int)
    out["near_main_road"] = over.str.contains("Main Road", case=False).astype(int)

    out["area_per_bhk"] = out["carpet_area"] / out["bhk"]
    out["bath_per_bhk"] = out["bathrooms"] / out["bhk"]

    out["furnishing"] = df["Furnishing"].fillna("Unfurnished")
    out["transaction"] = df["Transaction"].fillna("Resale")
    out["ownership"] = df["Ownership"].fillna("Unknown")
    out["facing"] = df["facing"].fillna("Unknown").str.replace(" ", "", regex=False)
    return out
