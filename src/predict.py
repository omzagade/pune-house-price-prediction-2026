"""Load the trained model and predict the price of a single property."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from features import FEATURES

ROOT = Path(__file__).resolve().parents[1]


def load_artifacts():
    model = joblib.load(ROOT / "models" / "house_price_model.joblib")
    meta = json.loads((ROOT / "models" / "metrics.json").read_text())
    return model, meta


def predict_price(model, meta: dict, *, bhk, carpet_area, bathrooms, balconies, floor_no,
                  total_floors, covered_parking, open_parking, years_to_possession,
                  near_park, near_pool, near_main_road, locality, property_type,
                  furnishing, transaction, ownership, facing) -> dict:
    """Return the estimated price and an approximate 80% range, in lakh INR."""
    row = {
        "bhk": bhk,
        "carpet_area": carpet_area,
        "bathrooms": bathrooms,
        "balconies": balconies,
        "floor_no": floor_no,
        "total_floors": total_floors,
        "floor_ratio": floor_no / total_floors if total_floors else np.nan,
        "covered_parking": covered_parking,
        "open_parking": open_parking,
        "years_to_possession": years_to_possession,
        "area_per_bhk": carpet_area / bhk,
        "bath_per_bhk": bathrooms / bhk,
        "under_construction": int(years_to_possession > 0),
        "near_park": int(near_park),
        "near_pool": int(near_pool),
        "near_main_road": int(near_main_road),
        "locality": locality,
        "property_type": property_type,
        "furnishing": furnishing,
        "transaction": transaction,
        "ownership": ownership,
        "facing": facing,
    }
    estimate = float(model.predict(pd.DataFrame([row])[FEATURES])[0])
    return {
        "estimate": estimate,
        "low": estimate * meta["interval"]["low_factor"],
        "high": estimate * meta["interval"]["high_factor"],
    }


def format_inr(lakh: float) -> str:
    """175.0 -> '₹1.75 Cr', 61.6 -> '₹61.6 Lakh'."""
    return f"₹{lakh / 100:.2f} Cr" if lakh >= 100 else f"₹{lakh:.1f} Lakh"
