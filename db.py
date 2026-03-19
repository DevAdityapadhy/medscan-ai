"""Database helper module for MedScan AI.

Provides persistent storage via Supabase (PostgreSQL).
Falls back gracefully to session-only storage if Supabase is not configured.
"""

import json
from datetime import datetime

import streamlit as st

# ──────────────────────────────────────────────────────────────
# Connection
# ──────────────────────────────────────────────────────────────

def _get_client():
    """Return a cached Supabase client, or None if not configured."""
    try:
        from supabase import create_client
        url = st.secrets["supabase"]["url"]
        key = st.secrets["supabase"]["key"]
        return create_client(url, key)
    except Exception:
        return None


@st.cache_resource
def get_supabase():
    """Cached Supabase client singleton."""
    return _get_client()


def is_connected() -> bool:
    """Check if Supabase is available."""
    return get_supabase() is not None


# ──────────────────────────────────────────────────────────────
# Patient helpers
# ──────────────────────────────────────────────────────────────

def get_or_create_patient(name: str) -> str:
    """Look up a patient by name; create if not found. Returns patient_id (PAT-XXX)."""
    sb = get_supabase()
    if sb is None:
        return ""

    name_clean = name.strip()
    name_lower = name_clean.lower()

    # Check if patient exists
    result = sb.table("patients").select("patient_id").eq("name_lower", name_lower).execute()

    if result.data:
        return result.data[0]["patient_id"]

    # Create new patient — get next ID
    count_result = sb.table("patients").select("id", count="exact").execute()
    next_num = (count_result.count or 0) + 1
    pid = f"PAT-{next_num:03d}"

    sb.table("patients").insert({
        "patient_id": pid,
        "name": name_clean,
        "name_lower": name_lower,
    }).execute()

    return pid


# ──────────────────────────────────────────────────────────────
# Prediction CRUD
# ──────────────────────────────────────────────────────────────

def save_prediction(
    patient_id: str,
    patient_name: str,
    disease: str,
    prediction: str,
    probability: str,
    inputs: dict,
) -> bool:
    """Save a prediction record to the database. Returns True on success."""
    sb = get_supabase()
    if sb is None:
        return False

    try:
        sb.table("predictions").insert({
            "patient_id": patient_id,
            "patient_name": patient_name,
            "disease": disease,
            "prediction": prediction,
            "probability": probability,
            "inputs": json.dumps(inputs),
        }).execute()
        return True
    except Exception as e:
        st.warning(f"⚠️ Could not save to database: {e}")
        return False


def get_all_predictions() -> list[dict]:
    """Fetch all prediction records, newest first."""
    sb = get_supabase()
    if sb is None:
        return []

    try:
        result = (
            sb.table("predictions")
            .select("*")
            .order("created_at", desc=True)
            .execute()
        )
        return _format_rows(result.data)
    except Exception:
        return []


def get_predictions_by_patient(name: str) -> list[dict]:
    """Fetch predictions for a specific patient."""
    sb = get_supabase()
    if sb is None:
        return []

    try:
        result = (
            sb.table("predictions")
            .select("*")
            .eq("patient_name", name.strip())
            .order("created_at", desc=True)
            .execute()
        )
        return _format_rows(result.data)
    except Exception:
        return []


def delete_patient_predictions(name: str) -> bool:
    """Delete all predictions for a given patient name."""
    sb = get_supabase()
    if sb is None:
        return False

    try:
        sb.table("predictions").delete().eq("patient_name", name.strip()).execute()
        return True
    except Exception:
        return False


def delete_all_predictions() -> bool:
    """Delete every prediction record."""
    sb = get_supabase()
    if sb is None:
        return False

    try:
        # Supabase requires a filter; use gte id 0 to match all
        sb.table("predictions").delete().gte("id", 0).execute()
        sb.table("patients").delete().gte("id", 0).execute()
        return True
    except Exception:
        return False


# ──────────────────────────────────────────────────────────────
# Internal
# ──────────────────────────────────────────────────────────────

def _format_rows(data: list[dict]) -> list[dict]:
    """Normalize Supabase rows into the format the app expects."""
    formatted = []
    for row in data:
        created = row.get("created_at", "")
        # Parse ISO timestamp to readable format
        try:
            dt = datetime.fromisoformat(created.replace("Z", "+00:00"))
            timestamp = dt.strftime("%Y-%m-%d %H:%M:%S")
        except Exception:
            timestamp = created

        formatted.append({
            "timestamp": timestamp,
            "patient_id": row.get("patient_id", ""),
            "patient_name": row.get("patient_name", ""),
            "disease": row.get("disease", ""),
            "prediction": row.get("prediction", ""),
            "probability": row.get("probability", "N/A"),
            "inputs": row.get("inputs", "{}"),
        })
    return formatted
