import json
from pathlib import Path
from typing import Any


PROFILES_DIR = Path("profiles")


DEFAULT_PROFILE: dict[str, Any] = {
    "name": None,
    "preferences": [],
    "topics_of_interest": [],
    "notes": [],
}


def ensure_profiles_dir() -> None:
    """
    Create the profiles directory if it does not already exist.
    """
    PROFILES_DIR.mkdir(exist_ok=True)


def get_profile_path(user_id: str) -> Path:
    """
    Return the JSON file path for a specific user profile.
    """
    safe_user_id = user_id.strip().replace(" ", "_")
    return PROFILES_DIR / f"{safe_user_id}.json"


def load_profile(user_id: str) -> dict[str, Any]:
    """
    Load a user's persistent profile.
    If no profile exists yet, return a fresh default profile.
    """
    ensure_profiles_dir()
    profile_path = get_profile_path(user_id)

    if not profile_path.exists():
        return DEFAULT_PROFILE.copy()

    with profile_path.open("r", encoding="utf-8") as file:
        loaded_profile = json.load(file)

    return {
        "name": loaded_profile.get("name"),
        "preferences": loaded_profile.get("preferences", []),
        "topics_of_interest": loaded_profile.get("topics_of_interest", []),
        "notes": loaded_profile.get("notes", []),
    }


def save_profile(user_id: str, profile: dict[str, Any]) -> None:
    """
    Persist a user's distilled profile to disk as JSON.
    """
    ensure_profiles_dir()
    profile_path = get_profile_path(user_id)

    with profile_path.open("w", encoding="utf-8") as file:
        json.dump(profile, file, ensure_ascii=False, indent=2)


def profile_to_readable_text(profile: dict[str, Any]) -> str:
    """
    Convert a profile dictionary into readable text for prompts.
    """
    name = profile.get("name") or "Unknown"

    preferences = profile.get("preferences", [])
    topics = profile.get("topics_of_interest", [])
    notes = profile.get("notes", [])

    preferences_text = ", ".join(preferences) if preferences else "None known"
    topics_text = ", ".join(topics) if topics else "None known"
    notes_text = ", ".join(notes) if notes else "None known"

    return (
        f"Name: {name}\n"
        f"Preferences: {preferences_text}\n"
        f"Topics of interest: {topics_text}\n"
        f"Notes: {notes_text}"
    )