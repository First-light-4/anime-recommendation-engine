"""Adapt HTTP MAL history to the existing profile contract; no ID invention."""
import pandas as pd

from anime_recommender.preprocessing.profile_signals import normalize_profile_history

STATUS_IDS = {"watching": 0, "planned": 1, "completed": 2, "dropped": 3,
              "on_hold": 5, "unknown": None, None: None}


def supplied_history(items):
    # Only identical duplicates are accepted by the request schema. They have
    # unit confidence; contradictory snapshots must be resolved by the caller.
    unique = {item.mal_id: item for item in items}
    rows = [{"anime_id": None, "title": None, "remote_ids": {"myanimelist_id": item.mal_id},
             "user": {"rating": item.rating, "list": {
                 "list": {"id": STATUS_IDS[item.status]}, "is_fav": item.is_favorite}}}
            for item in unique.values()]
    return {"history": normalize_profile_history(rows, []), "requests": pd.DataFrame()}
