"""Inference from the original six team-season features."""
import csv
import gzip
import json
from pathlib import Path
from struct import pack, unpack

ROOT = Path(__file__).resolve().parent
METRICS = ("balls_per_boundary", "balls_per_wicket", "dot_fraction")


def load_players():
    with (ROOT / "players.csv").open() as source:
        return {r["player"]: (r["role"], tuple(float(r[k]) for k in METRICS))
                for r in csv.DictReader(source)}


def team_features(lineup, profiles):
    features = []
    for role in ("bat", "bowl"):
        group = [(weight, profiles[name][1]) for name, weight in lineup
                 if profiles[name][0] == role and weight > 0]
        total = sum(weight for weight, _ in group)
        if not total:
            raise ValueError("Assign a positive workload to each discipline.")
        for column in (0, 1):
            events = sum(weight / rates[column] for weight, rates in group)
            features.append(round(total / events, 2))
        dots = sum(weight * rates[2] for weight, rates in group)
        features.append(round(dots / total, 2))
    return features


def load_forest():
    with gzip.open(ROOT / "forest.json.gz", "rt") as source:
        return json.load(source)


def predict(features, forest):
    # scikit-learn casts prediction inputs to float32 before traversing trees.
    values = unpack("6f", pack("6f", *features))
    predictions = []
    for tree in forest:
        index = 0
        while True:
            left, right, feature, threshold_or_value = tree[index]
            if left == -1:
                predictions.append(threshold_or_value)
                break
            index = left if values[feature] <= threshold_or_value else right
    return sum(predictions) / len(predictions)
