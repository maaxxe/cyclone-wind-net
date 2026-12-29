import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

RAW = Path("data/raw")
PREFIXE = "nasa_tropical_storm_competition_train"

def index():
    lignes = []
    for src in sorted((RAW / f"{PREFIXE}_source").glob(f"{PREFIXE}_source_*")):
        nom = src.name.replace("_source_", "_labels_")
        feat = json.loads((src / "features.json").read_text())
        lab = json.loads((RAW / f"{PREFIXE}_labels" / nom / "labels.json").read_text())
        lignes.append({
            "image": str(src / "image.jpg"),
            "storm_id": feat["storm_id"],
            "relative_time": int(feat["relative_time"]),
            "wind_speed": int(lab["wind_speed"]),
        })
    return pd.DataFrame(lignes)

def couper(d, taille):
    g = GroupShuffleSplit(n_splits=1, test_size=taille, random_state=42)
    a, b = next(g.split(d, groups=d["storm_id"]))
    return d.iloc[a], d.iloc[b]

def main():
    df = index()
    assert len(df), "Aucune image trouvée : vérifie les chemins"
    train, reste = couper(df, 0.30)
    val, test = couper(reste, 0.50)
    Path("splits").mkdir(exist_ok=True)
    for nom, d in [("train", train), ("val", val), ("test", test)]:
        d.to_csv(f"splits/{nom}.csv", index=False)
        print(nom, len(d), "images,", d["storm_id"].nunique(), "tempêtes")

if __name__ == "__main__":
    main()