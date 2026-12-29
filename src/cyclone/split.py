import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

RAW = Path("data/raw")
PREFIXES = (
    "nasa_tropical_storm_competition_train",
    "nasa_tropical_storm_competition_test",
)

def index():
    lignes = []
    for prefixe in PREFIXES:
        source_dir = RAW / f"{prefixe}_source"
        labels_dir = RAW / f"{prefixe}_labels"
        for src in sorted(source_dir.glob(f"{prefixe}_source_*")):
            if not src.is_dir():
                continue

            nom = src.name.replace("_source_", "_labels_", 1)
            image = src / "image.jpg"
            features = src / "features.json"
            labels = labels_dir / nom / "labels.json"
            # Les entrées d'index doivent toutes être exploitables pour
            # l'apprentissage supervisé : ne pas masquer une annotation absente.
            if not (image.is_file() and features.is_file() and labels.is_file()):
                raise FileNotFoundError(
                    f"Données incomplètes pour {src.name}: "
                    f"image={image.is_file()}, features={features.is_file()}, "
                    f"labels={labels.is_file()}"
                )

            feat = json.loads(features.read_text())
            lab = json.loads(labels.read_text())
            lignes.append({
                "image": str(image),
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
    print("Images annotées indexées :", len(df))
    train, reste = couper(df, 0.30)
    val, test = couper(reste, 0.50)
    Path("splits").mkdir(exist_ok=True)
    for nom, d in [("train", train), ("val", val), ("test", test)]:
        d.to_csv(f"splits/{nom}.csv", index=False)
        print(nom, len(d), "images,", d["storm_id"].nunique(), "tempêtes")

if __name__ == "__main__":
    main()
