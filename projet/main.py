"""Entrée unique du projet Usine 4.0, à lancer à la racine.
uv run python -m projet.main --prepare  : contrôle/prépare les données
uv run python -m projet.main --train    : entraîne, règle sur validation, sauvegarde
uv run python -m projet.main            : reproduit les résultats finaux avec les poids fournis
"""
import argparse
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path
import yaml
from outils import tp_utils as tp

ROOT = Path(__file__).resolve().parent.parent
MODELES = ROOT / "projet" / "modeles"
JEUX = ("NEU_YOLO_projet", "NEU_YOLO_rare", "NEU_YOLO_rare_equilibre")


def configurer(cible):
    # Le chemin absolu est recalculé après chaque clonage.
    config = cible / "config.yaml"
    contenu = yaml.safe_load(config.read_text(encoding="utf-8"))
    contenu["path"] = cible.as_posix()
    config.write_text(yaml.safe_dump(contenu, sort_keys=False), encoding="utf-8")


def verifier(cible, parties):
    """Contrôler exactement les identifiants, pas uniquement les effectifs."""
    for split in ("train", "val", "test"):
        ids = {k for k, v in parties.items() if v == split}
        labels = {p.stem for p in (cible/"labels"/split).glob("*.txt")}
        images = {p.stem for p in (cible/"images"/split).glob("*.jpg")}
        if ids != labels or ids != images:
            raise RuntimeError(f"Jeu incompatible : {cible.name}/{split} ; attendu {len(ids)}, "
                               f"images {len(images)}, labels {len(labels)}. "
                               "Vérifier ou déplacer ce dossier généré, puis relancer.")
        if any(not f.read_text().strip() for f in (cible/"labels"/split).glob("*.txt")):
            raise RuntimeError(f"Annotation vide dans {cible}/{split}")
        print(f"{cible.name}/{split}: {len(ids)} images", flush=True)
    configurer(cible)


def convertir(cible, parties):
    if not cible.exists():
        tp.voc_vers_yolo(tp.DONNEES/"NEU", cible, tp.NEU_CLASSES, parties=parties)
    verifier(cible, parties)


def preparer():
    print("Preparation du decoupage commun NEU-DET", flush=True)
    parties = tp.decoupage_neu()
    assert len(parties) == 1800, len(parties)
    complet = tp.DONNEES / JEUX[0]
    convertir(complet, parties)
    # La restriction à 15 originaux s'applique exclusivement au train.
    indice = tp.NEU_CLASSES.index("scratches")
    candidats = sorted(f.stem for f in (complet/"labels"/"train").glob("*.txt")
                       if any(int(l.split()[0]) == indice
                              for l in f.read_text().splitlines() if l.strip()))
    assert len(candidats) == 180, len(candidats)
    gardees = set(random.Random(0).sample(candidats, 15))
    parties_rare = {k: v for k, v in parties.items()
                    if k not in candidats or k in gardees}
    rare = tp.DONNEES / JEUX[1]
    convertir(rare, parties_rare)
    assert sum(v == "train" for v in parties_rare.values()) == 915
    # Augmenter la fréquence, sans ajouter de nouveaux originaux.
    equilibre = tp.DONNEES / JEUX[2]
    parties_eq = dict(parties_rare)
    for identifiant in sorted(gardees):
        for i in range(5):
            parties_eq[f"{identifiant}_rep{i}"] = "train"
    if not equilibre.exists():
        shutil.copytree(rare, equilibre, ignore=shutil.ignore_patterns("*.cache"))
        for identifiant in sorted(gardees):
            for i in range(5):
                nom = f"{identifiant}_rep{i}"
                shutil.copy2(rare/"images"/"train"/f"{identifiant}.jpg",
                             equilibre/"images"/"train"/f"{nom}.jpg")
                shutil.copy2(rare/"labels"/"train"/f"{identifiant}.txt",
                             equilibre/"labels"/"train"/f"{nom}.txt")
    verifier(equilibre, parties_eq)
    print("Classe rare :", sorted(gardees))
    lancer("projet.preparer_augmentation")
    tp.charger_skab()
    print("SKAB disponible", flush=True)


def lancer(module, *arguments):
    print(f"Execution : {module} {' '.join(arguments)}", flush=True)
    subprocess.run([sys.executable, "-m", module, *arguments], cwd=ROOT, check=True)


def verifier_poids():
    attendus = [
        "yolo_complet.pt", "yolo_rare.pt", "yolo_rare_equilibre.pt", "yolo_rare_augmente.pt",
        "classique_complet.joblib", "classique_rare.joblib",
        "inspection_seuils_yolo.json", "skab_ae.pt", "skab_classiques.joblib",
    ]
    manquants = [f for f in attendus if not (MODELES/f).is_file()]
    if manquants:
        raise FileNotFoundError("Sauvegardes absentes dans projet/modeles : "
                                + ", ".join(manquants) +
                                ". Télécharger/extracter les sauvegardes indiquées dans le README.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    groupe = parser.add_mutually_exclusive_group()
    groupe.add_argument("--prepare", action="store_true", help="Préparer les données, aucun entraînement/test")
    groupe.add_argument("--train", action="store_true", help="Refaire les entraînements et la validation (long)")
    args = parser.parse_args()
    debut = time.perf_counter()
    preparer()
    if args.train:
        lancer("projet.entrainer_comparaison")
        lancer("projet.preparer_augmentation", "--train")
        lancer("projet.inspection", "--train-classique")
        lancer("projet.inspection", "--validation-yolo")
        lancer("projet.maintenance", "--train")
    elif not args.prepare:
        verifier_poids()
        # Modèles et seuils déjà figés : reproduction des résultats de test.
        lancer("projet.inspection", "--test")
        lancer("projet.maintenance", "--test")
    print(f"Duree totale : {(time.perf_counter()-debut)/60:.2f} min", flush=True)


if __name__ == "__main__":
    main()
