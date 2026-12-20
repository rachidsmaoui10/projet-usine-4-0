from outils import tp_utils as tp
import random
parties = tp.decoupage_neu()
classe = tp.NEU_CLASSES.index("scratches")
labels = tp.DONNEES / "NEU_YOLO_projet" / "labels" / "train"
candidats = sorted(f.stem for f in labels.glob("*.txt") if any(int(l.split()[0]) == classe for l in f.read_text().splitlines() if l.strip()))
gardees = set(random.Random(0).sample(candidats, 15))
for nom in candidats:
    if nom not in gardees:
        parties.pop(nom)
cible = tp.DONNEES / "NEU_YOLO_rare"
assert not cible.exists(), "Le dossier cible existe deja"
tp.voc_vers_yolo(tp.DONNEES / "NEU", cible, tp.NEU_CLASSES, parties=parties)
print("Images rares initiales :", len(candidats))
print("Images rares conservees :", len(gardees))
print("Identifiants :", sorted(gardees))
