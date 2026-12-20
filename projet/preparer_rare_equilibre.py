from outils import tp_utils as tp
import shutil
import yaml
source = tp.DONNEES / "NEU_YOLO_rare"
cible = tp.DONNEES / "NEU_YOLO_rare_equilibre"
shutil.copytree(source, cible, ignore=shutil.ignore_patterns("*.cache"))
classe = tp.NEU_CLASSES.index("scratches")
labels = cible / "labels" / "train"
images = cible / "images" / "train"
rares = [f for f in labels.glob("*.txt") if any(int(l.split()[0]) == classe for l in f.read_text().splitlines() if l.strip())]
assert len(rares) == 15
for f in rares:
    for i in range(5):
        nom = f"{f.stem}_rep{i}"
        shutil.copy2(f, labels / f"{nom}.txt")
        shutil.copy2(images / f"{f.stem}.jpg", images / f"{nom}.jpg")
config = yaml.safe_load((cible / "config.yaml").read_text())
config["path"] = cible.as_posix()
(cible / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
print("Train reequilibre :", len(list(labels.glob("*.txt"))))
