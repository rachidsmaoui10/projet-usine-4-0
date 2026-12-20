"""Deuxième solution rare : 5 dérivations déterministes de chaque original.
Seuls les 15 originaux d'entraînement sont transformés ; val/test inchangés.
"""
import argparse
from pathlib import Path
import shutil
import yaml
from PIL import Image, ImageEnhance
from outils import tp_utils as tp

VARIANTES = {
    "rot90": (Image.Transpose.ROTATE_90, lambda x,y,w,h: (y,1-x,h,w)),
    "rot180": (Image.Transpose.ROTATE_180, lambda x,y,w,h: (1-x,1-y,w,h)),
    "rot270": (Image.Transpose.ROTATE_270, lambda x,y,w,h: (1-y,x,h,w)),
    "flipv": (Image.Transpose.FLIP_TOP_BOTTOM, lambda x,y,w,h: (x,1-y,w,h)),
    "contraste": (None, lambda x,y,w,h: (x,y,w,h)),
}


def preparer():
    source = tp.DONNEES / "NEU_YOLO_rare"
    cible = tp.DONNEES / "NEU_YOLO_rare_augmente"
    classe = tp.NEU_CLASSES.index("scratches")
    rares = sorted(f for f in (source/"labels"/"train").glob("*.txt")
                   if any(int(l.split()[0]) == classe
                          for l in f.read_text().splitlines() if l.strip()))
    assert len(rares) == 15
    nouveaux = {f"{p.stem}_{nom}" for p in rares for nom in VARIANTES}
    if not cible.exists():
        shutil.copytree(source, cible, ignore=shutil.ignore_patterns("*.cache"))
        for f in rares:
            with Image.open(source/"images"/"train"/f"{f.stem}.jpg") as im:
                im = im.convert("RGB")
                for nom,(transfo,boites) in VARIANTES.items():
                    nom_fichier = f"{f.stem}_{nom}"
                    image = im.transpose(transfo) if transfo is not None else ImageEnhance.Contrast(im).enhance(1.15)
                    image.save(cible/"images"/"train"/f"{nom_fichier}.jpg", quality=95)
                    lignes = []
                    for l in f.read_text().splitlines():
                        if not l.strip():
                            continue
                        c,x,y,w,h = map(float,l.split())
                        xn,yn,wn,hn = boites(x,y,w,h)
                        assert 0 <= xn <= 1 and 0 <= yn <= 1 and 0 < wn <= 1 and 0 < hn <= 1
                        lignes.append(f"{int(c)} {xn:.6f} {yn:.6f} {wn:.6f} {hn:.6f}")
                    (cible/"labels"/"train"/f"{nom_fichier}.txt").write_text("\n".join(lignes))
    for split in ("train","val","test"):
        attendus = {p.stem for p in (source/"labels"/split).glob("*.txt")}
        if split == "train":
            attendus |= nouveaux
        assert {p.stem for p in (cible/"labels"/split).glob("*.txt")} == attendus
        assert {p.stem for p in (cible/"images"/split).glob("*.jpg")} == attendus
        print(f"Augmente/{split}: {len(attendus)}",flush=True)
    config = cible/"config.yaml"
    contenu = yaml.safe_load(config.read_text(encoding="utf-8"))
    contenu["path"] = cible.as_posix()
    config.write_text(yaml.safe_dump(contenu,sort_keys=False),encoding="utf-8")
    print("15 originaux, 75 derives : rotations, miroir vertical, contraste.")
    return config


def entrainer(config):
    import torch
    from time import perf_counter
    torch.set_num_threads(8)
    debut = perf_counter()
    modele = tp.charger_yolo("yolov8n.pt")
    sorties = Path("projet/sorties/yolo").resolve()
    poids = Path("projet/modeles").resolve()
    poids.mkdir(parents=True,exist_ok=True)
    modele.train(data=str(config), epochs=12, imgsz=256, batch=8, device="cpu",
                 workers=0, seed=0, warmup_epochs=1, close_mosaic=3,
                 plots=False, project=str(sorties), name="rare_augmente")
    shutil.copy2(Path(modele.trainer.save_dir)/"weights"/"best.pt",poids/"yolo_rare_augmente.pt")
    print("Duree augmentation :", (perf_counter()-debut)/60, "minutes")


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--train",action="store_true")
    args=p.parse_args()
    chemin=preparer()
    if args.train:
        entrainer(chemin)
