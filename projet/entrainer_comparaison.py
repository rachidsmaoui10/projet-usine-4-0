from outils import tp_utils as tp
from pathlib import Path
from time import perf_counter
import shutil
import torch
torch.set_num_threads(8)
sorties = Path("projet/sorties/yolo").resolve()
poids = Path("projet/modeles").resolve()
poids.mkdir(parents=True, exist_ok=True)
experiences = [("complet", "NEU_YOLO_projet"), ("rare", "NEU_YOLO_rare"), ("rare_equilibre", "NEU_YOLO_rare_equilibre")]
for nom, jeu in experiences:
    print("DEBUT EXPERIENCE :", nom)
    debut = perf_counter()
    modele = tp.charger_yolo("yolov8n.pt")
    modele.train(data=str(tp.DONNEES / jeu / "config.yaml"), epochs=12, imgsz=256, batch=8, device="cpu", workers=0, seed=0, warmup_epochs=1, close_mosaic=3, plots=False, project=str(sorties), name=nom)
    shutil.copy2(Path(modele.trainer.save_dir) / "weights" / "best.pt", poids / f"yolo_{nom}.pt")
    print("FIN EXPERIENCE :", nom, "Duree minutes :", (perf_counter()-debut)/60)
