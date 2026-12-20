from outils import tp_utils as tp
import torch
from time import perf_counter
torch.set_num_threads(8)
modele = tp.charger_yolo("yolov8n.pt")
debut = perf_counter()
modele.train(data=str(tp.DONNEES / "NEU_YOLO_projet" / "config.yaml"), epochs=3, imgsz=256, batch=8, device="cpu", workers=0, seed=0, plots=False, project="projet/sorties", name="neu_complet")
print("Duree en minutes :", (perf_counter()-debut)/60)
