"""Étude complémentaire des époques, sans modification des modèles de test.

Exemples (entraînements longs, à ne pas relancer pour le rendu) :
    uv run python -m projet.etude_epochs --epochs 25
    uv run python -m projet.etude_epochs --epochs 50
"""
import argparse
from pathlib import Path
import torch
from outils import tp_utils as tp


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, choices=(25, 50), required=True)
    args = parser.parse_args()
    # Même jeu d'entraînement et résolution que les quatre YOLO initiaux.
    config = tp.DONNEES / "NEU_YOLO_rare_augmente" / "config.yaml"
    if not config.is_file():
        raise FileNotFoundError("Préparer d'abord avec uv run python -m projet.main --prepare")
    torch.set_num_threads(8)
    modele = tp.charger_yolo("yolov8n.pt")
    dossier = Path("projet/sorties/etude_epochs").resolve()
    modele.train(
        data=str(config), epochs=args.epochs,
        patience=6 if args.epochs == 25 else 8,
        imgsz=256, batch=8, device="cpu", workers=0,
        seed=0, deterministic=True, warmup_epochs=1, close_mosaic=3,
        plots=True, project=str(dossier), name=f"rare_augmente_{args.epochs}",
        exist_ok=False,
    )
    # Aucun checkpoint n'est copié dans projet/modeles : les résultats de test
    # déjà figés restent associés au budget commun de 12 époques.
    print("Résultats de l'étude :", modele.trainer.save_dir)


if __name__ == "__main__":
    main()
