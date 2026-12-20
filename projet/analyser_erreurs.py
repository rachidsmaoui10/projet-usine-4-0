"""Illustrations des erreurs sur validation, sans recalibrer ni revoir le test.
Les tableaux de test déjà produits restent la source de l'évaluation finale.
"""
from collections import defaultdict
import json

import pandas as pd
from PIL import Image, ImageDraw

from projet import inspection as ins


def panneau(path, objets, predictions, titre, bilan, destination):
    """Deux vues séparées facilitent la comparaison des vraies boîtes et prédictions."""
    taille = 400
    image = Image.open(path).convert("RGB").resize((taille, taille))
    planche = Image.new("RGB", (2 * taille + 30, taille + 105), "white")
    d = ImageDraw.Draw(planche)
    d.text((10, 8), titre, fill="black")
    d.text((10, 26), bilan, fill="black")
    for x, texte, couleur, boxes in [
        (10, "Annotations (verite terrain)", "#008a40",
         [(o[0], None, o[1:]) for o in objets]),
        (taille + 20, "Predictions au seuil fige", "#db451b",
         [(p[1], p[2], p[3]) for p in predictions]),
    ]:
        vue = image.copy()
        dv = ImageDraw.Draw(vue)
        for c, score, b in boxes:
            coords = tuple(max(0, min(taille - 1, round(v * taille))) for v in b)
            dv.rectangle(coords, outline=couleur, width=2)
            label = ins.CLASSES[c] if score is None else f"{ins.CLASSES[c]} {score:.2f}"
            dv.text((coords[0], max(0, coords[1] - 11)), label,
                    fill="white", stroke_width=2, stroke_fill="black")
        planche.paste(vue, (x, 65))
        d.text((x, 50), texte, fill="black")
    d.text((10, taille + 78), "Validation NEU-DET ; IoU >= 0.50 ; aucun reglage sur le test.",
           fill="black")
    planche.save(destination)


def main():
    nom = "rare_augmente"  # Choisi sur le coût de validation, avant lecture du test.
    seuil = json.loads((ins.MODELES / "inspection_seuils_yolo.json").read_text())[nom]
    fichiers, verites = ins.charger("complet", "val")
    par_image = defaultdict(list)
    for p in ins.yolo_predictions(nom, fichiers):
        if p[2] >= seuil:
            par_image[p[0]].append(p)
    lignes = []
    for path in fichiers:
        ident = path.stem
        pred = par_image[ident]
        tp = fp = fn = rare_fn = 0
        for classe in range(len(ins.CLASSES)):
            _, vrais, n = ins.apparier(pred, {ident: verites[ident]}, classe, .5)
            t = int(vrais.sum())
            tp += t
            fp += len(vrais) - t
            fn += n - t
            if ins.CLASSES[classe] == "scratches":
                rare_fn = n - t
        lignes.append(dict(image=ident, TP=tp, FP=fp, FN=fn, FN_scratches=rare_fn,
                           cout=ins.COUT_FN * fn + ins.COUT_FP * fp))
    tableau = pd.DataFrame(lignes)
    dossier = ins.SORTIES / "analyse_validation"
    dossier.mkdir(parents=True, exist_ok=True)
    tableau.to_csv(dossier / "erreurs_par_image.csv", index=False)
    chemins = {p.stem: p for p in fichiers}
    # Exemples illustratifs, pas une mesure de fréquence : celle-ci vient du CSV.
    choix = []
    for nom_cas, critere in [("defauts_manques", "FN"), ("fausses_detections", "FP"),
                             ("rayures_manquees", "FN_scratches")]:
        candidats = tableau[(tableau[critere] > 0) & (~tableau.image.isin(choix))]
        if not candidats.empty:
            ligne = candidats.sort_values([critere, "cout", "image"], ascending=[False, False, True]).iloc[0]
            ident = ligne.image
            choix.append(ident)
            bilan = f"TP={ligne.TP}, FP={ligne.FP}, FN={ligne.FN}, cout={ligne.cout}; seuil={seuil:.2f}"
            panneau(chemins[ident], verites[ident], par_image[ident],
                    f"{nom_cas} - {ident}", bilan, dossier / f"{nom_cas}.png")
            print(nom_cas, ident, bilan)
    print("Bilan validation :", tableau[["TP", "FP", "FN", "cout"]].sum().to_dict())
    print("Fichiers :", dossier.resolve())


if __name__ == "__main__":
    main()
