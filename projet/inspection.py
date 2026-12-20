"""Inspection NEU : rÃ©fÃ©rence classique, mesures communes, seuil coÃ»t.
--train-classique : ajuste les SVM et seuils, sans test.
--validation-yolo : Ã©value les trois poids YOLO et choisit leurs seuils.
--test : mesure finale de tous les modÃ¨les dÃ©jÃ  figÃ©s.
"""
import os
for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[var] = "2"
import argparse
import json
from pathlib import Path
from time import perf_counter
from collections import defaultdict
import joblib
import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage as ndi
from scipy.special import expit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

CLASSES = ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"]
DATA = Path("donnees")
MODELES = Path("projet/modeles")
SORTIES = Path("projet/sorties/inspection")
JEUX = {"complet": "NEU_YOLO_projet", "rare": "NEU_YOLO_rare",
        "rare_equilibre": "NEU_YOLO_rare_equilibre", "rare_augmente": "NEU_YOLO_rare_augmente"}
COUT_FN, COUT_FP = 10, 1
SEUILS = np.unique(np.r_[0.0, np.linspace(0.05, .95, 19), .97, .99, 1.0])
IOUS = np.linspace(.5, .95, 10)


def iou(a, b):
    """BoÃ®te xyxy normalisÃ©e versus N boÃ®tes."""
    b = np.asarray(b, dtype=float).reshape(-1, 4)
    if not len(b):
        return np.empty(0)
    a = np.asarray(a)
    inter = np.maximum(0, np.minimum(a[2:], b[:, 2:]) - np.maximum(a[:2], b[:, :2])).prod(1)
    aire = np.maximum(a[2:]-a[:2], 0).prod()
    aires = np.maximum(b[:, 2:]-b[:, :2], 0).prod(1)
    return inter / np.maximum(aire + aires - inter, 1e-12)


def charger(jeu, split):
    """Les labels YOLO sont les vÃ©ritÃ©s terrain. Aucun changement de split."""
    racine = DATA / JEUX[jeu]
    fichiers = sorted((racine/"images"/split).glob("*.jpg"))
    assert fichiers, f"Images absentes : {racine}, {split}"
    verites = {}
    for p in fichiers:
        lignes = (racine/"labels"/split/(p.stem+".txt")).read_text().splitlines()
        objets = set()  # supprimer les lignes exactement dupliquÃ©es
        for ligne in lignes:
            if not ligne.strip():
                continue
            c, x, y, w, h = map(float, ligne.split())
            objets.add((int(c), max(0, x-w/2), max(0, y-h/2),
                        min(1, x+w/2), min(1, y+h/2)))
        assert objets, p
        verites[p.stem] = sorted(objets)
    return fichiers, verites


def image_grise(p):
    with Image.open(p) as im:
        return np.asarray(im.convert("L"), dtype=np.float32)


def propositions(im, percentile):
    """RÃ©gions Ã  fort contraste local, complÃ©tÃ©es par quelques fenÃªtres fixes."""
    h, w = im.shape
    residu = np.abs(im - ndi.gaussian_filter(im, 3))
    gy, gx = np.gradient(im)
    carte = residu + 0.30 * np.hypot(gx, gy)
    masque = carte >= np.percentile(carte, percentile)
    masque = ndi.binary_closing(masque, iterations=4)
    masque = ndi.binary_dilation(masque, iterations=3)
    etiquettes, _ = ndi.label(masque)
    regions = []
    for sl in ndi.find_objects(etiquettes):
        if sl is None:
            continue
        y, x = sl
        if (y.stop-y.start)*(x.stop-x.start) < 70:
            continue
        regions.append((max(0,(x.start-8)/w), max(0,(y.start-8)/h),
                        min(1,(x.stop+8)/w), min(1,(y.stop+8)/h)))
    regions.sort(key=lambda b: (b[2]-b[0])*(b[3]-b[1]), reverse=True)
    # Couvrir aussi les dÃ©fauts diffus ou trÃ¨s allongÃ©s.
    fixes = [(0,0,1,1), (.1,.1,.9,.9)]
    fixes += [(x,y,x+.6,y+.6) for x in (0,.4) for y in (0,.4)]
    fixes += [(0,y,1,y+.5) for y in (0,.25,.5)]
    fixes += [(x,0,x+.5,1) for x in (0,.25,.5)]
    return list(dict.fromkeys(regions[:16] + fixes))


def features(im, boite):
    """HOG sur une vignette 32x32, histogramme gris et gÃ©omÃ©trie."""
    h, w = im.shape
    x1, y1, x2, y2 = boite
    x1, x2 = int(np.floor(x1*w)), int(np.ceil(x2*w))
    y1, y2 = int(np.floor(y1*h)), int(np.ceil(y2*h))
    crop = im[max(0,y1):min(h,y2), max(0,x1):min(w,x2)]
    if not crop.size:
        crop = im
    r = np.asarray(Image.fromarray(crop.astype(np.uint8)).resize((32,32)),
                   dtype=np.float32)/255
    gy, gx = np.gradient(r)
    mag = np.hypot(gx, gy)
    bins = np.minimum((np.mod(np.arctan2(gy,gx), np.pi)*9/np.pi).astype(int),8)
    hog = []
    for y in range(0,32,8):
        for x in range(0,32,8):
            b = bins[y:y+8,x:x+8].ravel()
            poids = mag[y:y+8,x:x+8].ravel()
            hist = np.bincount(b, weights=poids, minlength=9)
            hog.extend(hist / (np.linalg.norm(hist)+1e-6))
    gris = np.histogram(r, bins=16, range=(0,1))[0]/r.size
    return np.r_[hog, gris, r.mean(), r.std(), (x2-x1)/w, (y2-y1)/h].astype(np.float32)


def exemples_train(fichiers, verites):
    X, y = [], []
    for p in fichiers:
        im = image_grise(p)
        objets = verites[p.stem]
        for c, *b in objets:
            X.append(features(im, b))
            y.append(c)
        vrais = [o[1:] for o in objets]
        # Le fond est appris sur rÃ©gions ne recouvrant presque aucun dÃ©faut.
        negatives = [b for b in propositions(im, 85) if iou(b,vrais).max(initial=0)<.1]
        for b in negatives[:2]:
            X.append(features(im,b))
            y.append(-1)
    return np.asarray(X), np.asarray(y)


def pre_calcul(fichiers, percentile):
    sorties = []
    for p in fichiers:
        im = image_grise(p)
        boites = propositions(im, percentile)
        sorties.append((p.stem, np.asarray(boites), np.stack([features(im,b) for b in boites])))
    return sorties


def nms(predictions, seuil=.7):
    ordre = sorted(predictions, key=lambda a:a[1], reverse=True)
    gardees = []
    for p in ordre:
        comparables = [q[2] for q in gardees if q[0]==p[0]]
        if iou(p[2], comparables).max(initial=0) <= seuil:
            gardees.append(p)
    return gardees


def predire_classique(modele, pre):
    resultats = []
    for identifiant, boites, X in pre:
        marges = modele.decision_function(X)
        choix = marges.argmax(1)
        classes = modele.classes_[choix]
        # Score monotone de marge, pas une probabilitÃ© calibrÃ©e.
        scores = expit(marges.max(1))
        candidats = [(int(c),float(s),tuple(b)) for c,s,b in zip(classes,scores,boites) if c!=-1]
        resultats.extend((identifiant,c,s,b) for c,s,b in nms(candidats))
    return resultats


def apparier(predictions, verites, classe, seuil_iou):
    objets = {k:np.asarray([o[1:] for o in v if o[0]==classe]).reshape(-1,4)
              for k,v in verites.items()}
    libres = {k:np.ones(len(v),dtype=bool) for k,v in objets.items()}
    n = sum(len(v) for v in objets.values())
    ordre = sorted((p for p in predictions if p[1]==classe), key=lambda p:p[2], reverse=True)
    vrais, scores = [], []
    for identifiant,c,s,b in ordre:
        ov = iou(b,objets[identifiant])
        disponibles = libres[identifiant]
        ov = np.where(disponibles,ov,-1)
        j = int(np.argmax(ov)) if len(ov) else -1
        trouve = j>=0 and ov[j]>=seuil_iou
        if trouve:
            libres[identifiant][j] = False
        vrais.append(trouve)
        scores.append(s)
    return np.asarray(scores), np.asarray(vrais,dtype=int), n


def ap_101(tp, n):
    if n==0:
        return np.nan
    if not len(tp):
        return 0.0
    cumul = np.cumsum(tp)
    rappel = cumul/n
    precision = cumul/np.arange(1,len(tp)+1)
    enveloppe = np.maximum.accumulate(precision[::-1])[::-1]
    return np.mean([enveloppe[rappel>=r].max(initial=0) for r in np.linspace(0,1,101)])


def calculer(predictions, verites):
    """Les mÃªmes IoU, appariements et AP pour les mÃ©thodes classiques et YOLO."""
    lignes = []
    for c,nom in enumerate(CLASSES):
        scores,vrais,n = apparier(predictions,verites,c,.5)
        ap = [ap_101(vrais,n)]
        for t in IOUS[1:]:
            _,tp,n2 = apparier(predictions,verites,c,t)
            ap.append(ap_101(tp,n2))
        lignes.append((nom,scores,vrais,n,ap[0],np.nanmean(ap)))
    return lignes


def au_seuil(calculs, seuil):
    lignes = []
    for nom,scores,vrais,n,ap50,ap5095 in calculs:
        selection = scores>=seuil
        tp = int(vrais[selection].sum())
        fp = int(selection.sum()-tp)
        fn = n-tp
        p = tp/max(1,tp+fp)
        r = tp/max(1,tp+fn)
        lignes.append(dict(classe=nom,TP=tp,FP=fp,FN=fn,precision=p,rappel=r,
                           F1=2*p*r/max(1e-12,p+r),AP50=ap50,AP50_95=ap5095))
    detail = pd.DataFrame(lignes)
    tp,fp,fn = (int(detail[k].sum()) for k in ("TP","FP","FN"))
    p,r = tp/max(1,tp+fp),tp/max(1,tp+fn)
    resume = dict(seuil=float(seuil),mAP50=detail.AP50.mean(),
                  mAP50_95=detail.AP50_95.mean(),precision=p,rappel=r,
                  F1=2*p*r/max(1e-12,p+r),TP=tp,FP=fp,FN=fn,
                  cout=COUT_FN*fn+COUT_FP*fp)
    return resume, detail


def choisir_seuil(calculs):
    choix = [au_seuil(calculs,s) for s in SEUILS]
    return min(choix, key=lambda r:(r[0]["cout"],r[0]["FN"],r[0]["FP"]))


def entrainer_classique():
    traces,resumes,details=[],[],[]
    for jeu in ("complet","rare"):
        tr,ytr = charger(jeu,"train")
        va,yva = charger(jeu,"val")
        debut=perf_counter()
        X,Y=exemples_train(tr,ytr)
        print(f"{jeu}: {len(X)} regions train, classes {np.unique(Y)}",flush=True)
        pre={q:pre_calcul(va,q) for q in (85,93)}
        meilleur=None
        for C in (.1,1.0):
            modele=make_pipeline(StandardScaler(),LinearSVC(C=C,max_iter=5000,random_state=0))
            modele.fit(X,Y)
            for q in (85,93):
                pred=predire_classique(modele,pre[q])
                resume,detail=choisir_seuil(calculer(pred,yva))
                nom=f"classique_{jeu}"
                traces.append(dict(resume,modele=nom,C=C,percentile=q))
                cle=(resume["cout"],-resume["mAP50"])
                if meilleur is None or cle<meilleur[0]:
                    meilleur=(cle,modele,q,C,resume,detail)
        _,modele,q,C,resume,detail=meilleur
        nom=f"classique_{jeu}"
        joblib.dump({"model":modele,"percentile":q,"C":C,"seuil":resume["seuil"]},
                    MODELES/f"{nom}.joblib")
        resumes.append(dict(resume,modele=nom,C=C,percentile=q,
                            duree_entrainement_s=perf_counter()-debut))
        details.append(detail.assign(modele=nom))
        print(resumes[-1],flush=True)
    pd.DataFrame(traces).to_csv(SORTIES/"validation_classique_reglages.csv",index=False)
    pd.DataFrame(resumes).to_csv(SORTIES/"validation_classique_resume.csv",index=False)
    pd.concat(details).to_csv(SORTIES/"validation_classique_classes.csv",index=False)


def yolo_predictions(nom,fichiers):
    import torch
    from ultralytics import YOLO
    torch.set_num_threads(2)
    modele=YOLO(str(MODELES/f"yolo_{nom}.pt"))
    pred=[]
    for r in modele.predict([str(p) for p in fichiers],device="cpu",imgsz=256,
                            conf=.001,iou=.7,verbose=False,stream=True):
        h,w=r.orig_shape
        boites=r.boxes.xyxy.cpu().numpy()/np.array([w,h,w,h])
        scores=r.boxes.conf.cpu().numpy()
        classes=r.boxes.cls.cpu().numpy().astype(int)
        identifiant=Path(r.path).stem
        pred.extend((identifiant,int(c),float(s),tuple(b)) for b,s,c in zip(boites,scores,classes))
    return pred


def validation_yolo():
    fichiers,verites=charger("complet","val")
    resumes,details=[],[]
    seuils={}
    for nom in JEUX:
        debut=perf_counter()
        pred=yolo_predictions(nom,fichiers)
        duree=perf_counter()-debut
        resume,detail=choisir_seuil(calculer(pred,verites))
        seuils[nom]=resume["seuil"]
        resumes.append(dict(resume,modele=f"yolo_{nom}",ms_image=1000*duree/len(fichiers)))
        details.append(detail.assign(modele=f"yolo_{nom}"))
        print(resumes[-1],flush=True)
    (MODELES/"inspection_seuils_yolo.json").write_text(json.dumps(seuils,indent=2))
    pd.DataFrame(resumes).to_csv(SORTIES/"validation_yolo_resume.csv",index=False)
    pd.concat(details).to_csv(SORTIES/"validation_yolo_classes.csv",index=False)


def test_final():
    fichiers,verites=charger("complet","test")
    resumes,details=[],[]
    for jeu in ("complet","rare"):
        nom=f"classique_{jeu}"
        a=joblib.load(MODELES/f"{nom}.joblib")
        debut=perf_counter()
        pred=predire_classique(a["model"],pre_calcul(fichiers,a["percentile"]))
        duree=perf_counter()-debut
        resume,detail=au_seuil(calculer(pred,verites),a["seuil"])
        resumes.append(dict(resume,modele=nom,ms_image=1000*duree/len(fichiers)))
        details.append(detail.assign(modele=nom))
        print(resumes[-1],flush=True)
    seuils=json.loads((MODELES/"inspection_seuils_yolo.json").read_text())
    for nom in JEUX:
        debut=perf_counter()
        pred=yolo_predictions(nom,fichiers)
        duree=perf_counter()-debut
        resume,detail=au_seuil(calculer(pred,verites),seuils[nom])
        resumes.append(dict(resume,modele=f"yolo_{nom}",ms_image=1000*duree/len(fichiers)))
        details.append(detail.assign(modele=f"yolo_{nom}"))
        print(resumes[-1],flush=True)
    pd.DataFrame(resumes).to_csv(SORTIES/"test_resume.csv",index=False)
    pd.concat(details).to_csv(SORTIES/"test_classes.csv",index=False)


def main():
    parser=argparse.ArgumentParser()
    actions=parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--train-classique",action="store_true")
    actions.add_argument("--validation-yolo",action="store_true")
    actions.add_argument("--test",action="store_true")
    args=parser.parse_args()
    MODELES.mkdir(parents=True,exist_ok=True)
    SORTIES.mkdir(parents=True,exist_ok=True)
    assert np.isclose(iou((0,0,1,1),[(0,0,1,1)])[0],1)
    assert np.isclose(iou((0,0,.5,1),[(.5,0,1,1)])[0],0)
    if args.train_classique:
        entrainer_classique()
    elif args.validation_yolo:
        validation_yolo()
    else:
        test_final()


if __name__=="__main__":
    main()

