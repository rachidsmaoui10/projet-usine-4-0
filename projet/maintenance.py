"""SKAB : références classiques et autoencodeur, protocole train/val/test.

Lancer : uv run python -m projet.maintenance --train
Puis, seulement après gel du protocole : uv run python -m projet.maintenance --test
"""
import os
for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[variable] = "2"

import argparse
from pathlib import Path
from time import perf_counter
import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, precision_recall_fscore_support
from outils import tp_utils as tp

torch.set_num_threads(2)
SEED = 0
FENETRE, PAS = 32, 4
COUT_OUBLI, COUT_FAUSSE = 100, 5  # unités hypothétiques, à justifier
QUANTILES = [0.80, 0.85, 0.90, 0.95, 0.97, 0.98, 0.99, 0.995, 0.999, 1.0, 1.25, 1.5, 2.0, 3.0, 5.0, 10.0, 20.0, 30.0, 50.0, 100.0, 200.0, 500.0, 1000.0]
CAPTEURS = ["Accelerometer1RMS", "Accelerometer2RMS", "Current", "Pressure",
            "Temperature", "Thermocouple", "Voltage", "Volume Flow RateRMS"]
MODELES = Path("projet/modeles")
SORTIES = Path("projet/sorties/skab")


class Autoencodeur(nn.Module):
    """Fenêtre 8 x 32 -> code 8 x 8 -> reconstruction 8 x 32."""
    def __init__(self):
        super().__init__()
        self.encodeur = nn.Sequential(
            nn.Conv1d(8, 16, 5, stride=2, padding=2), nn.ReLU(),
            nn.Conv1d(16, 8, 5, stride=2, padding=2))
        self.decodeur = nn.Sequential(
            nn.ConvTranspose1d(8, 16, 4, stride=2, padding=1), nn.ReLU(),
            nn.ConvTranspose1d(16, 8, 4, stride=2, padding=1))

    def forward(self, x):
        return self.decodeur(self.encodeur(x))


def division(donnees):
    """Le test reste la seconde moitié des expériences de chaque groupe.
    Dans la première moitié, réserver des expériences entières à l'entraînement
    (préfixes normaux) et d'autres à la validation. Aucun chevauchement.
    """
    train, val, test = [], [], []
    for groupe in ("valve1", "valve2", "other"):
        series = donnees[groupe]
        milieu = len(series) // 2
        n_train = milieu // 2
        for i, df in enumerate(series):
            cible = train if i < n_train else (val if i < milieu else test)
            cible.append((f"{groupe}_{i+1:02d}", df))
    return train, val, test


def prefixes_normaux(series):
    """Au plus 400 mesures par expérience d'entraînement, avant anomalie."""
    prefixes = []
    for nom, df in series:
        d = df.sort_values("datetime").reset_index(drop=True)
        anomalies = np.flatnonzero(d["anomaly"].to_numpy().astype(bool))
        fin = min(400, int(anomalies[0]) if len(anomalies) else len(d))
        if fin >= FENETRE:
            assert not d.iloc[:fin]["anomaly"].astype(bool).any()
            prefixes.append(d.iloc[:fin].copy())
            print(f"Prefixe train {nom}: {fin} mesures normales", flush=True)
    if not prefixes:
        raise ValueError("Aucun prefixe normal d'entrainement disponible")
    return prefixes


def normaliser(df, moy, ecart):
    brut = df[CAPTEURS].astype(float).replace([np.inf, -np.inf], np.nan)
    # Utiliser uniquement le passé pour les valeurs manquantes ;
    # si aucune valeur précédente, utiliser la moyenne d'entraînement.
    brut = brut.ffill().fillna(pd.Series(moy, index=CAPTEURS))
    return ((brut.to_numpy() - moy) / ecart).astype(np.float32)


def fenetres(df, moy, ecart):
    x = normaliser(df, moy, ecart)
    if len(x) < FENETRE:
        raise ValueError("Experience trop courte")
    debuts = range(0, len(x) - FENETRE + 1, PAS)
    X = np.stack([x[i:i+FENETRE] for i in debuts])
    indices = np.arange(FENETRE - 1, len(x), PAS)
    return X, indices


def preparer_experiences(series, moy, ecart):
    resultat = []
    for identifiant, df in series:
        df = df.sort_values("datetime").reset_index(drop=True)
        assert not df["anomaly"].isna().any(), identifiant
        X, idx = fenetres(df, moy, ecart)
        y = df["anomaly"].to_numpy().astype(bool)
        dates = pd.to_datetime(df["datetime"])
        resultat.append((identifiant, X, idx, y, dates))
    return resultat


def plat(X):
    return X.reshape(len(X), -1)


def score(modele, famille, X):
    if famille == "ACP":
        a = plat(X)
        return ((a - modele.inverse_transform(modele.transform(a)))**2).mean(axis=1)
    if famille == "IF":
        return -modele.score_samples(plat(X))
    modele.eval()
    resultats = []
    with torch.no_grad():
        for lot in torch.from_numpy(X).split(128):
            entree = lot.transpose(1, 2)
            resultats.append(((modele(entree)-entree)**2).mean(dim=(1, 2)).numpy())
    return np.concatenate(resultats)


def intervalles(masque):
    """Intervalles contigus [début, fin) où le masque est vrai."""
    d = np.diff(np.r_[False, masque, False].astype(np.int8))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def evaluer(experiences, scores, seuil):
    lignes, labels_total, scores_total, predictions_total = [], [], [], []
    tous_delais = []
    for (nom, _, idx, y, dates), s in zip(experiences, scores):
        pred = s >= seuil
        cible = y[idx]
        erreurs = pred & ~cible
        delais, manques = [], 0
        evenements = intervalles(y)
        for debut, fin in evenements:
            alertes = idx[pred & (idx >= debut) & (idx < fin)]
            if len(alertes):
                delais.append((dates.iloc[int(alertes[0])] - dates.iloc[int(debut)]).total_seconds())
            else:
                manques += 1
        fausses = len(intervalles(erreurs))
        tous_delais.extend(delais)
        lignes.append({
            "experience": nom, "evenements": len(evenements),
            "manques": manques, "fausses_alertes": fausses,
            "points_faussement_alertes": int(erreurs.sum()),
            "points_normaux": int((~cible).sum()),
            "delais_secondes": ";".join(str(v) for v in delais),
            "delai_moyen_s": np.mean(delais) if delais else np.nan,
            "cout": COUT_OUBLI*manques + COUT_FAUSSE*(fausses + erreurs.sum()*PAS/FENETRE),
        })
        labels_total.extend(cible)
        scores_total.extend(s)
        predictions_total.extend(pred)
    details = pd.DataFrame(lignes)
    p, r, f1, _ = precision_recall_fscore_support(
        labels_total, predictions_total, average="binary", zero_division=0)
    resume = {
        "seuil": float(seuil), "precision_points": p, "rappel_points": r,
        "f1_points": f1, "AP_points": average_precision_score(labels_total, scores_total),
        "evenements": int(details.evenements.sum()),
        "manques": int(details.manques.sum()),
        "fausses_alertes": int(details.fausses_alertes.sum()),
        "points_faussement_alertes": int(details.points_faussement_alertes.sum()),
        "fraction_normale_alertee": details.points_faussement_alertes.sum()/max(1, details.points_normaux.sum()),
        "delai_moyen_s": np.mean(tous_delais) if tous_delais else np.nan,
        "cout": float(details.cout.sum()),
    }
    return resume, details


def entrainer_ae(X):
    torch.manual_seed(SEED)
    net = Autoencodeur()
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
    train = torch.from_numpy(X)
    for e in range(12):
        net.train()
        total = 0.0
        for indices in torch.randperm(len(train)).split(128):
            entree = train[indices].transpose(1, 2)
            opt.zero_grad()
            perte = nn.functional.mse_loss(net(entree), entree)
            perte.backward()
            opt.step()
            total += perte.item() * len(indices)
        print(f"AE epoque {e+1}/12, perte train = {total/len(train):.5f}", flush=True)
    return net


def entrainer(donnees, train, val):
    normal = donnees["anomaly-free"].sort_values("datetime").reset_index(drop=True)
    prefixes = prefixes_normaux(train)
    protocoles = {
        "A_enregistrement": [normal],
        "B_prefixes": prefixes,
        "AB_combines": [normal] + prefixes,
    }
    selection, tableau = {}, []
    for protocole, normaux in protocoles.items():
        mesures = pd.concat([df[CAPTEURS] for df in normaux], ignore_index=True)
        mesures = mesures.astype(float).replace([np.inf, -np.inf], np.nan)
        moy = mesures.mean().to_numpy(copy=True)
        ecart = mesures.std(ddof=0).to_numpy(copy=True)
        assert np.isfinite(moy).all() and np.isfinite(ecart).all()
        ecart[ecart < 1e-8] = 1.0
        # Découper chaque enregistrement séparément, sans fenêtre traversant une coupure.
        X = np.concatenate([fenetres(df, moy, ecart)[0] for df in normaux])
        V = preparer_experiences(val, moy, ecart)
        print(f"{protocole}: {len(X)} fenetres normales, {len(V)} experiences val", flush=True)
        candidats = []
        for variance in (0.90, 0.95):
            candidats.append((f"ACP_{variance}", "ACP", PCA(n_components=variance).fit(plat(X))))
        for taille in (128, 256):
            candidats.append((f"IF_{taille}", "IF",
                              IsolationForest(n_estimators=100, max_samples=taille,
                                              random_state=SEED, n_jobs=2).fit(plat(X))))
        candidats.append(("AE_12", "AE", entrainer_ae(X)))
        for nom, famille, modele in candidats:
            train_scores = score(modele, famille, X)
            v_scores = [score(modele, famille, item[1]) for item in V]
            q999, q90 = np.quantile(train_scores, [.999,.90])
            for q in QUANTILES:
                seuil = np.quantile(train_scores, q) if q <= 1 else q999 + (q-1)*(q999-q90)
                resume, details = evaluer(V, v_scores, seuil)
                resume.update(modele=nom, famille=famille, protocole=protocole, parametre_seuil=q)
                tableau.append(resume)
                cle = (resume["cout"], resume["manques"], resume["points_faussement_alertes"])
                if famille not in selection or cle < selection[famille]["cle"]:
                    selection[famille] = {"cle": cle, "nom": nom, "modele": modele,
                                          "resume": resume, "details": details,
                                          "moy": moy, "ecart": ecart, "protocole": protocole}
    pd.DataFrame(tableau).to_csv(SORTIES / "validation_tous_reglages.csv", index=False)
    resumes, details, retenus = [], [], {}
    for famille, sel in selection.items():
        resumes.append(sel["resume"])
        details.append(sel["details"].assign(modele=sel["nom"], protocole=sel["protocole"]))
        if famille == "AE":
            torch.save(sel["modele"].state_dict(), MODELES / "skab_ae.pt")
        retenus[famille] = {
            "nom": sel["nom"], "seuil": sel["resume"]["seuil"],
            "modele": None if famille == "AE" else sel["modele"],
            "moy": sel["moy"], "ecart": sel["ecart"], "protocole": sel["protocole"]
        }
    pd.DataFrame(resumes).to_csv(SORTIES / "validation_resume.csv", index=False)
    pd.concat(details).to_csv(SORTIES / "validation_experiences.csv", index=False)
    joblib.dump({"retenus": retenus}, MODELES / "skab_classiques.joblib")
    print(pd.DataFrame(resumes).to_string(index=False), flush=True)


def tester(test):
    sauvegarde = joblib.load(MODELES / "skab_classiques.joblib")
    resumes, details = [], []
    for famille, info in sauvegarde["retenus"].items():
        T = preparer_experiences(test, info["moy"], info["ecart"])
        modele = info["modele"]
        if famille == "AE":
            modele = Autoencodeur()
            modele.load_state_dict(torch.load(MODELES / "skab_ae.pt", map_location="cpu", weights_only=True))
        s = [score(modele, famille, item[1]) for item in T]
        resume, detail = evaluer(T, s, info["seuil"])
        resumes.append(dict(resume, modele=info["nom"], famille=famille, protocole=info["protocole"]))
        details.append(detail.assign(modele=info["nom"], protocole=info["protocole"]))
    total = pd.DataFrame(resumes)
    total.to_csv(SORTIES / "test_resume.csv", index=False)
    pd.concat(details).to_csv(SORTIES / "test_experiences.csv", index=False)
    print(total.to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser()
    groupe = parser.add_mutually_exclusive_group(required=True)
    groupe.add_argument("--train", action="store_true", help="Entraîner et régler sur validation")
    groupe.add_argument("--test", action="store_true", help="Évaluation finale figée")
    args = parser.parse_args()
    MODELES.mkdir(parents=True, exist_ok=True)
    SORTIES.mkdir(parents=True, exist_ok=True)
    tp.fixer_graine(SEED)
    debut = perf_counter()
    d = tp.charger_skab()
    train, val, test = division(d)
    if args.train:
        print(f"Split experiences : {len(train)} train-prefixes / {len(val)} validation / {len(test)} test")
        entrainer(d, train, val)
    else:
        tester(test)
    print("Duree secondes :", round(perf_counter()-debut, 2))


if __name__ == "__main__":
    main()
