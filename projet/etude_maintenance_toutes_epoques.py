"""Ã‰tude complÃ©mentaire des autoencodeurs SKAB Ã  50 Ã©poques.

MÃªme protocole AB et mÃªmes architectures que les modÃ¨les retenus sur validation
Ã  12 Ã©poques. Aucune Ã©valuation du test et aucun poids du rendu Ã©crasÃ©.
Lancer : uv run python -m projet.etude_maintenance_50
"""
from time import perf_counter
from pathlib import Path
from projet import maintenance as m
from projet.maintenance_lstm import AutoencodeurLSTM
import torch
import numpy as np
import pandas as pd
from torch import nn


def main():
    debut = perf_counter()
    torch.set_num_threads(2)
    torch.manual_seed(m.SEED)
    m.tp.fixer_graine(m.SEED)
    sorties = Path("projet/sorties/etude_maintenance_toutes_epoques")
    sorties.mkdir(parents=True, exist_ok=True)

    d = m.tp.charger_skab()
    train, val, test_reserve = m.division(d)
    normaux = [d["anomaly-free"].sort_values("datetime").reset_index(drop=True)]
    normaux += m.prefixes_normaux(train)
    mesures = pd.concat([df[m.CAPTEURS] for df in normaux], ignore_index=True)
    mesures = mesures.astype(float).replace([np.inf, -np.inf], np.nan)
    moy = mesures.mean().to_numpy(copy=True)
    ecart = mesures.std(ddof=0).to_numpy(copy=True)
    if not (np.isfinite(moy).all() and np.isfinite(ecart).all()):
        raise ValueError("Statistiques d'apprentissage non finies")
    ecart[ecart < 1e-8] = 1.0
    X = np.concatenate([m.fenetres(df, moy, ecart)[0] for df in normaux])
    V = m.preparer_experiences(val, moy, ecart)
    # FenÃªtres de validation entiÃ¨rement normales, pour le diagnostic de reconstruction.
    vn = [x[np.array([not y[j-m.FENETRE+1:j+1].any() for j in idx])]
          for _, x, idx, y, _ in V]
    vn = np.concatenate(vn)
    if len(vn) == 0:
        raise RuntimeError("Aucune fenÃªtre de validation entiÃ¨rement normale")
    print(f"AB : {len(X)} fenetres train, {len(V)} experiences val, "
          f"{len(test_reserve)} experiences test non utilisees.")

    comparaison = []
    courbes = []
    for nom, constructeur in (
        ("CNN_AE", m.Autoencodeur),
        ("LSTM_AE_h16", lambda: AutoencodeurLSTM(16)),
    ):
        torch.manual_seed(m.SEED)
        modele = constructeur()
        opt = torch.optim.AdamW(modele.parameters(), lr=1e-3)
        tenseur = torch.from_numpy(X)
        for e in range(1, 51):
            modele.train()
            total = 0.0
            for ids in torch.randperm(len(tenseur)).split(128):
                entree = tenseur[ids].transpose(1, 2)
                opt.zero_grad()
                perte = nn.functional.mse_loss(modele(entree), entree)
                perte.backward()
                opt.step()
                total += perte.item() * len(ids)
            perte_train = total / len(X)
            perte_val_normale = float(m.score(modele, "AE", vn).mean())
            courbes.append(dict(modele=nom, epoch=e, train_loss=perte_train,
                                val_normal_loss=perte_val_normale))
            print(f"{nom} {e}/50 train={perte_train:.5f} "
                  f"val_normale={perte_val_normale:.5f}", flush=True)

            # Comparer les budgets sur validation, sans utiliser le test.
            if e not in range(1, 51):
                continue
            s_train = m.score(modele, "AE", X)
            s_val = [m.score(modele, "AE", item[1]) for item in V]
            q999, q90 = np.quantile(s_train, [.999, .90])
            selection = []
            for q in m.QUANTILES:
                seuil = (np.quantile(s_train, q) if q <= 1
                         else q999 + (q-1)*(q999-q90))
                r, _ = m.evaluer(V, s_val, seuil)
                r.update(modele=nom, epoch=e, protocole="AB_combines", parametre_seuil=q)
                selection.append(r)
            meilleur = min(selection, key=lambda a: (
                a["cout"], a["manques"], a["points_faussement_alertes"]))
            comparaison.append(meilleur)
            torch.save({
                "state_dict": modele.state_dict(), "modele": nom,
                "epochs": e, "seuil": float(meilleur["seuil"]),
                "moy": moy.tolist(), "ecart": ecart.tolist(),
            }, sorties / f"{nom}_{e}.pt")
        pd.DataFrame(courbes).to_csv(sorties / "courbes.csv", index=False)
        pd.DataFrame(comparaison).to_csv(sorties / "comparaison_validation.csv", index=False)
    cols = ["modele", "epoch", "f1_points", "AP_points", "manques",
            "fausses_alertes", "delai_moyen_s", "cout"]
    print(pd.DataFrame(comparaison)[cols].to_string(index=False), flush=True)
    print(f"Duree secondes : {perf_counter()-debut:.2f}", flush=True)
    print("Etude de validation uniquement ; rendu initial intact.")


if __name__ == "__main__":
    main()

