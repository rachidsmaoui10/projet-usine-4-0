"""Étude complémentaire SKAB : autoencodeur LSTM, sélection sur validation seule.

Exécution depuis la racine du dépôt :
    uv run python -m projet.maintenance_lstm

Réutilise le protocole et les métriques de maintenance.py.
Ne modifie ni les trois modèles initiaux ni leurs résultats ni le jeu de test.
"""
from pathlib import Path
from time import perf_counter

# maintenance fixe le nombre de threads avant l'import des bibliothèques numériques.
from projet import maintenance as m

import numpy as np
import pandas as pd
import torch
from torch import nn


MODELES = m.MODELES
SORTIES = m.SORTIES / "etude_lstm"
EPOQUES = 12
TAILLES_CACHEES = (16, 32)
BATCH = 128


class AutoencodeurLSTM(nn.Module):
    """Compresse une séquence de 32 mesures x 8 capteurs et la reconstruit."""

    def __init__(self, taille_cachee):
        super().__init__()
        n_capteurs = len(m.CAPTEURS)
        self.encodeur = nn.LSTM(n_capteurs, taille_cachee, batch_first=True)
        self.decodeur = nn.LSTM(taille_cachee, taille_cachee, batch_first=True)
        self.projection = nn.Linear(taille_cachee, n_capteurs)

    def forward(self, x):
        # Interface identique au CNN : [lot, capteurs, temps].
        sequence = x.transpose(1, 2)
        _, (h, _) = self.encodeur(sequence)
        # Le décodeur ne reçoit pas les observations cibles : seulement le code.
        code = h[-1].unsqueeze(1).expand(-1, sequence.size(1), -1).contiguous()
        sorties, _ = self.decodeur(code)
        return self.projection(sorties).transpose(1, 2)


def entrainer_lstm(X, taille_cachee):
    """Même graine, nombre d'époques, batch et optimiseur que le CNN."""
    torch.manual_seed(m.SEED)
    net = AutoencodeurLSTM(taille_cachee)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
    train = torch.from_numpy(X)
    for e in range(EPOQUES):
        net.train()
        total = 0.0
        for indices in torch.randperm(len(train)).split(BATCH):
            entree = train[indices].transpose(1, 2)
            opt.zero_grad()
            perte = nn.functional.mse_loss(net(entree), entree)
            perte.backward()
            opt.step()
            total += perte.item() * len(indices)
        print(f"LSTM h={taille_cachee}, epoch {e+1}/{EPOQUES}: "
              f"loss={total/len(train):.5f}", flush=True)
    return net


def main():
    debut = perf_counter()
    MODELES.mkdir(parents=True, exist_ok=True)
    SORTIES.mkdir(parents=True, exist_ok=True)
    m.tp.fixer_graine(m.SEED)
    donnees = m.tp.charger_skab()
    train, val, test_reserve = m.division(donnees)
    print(f"Split : {len(train)} train-prefixes / {len(val)} validation / "
          f"{len(test_reserve)} test (non utilisé)", flush=True)

    normal = donnees["anomaly-free"].sort_values("datetime").reset_index(drop=True)
    prefixes = m.prefixes_normaux(train)
    protocoles = {
        "A_enregistrement": [normal],
        "B_prefixes": prefixes,
        "AB_combines": [normal] + prefixes,
    }

    meilleur = None
    historique = []
    for protocole, normaux in protocoles.items():
        # Statistiques calculées exclusivement sur les données normales du train.
        mesures = pd.concat([df[m.CAPTEURS] for df in normaux], ignore_index=True)
        mesures = mesures.astype(float).replace([np.inf, -np.inf], np.nan)
        moy = mesures.mean().to_numpy(copy=True)
        ecart = mesures.std(ddof=0).to_numpy(copy=True)
        if not (np.isfinite(moy).all() and np.isfinite(ecart).all()):
            raise ValueError(f"Statistiques non finies : {protocole}")
        ecart[ecart < 1e-8] = 1.0

        X = np.concatenate([m.fenetres(df, moy, ecart)[0] for df in normaux])
        V = m.preparer_experiences(val, moy, ecart)
        print(f"\n{protocole}: {len(X)} fenetres normales, "
              f"{len(V)} experiences val", flush=True)

        for taille in TAILLES_CACHEES:
            net = entrainer_lstm(X, taille)
            nom = f"LSTM_AE_h{taille}_{EPOQUES}"
            # Réutilisation de la MSE de reconstruction et de l'évaluation du CNN.
            train_scores = m.score(net, "AE", X)
            v_scores = [m.score(net, "AE", entree[1]) for entree in V]
            q999, q90 = np.quantile(train_scores, [.999, .90])
            for q in m.QUANTILES:
                seuil = (np.quantile(train_scores, q) if q <= 1
                         else q999 + (q - 1) * (q999 - q90))
                resume, details = m.evaluer(V, v_scores, seuil)
                resume.update(modele=nom, famille="LSTM",
                              protocole=protocole, parametre_seuil=q)
                historique.append(resume)
                cle = (resume["cout"], resume["manques"],
                       resume["points_faussement_alertes"])
                if meilleur is None or cle < meilleur["cle"]:
                    meilleur = {
                        "cle": cle, "net": net, "taille": taille,
                        "resume": resume, "details": details,
                        "moy": moy.copy(), "ecart": ecart.copy(),
                    }

    if meilleur is None:
        raise RuntimeError("Aucun réglage LSTM évalué")

    # Sauvegarde séparée : aucun des artefacts de maintenance.py n'est remplacé.
    r = meilleur["resume"]
    torch.save({
        "state_dict": meilleur["net"].state_dict(),
        "taille_cachee": meilleur["taille"],
        "nom": r["modele"],
        "protocole": r["protocole"],
        "seuil": float(r["seuil"]),
        "moy": meilleur["moy"].tolist(),
        "ecart": meilleur["ecart"].tolist(),
        "fenetre": m.FENETRE,
        "pas": m.PAS,
        "capteurs": list(m.CAPTEURS),
    }, MODELES / "skab_lstm.pt")
    pd.DataFrame(historique).to_csv(SORTIES / "validation_tous_reglages.csv", index=False)
    resultat = pd.DataFrame([r])
    resultat.to_csv(SORTIES / "validation_resume.csv", index=False)
    meilleur["details"].assign(modele=r["modele"], protocole=r["protocole"]).to_csv(
        SORTIES / "validation_experiences.csv", index=False
    )

    # Reprendre les résultats de validation déjà sauvegardés, sans toucher au test.
    precedent = m.SORTIES / "validation_resume.csv"
    if precedent.exists():
        comparaison = pd.concat([pd.read_csv(precedent), resultat], ignore_index=True)
    else:
        print("Ancien CSV de validation absent ; affichage du LSTM seul.")
        comparaison = resultat
    comparaison.to_csv(SORTIES / "comparaison_validation.csv", index=False)
    print("\nCOMPARAISON VALIDATION (sélection selon le coût métier)")
    colonnes = ["modele", "protocole", "f1_points", "AP_points", "evenements",
                "manques", "fausses_alertes", "delai_moyen_s", "cout"]
    print(comparaison[colonnes].sort_values("cout").to_string(index=False), flush=True)
    print(f"Duree secondes : {perf_counter()-debut:.2f}", flush=True)
    print("Test non évalué ; résultats initiaux inchangés.")


if __name__ == "__main__":
    main()
