# V14D — Secure Ridge (comparateur, pas une nouvelle contribution)

Extraire cette archive dans `secfed_review/aina_pkg`, où les dossiers précédents existent déjà. Python et dépendances identiques à V12D, WSL2 + Bubblewrap obligatoire pour les expériences réelles. Aucun fichier des campagnes précédentes n'est remplacé.

## Protocole
- Même cohorte donneuse, même échantillonnage, même calendrier, même alpha que le FedAvg archivé; site cible exclu. Pas de réglage Ridge indépendant, ni sélection à partir du test. Comparaison des modèles régionaux (cold start, cap=0), sans personnalisation.
- Les clients calculent leurs contributions normalisées par N: triangle supérieur de Z^T Z et Z^T y, avec Z=[X normalisé,1]. Le coordinateur reçoit la somme masquée, reconstruit H et résout (H+alpha J) theta=b (intercept non pénalisé). L'agrégation de statistiques n'est pas une nouvelle primitive. Le solveur est exact en arithmétique idéale, approché en flottants et point fixe.
- Quatre agrégations par session: moyenne, variance, statistiques suffisantes, MSE donneurs (diagnostic commun à FedAvg). 35 valeurs statistiques pour AquaSmart, 44 pour BDG2. Les deux premières opérations préparent le scaler; la troisième suffit pour la régression; la quatrième est un diagnostic.
- Réutilisation du transport mTLS, masques pairwise et enrôlement V12D. Séparation des donneurs/coordinateur et cible locale via bwrap, pas de fallback non isolé dans le CLI. Préparateur et hôte de confiance; les statistiques agrégées sont divulguées au coordinateur, ce qui diffère de la divulgation d'un modèle seul. Pas de DP ni de protection contre un hôte malveillant ou la collusion.
- Comparaison des coûts avec les archives FedAvg sur le même protocole de transport, mais sessions non simultanées. Octets applicatifs, pas trafic réseau physique. Le temps historique est indicatif. Contrôle du modèle, du scaler, de la MSE/RMSE et de la solution directe avec tolérance absolue 1e-5, conditionnement enregistré. Toute erreur de quantification/conditionnement arrête la session; pas de clipping caché.

## Tests
```bash
SECFED_TEST_ISOLATED=1 python -m unittest discover -s correction_v14d/tests -v
```
## Pilote, puis complet
```bash
for D in weight bdg2; do
  if [ "$D" = weight ]; then
    REF=transfer_v13_weight; SEC=transfer_v13_weight_smpc_full; DATA=../../dataset
  else
    REF=transfer_v12c_bdg2; SEC=transfer_v12d_bdg2_full; DATA=bdg2_dataset
  fi
  OUT=transfer_v14d_${D}_quick
  python correction_v14d/run_v14d.py --dataset "$D" --phase freeze --reference-dir "$REF" --secure-reference-dir "$SEC" --output-dir "$OUT" || break
  H=$(sha256sum "$OUT/v14d_plan.json" | cut -d' ' -f1)
  python correction_v14d/run_v14d.py --dataset "$D" --phase test --dataset-dir "$DATA" --reference-dir "$REF" --secure-reference-dir "$SEC" --output-dir "$OUT" --plan-sha256 "$H" || break
done
python -m zipfile -c SecFed_V14D_quick_results.zip transfer_v14d_weight_quick transfer_v14d_bdg2_quick
python -m zipfile -t SecFed_V14D_quick_results.zip
```
Pilote 4 fits par dataset, 32 opérations. Vérifier all_equivalent=True pour les deux. Pour la campagne complète, utiliser `OUT=transfer_v14d_${D}_full` et ajouter `--full` aux deux commandes `run_v14d.py`. 80+150 fits, 920 opérations, 10 640 contributions masquées prévues. Les checkpoints permettent de reprendre une exécution avec le même plan, sans relancer freeze si le fichier existe. Les données sources ne sont pas incluses. Les tests synthétiques ont réussi hors isolation; les quatre gels ont été vérifiés sur les archives réelles, mais les CSV réels et l'isolation sous WSL2 restent à tester.
