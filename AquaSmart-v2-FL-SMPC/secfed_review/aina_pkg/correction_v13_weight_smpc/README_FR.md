# V13 Weight SMPC — adaptation de V12D

Cette extension ne modifie ni le code V12D, ni le modèle V13 Weight, ni les résultats existants. Elle ajoute uniquement le calendrier Weight à l'appel de comparaison de V12D, vérifie les références figées et conserve les configurations et sélections par cible, partition et seed.

Prérequis : répertoire `aina_pkg` contenant `SecFed_Digital_Twin_code`, `correction_v12c`, `correction_v12d`, `correction_v13_weight`, `transfer_v13_weight` (résultats réels complets). Linux/WSL2, bubblewrap, NumPy, pandas, cryptography. Réutiliser l'environnement V12D.

```bash
cd /mnt/c/Users/dell/AquaSmart/AquaSmart-v2-FL-SMPC/secfed_review/aina_pkg
source ~/.venvs/secfed-v12d/bin/activate
python -m zipfile -e /mnt/c/Users/dell/Downloads/SecFed_V13_weight_smpc.zip .
SECFED_TEST_ISOLATED=1 python -m unittest discover -s correction_v13_weight_smpc/tests -v
```

Le premier test vérifie les plans à partir des résultats Weight. Le second rejoue 80 rounds via mTLS avec 7 donneurs et des données synthétiques. L'option d'environnement active Bubblewrap pour le test. La CLI de campagne exige toujours Bubblewrap, sans fallback.

## Pilote (4 entraînements, 320 rounds, 332 agrégations)

```bash
python correction_v13_weight_smpc/run_weight_smpc.py --phase freeze --reference-dir transfer_v13_weight --output-dir transfer_v13_weight_smpc_quick
HASH_WS=$(sha256sum transfer_v13_weight_smpc_quick/v13_weight_smpc_plan.json | cut -d' ' -f1)
python correction_v13_weight_smpc/run_weight_smpc.py --phase test --dataset-dir ../../dataset --reference-dir transfer_v13_weight --output-dir transfer_v13_weight_smpc_quick --plan-sha256 "$HASH_WS"
python -m zipfile -c SecFed_V13_weight_smpc_quick_results.zip transfer_v13_weight_smpc_quick
python -m zipfile -t SecFed_V13_weight_smpc_quick_results.zip
```

Le pilote choisit deux cibles par partition par ordre de hachage déterministe, seed 0. Aucune sélection sur les scores de test. Vérifier les quatre équivalences avant le lancement complet.

## Campagne complète (80 entraînements, 6400 rounds, 6640 agrégations, 355 scénarios)

```bash
python correction_v13_weight_smpc/run_weight_smpc.py --phase freeze --reference-dir transfer_v13_weight --output-dir transfer_v13_weight_smpc_full --full
HASH_WS_FULL=$(sha256sum transfer_v13_weight_smpc_full/v13_weight_smpc_plan.json | cut -d' ' -f1)
python correction_v13_weight_smpc/run_weight_smpc.py --phase test --dataset-dir ../../dataset --reference-dir transfer_v13_weight --output-dir transfer_v13_weight_smpc_full --plan-sha256 "$HASH_WS_FULL" --full
python -m zipfile -c SecFed_V13_weight_smpc_FULL_results.zip transfer_v13_weight_smpc_full transfer_v13_weight_smpc_quick
python -m zipfile -t SecFed_V13_weight_smpc_FULL_results.zip
```

Pour reprendre après interruption, réutiliser le plan existant et son SHA256 (ne pas relancer freeze dans le même dossier). En cas d'échec numérique ou d'isolation, conserver les fichiers et les logs, ne pas augmenter la tolérance ni désactiver l'isolation.

Sorties : plan figé (hashes des sources et des références), checkpoints par entraînement, `v13_weight_smpc_results.json`, `v13_weight_smpc_summary.csv`.

Critère : tolérance absolue 1e-5 sur les paramètres à chaque round, scaler, moyenne des labels, RMSE donneurs et RMSE cibles. Rejeu en clair confronté à la référence V13 Weight avant chaque session sécurisée. L'agrégation reste à roster fixe, avec hôte, préparateur hors ligne et vérificateur de confiance, coordinateur honnête mais curieux non collusif. Les temps de calcul en clair local et les temps distribués sécurisés ne sont pas une mesure pure du coût cryptographique (V12E fournit cette comparaison distribuée). Le code ne contient pas de nouveau mécanisme adaptatif ni de nouvelle tâche prédictive.

Validation de développement : les deux tests passent sur Linux sans Bubblewrap, le gel du protocole a été vérifié sur les références réelles. L'exécution isolée et l'équivalence sur les CSV réels restent à vérifier sur WSL2.
