# SecFed V15B — Empirical Bayes distribué

Rejoue exactement les 45 sessions de `secure_lifecycle_fix.py` reproduites dans V15A (15 cibles, 3 graines). Le pilote contient les deux premières cibles, seed 0. Les références V15A et le manifeste des 360 blocs du cache sont inclus. Utiliser uniquement le cache local produit par V15A, jamais un pickle externe non fiable.

Cinq opérations : moyenne et variance des 7 features (2), puis R1 (54), R2 (37), LOSO (6). R1 est divisé par N public avant quantification et dénormalisé après agrégation pour conserver la borne historique V14 de 10000 par coordonnée. Toutes les opérations utilisent S=10^12, avec garde de non-enroulement du transport V14. Les clients calculent les statistiques localement. Les paramètres sont diffusés via les sommes autorisées, les labels du site cible ne sont montés que dans le processus d'évaluation. L'alpha .1 reste celui de la prédiction de V15A, l'alpha LOSO est seulement vérifié, pas utilisé pour changer le modèle. Le centre de la covariance empirique est la moyenne pondérée des modèles locaux, l'ancre de personnalisation est le ridge régional, comme dans le prototype original.

Le transport signé mTLS et l'enrôlement sont repris sans modification des sources V11/V12D utilisées en V14. Le lanceur réutilise la structure d'isolation V14D. Pas de fallback non isolé en CLI. Les tests locaux peuvent utiliser des processus non isolés pour vérifier le transport (`SECFED_TEST_ISOLATED=1` pour activer Bubblewrap). Le préparateur et l'hôte sont de confiance, les clients honnêtes, le coordinateur passif, la participation fixe. Ni DP complète ni politique anti-differencing ne sont revendiquées ici. Les statistiques autorisées sont plus riches que le modèle seul.

```bash
python -m unittest discover -s correction_v15b/tests -v
python correction_v15b/run_v15b.py --phase freeze --output-dir transfer_v15b_quick
HASH=$(sha256sum transfer_v15b_quick/v15b_plan.json | cut -d' ' -f1)
python correction_v15b/run_v15b.py --phase run --cache work_v15a/bdg2_cache.pkl --output-dir transfer_v15b_quick --plan-sha256 "$HASH"
python correction_v15b/run_v15b.py --phase freeze --full --output-dir transfer_v15b_full
HASH=$(sha256sum transfer_v15b_full/v15b_plan.json | cut -d' ' -f1)
python correction_v15b/run_v15b.py --phase run --cache work_v15a/bdg2_cache.pkl --output-dir transfer_v15b_full --plan-sha256 "$HASH"
python -m zipfile -c SecFed_V15B_results.zip transfer_v15b_quick transfer_v15b_full
python -m zipfile -t SecFed_V15B_results.zip
```

Attendus si succès : pilote 2 fits, 10 opérations, 140 contributions; full 45 fits, 225 opérations, 3150 contributions, 180 scores. Comparaison absolue avec calcul clair et RMSE V15A, tolérance 1e-7. Les temps et bytes (frames applicatives hors TLS) sont mesurés, non soumis à égalité avec le prototype V15A. Checkpoints, hashes du plan, preuves de namespaces, TLS, transcriptions et résumé CSV sont sauvegardés. Aucun cache brut ni clés privées dans les résultats. Arrêt au premier écart; choisir un nouveau dossier pour relancer une campagne.
