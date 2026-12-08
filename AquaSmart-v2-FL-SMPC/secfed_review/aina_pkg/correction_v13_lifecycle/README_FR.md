# SecFed V13 — Digital Twin Lifecycle (BDG2)

Consolidation de `twin_lifecycle.py` fourni par l'encadrante. Aucun nouvel algorithme. Les cinq politiques et les configurations historiques V6 sont conservées. Deux fenêtres, trois mois glissants et historique croissant, sont évaluées sur les 12 mois de 2017. La tâche AquaSmart poids n'est pas modifiée.

## Dépendances
Extraire dans `aina_pkg`, à côté de `correction_v12c` et `SecFed_Digital_Twin_code` déjà installés. Utiliser l'environnement `secfed-v12d`. Le manifeste V6 et le script original sont joints pour traçabilité; ne pas exécuter `original_twin_lifecycle.py`.

```bash
python -m unittest discover -s correction_v13_lifecycle/tests -v
python correction_v13_lifecycle/run_lifecycle.py --phase freeze --output-dir transfer_v13_lifecycle
HASH_L=$(sha256sum transfer_v13_lifecycle/v13_lifecycle_plan.json | cut -d' ' -f1)
python correction_v13_lifecycle/run_lifecycle.py --phase test --dataset-dir bdg2_dataset --output-dir transfer_v13_lifecycle --plan-sha256 "$HASH_L" --accept-retrospective-test
python -m zipfile -c SecFed_V13_lifecycle_results.zip transfer_v13_lifecycle
python -m zipfile -t SecFed_V13_lifecycle_results.zip
```

Le gel est non destructif : si le plan existe déjà, réutiliser son hash pour reprendre la campagne; ne pas modifier les fichiers sources après le gel. Les checkpoints sont écrits atomiquement par fenêtre et seed. En cas d'interruption, relancer la même commande de test (lecture du dataset puis reprise des checkpoints).

## Protocole
- 15 sites, cinq seeds, 12 mois, cinq politiques, deux fenêtres : 9 000 lignes de scores, 10 checkpoints. Les seeds ne constituent pas des sites indépendants.
- Initialisation commune en 2016, avec embargo de deux jours. Scaler fixe. Échantillon d'au plus 250 building-hours par site/mois; filtrage du dernier mois avant le tirage. Toutes les heures valides de chaque mois 2017 évaluées via moments exacts; les derniers jours d'un mois sont évalués même s'ils sont exclus de l'entraînement au début du mois suivant.
- Vérification des SHA256 des trois CSV et des comptes fit/validation/test V6. Les hyperparamètres historiques V6 ne sont pas resélectionnés; il s'agit d'une évaluation rétrospective, non d'un test indépendant inédit.
- Actualisation régionale à partir de zéro (FedAvg) et adaptation SGD à partir du modèle régional, comme dans l'original; trimestrielle en janvier, avril, juillet, octobre. Le premier rafraîchissement de janvier est conservé comme dans le script original.
- Stale : aucune actualisation; local_m : adaptation mensuelle sur modèle régional initial; fed_q : actualisation régionale et locale trimestrielle; fed_m : les deux mensuelles; fed_q+local_m : régionale trimestrielle et locale mensuelle.
- Communication incrémentale après initialisation commune. Les octets sont une PROJECTION à 236 600 octets par round, constante historique du protocole avec récupération de dropout utilisée par le script original. Pas une mesure de réseau ni une mesure du nouveau protocole fixed-roster. Les nombres de rounds exacts sont aussi fournis. Aucun coût de calcul local déduit du volume réseau. Aucune nouvelle exécution SMPC.
- Les résultats ne sont pas censés reproduire exactement les anciens JSON : embargo corrigé et tirage déterministe renouvelé. Comparaison sur les mêmes mois et sites dans chaque fenêtre.

## Sorties
`audit.json`, `v13_lifecycle_plan.json`, `checkpoints/`, `v13_lifecycle_summary.csv` (macro et micro, par mois et globalement), `v13_lifecycle_records.csv`, `v13_lifecycle_results.json`. Les coûts cumulatifs sont par déploiement/seed et non par site; ne pas les sommer sur les sites. Les macro-RMSE sont moyennés sur site/mois/seed, les micro-RMSE regroupent les SSE et effectifs. La cible est log1p(kWh).

Tests effectués sur données synthétiques et gel du plan. L'exécution sur les CSV BDG2 réels n'a pas été effectuée dans l'environnement de création.
