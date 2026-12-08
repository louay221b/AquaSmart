# SecFed V13 — adaptation V12C au poids des poissons

Cette extension ne modifie aucune expérience antérieure. Elle ne propose ni sélecteur local ni nouvel algorithme. Elle conserve l'estimation rétrospective du poids associé à un intervalle environnemental, sur log1p(poids en grammes). Les labels sont des proxies d'intervalles; ce n'est pas une prévision future ni une preuve de dates de pesée indépendamment vérifiées.

## Dépendances
Depuis `aina_pkg`, conserver `SecFed_Digital_Twin_code/`, `correction_v12c/`, `correction_v12d/` déjà installés. Le manifeste V5 est celui fourni par l'encadrante dans `secfed_all.zip`, copié sans modification. Le code exige la correspondance exacte des empreintes CSV, des nettoyages et du calendrier V5. Ne pas modifier les données ou les seuils en cas d'échec. Aucune nouvelle bibliothèque.

## Sous WSL2
```bash
cd /mnt/c/Users/dell/AquaSmart/AquaSmart-v2-FL-SMPC/secfed_review/aina_pkg
source ~/.venvs/secfed-v12d/bin/activate
python -m zipfile -e /mnt/c/Users/dell/Downloads/SecFed_V13_weight.zip .
python -m unittest discover -s correction_v13_weight/tests -v
python correction_v13_weight/run_weight.py --phase freeze --output-dir transfer_v13_weight
HASH_W=$(sha256sum transfer_v13_weight/v13_weight_plan.json | cut -d' ' -f1)
python correction_v13_weight/run_weight.py --phase audit --dataset-dir ../../dataset --output-dir transfer_v13_weight --plan-sha256 "$HASH_W"
```
Inspecter `coverage.json` avant l'expérience. Si les contrôles réussissent :
```bash
python correction_v13_weight/run_weight.py --phase test --dataset-dir ../../dataset --output-dir transfer_v13_weight --plan-sha256 "$HASH_W" --accept-retrospective-test
python -m zipfile -c SecFed_V13_weight_results.zip transfer_v13_weight
python -m zipfile -t SecFed_V13_weight_results.zip
```

## Protocole
Deux fenêtres calendaires : inner train avant le 10 juillet, validation 10–19 juillet, test 20 juillet–9 août 2021; puis inner train avant le 20 juillet, validation 20 juillet–9 août, test à partir du 10 août. La formation des blocs V5 est conservée; tout bloc franchissant une borne est écarté de la partition correspondante. Le refit avant la borne externe peut inclure des blocs qui franchissent la borne interne. Le bassin cible ne participe ni à la normalisation collective ni à la formation ni à la sélection des hyperparamètres.

Les observations cibles sont les premiers n intervalles chronologiques. Caps 0,5,10,15,20,30. Donneurs : au moins 10 intervalles à chacun des deux cutoffs de formation. Au moins trois donneurs et deux pseudo-cibles ayant au moins cinq intervalles de validation; au moins cinq intervalles de test pour la cible. Un cap nécessite au moins deux pseudo-cibles ayant n intervalles inner train, ainsi que n intervalles de calibration cible. Les caps insuffisants ne sont pas testés. Ce choix est figé avant l'exécution; le cap30 peut ne jamais être éligible. Les études V10 originales restent séparées. Le V5 a six variables : temperature, dissolved_oxygen, ph, turbidity, ammonia, nitrate. Aucune imputation nouvelle : toute valeur non finie arrête le programme (le manifeste V5 ne signale aucun nitrate manquant dans les huit bassins).

Réglage du modèle FedAvg et des baselines sur les pseudo-cibles des autres bassins, puis refit sur tous les donneurs admissibles. Grilles V12C, avec l'ajout de la configuration FedAvg V5 historique comme candidate. Cinq seeds; les mêmes données sont utilisées pour les baselines et le FL. Méthodes: donor_mean, fed_global, local_mean, local_ridge, local_ridge_shared, fed_sgd, prox_fixed. Pas d'adaptive selective. Le modèle adaptatif de l'encadrante fera l'objet d'une vérification séparée; aucun résultat de cette variante n'est produit par ce script.

RMSE macro sur log1p du poids, comparaisons appariées par cible/fold/seed, disponibilité explicite par cap, bootstrap calendaire conditionnel aux modèles ajustés pour fed_sgd vs local_ridge lorsque les dates permettent les tirages. Les seeds et folds ne constituent pas des bassins indépendants. Les périodes de test ont déjà été étudiées: validation rétrospective, non confirmatoire.

## Résultats
`weight_audit.json`, `coverage.json`, `v13_weight_plan.json`, `checkpoints/`, `v13_weight_results.json`, `v13_weight_summary.csv`, `v13_weight_bootstrap.csv` si des tirages valides existent. Checkpoints reprenables si empreinte du plan identique. La campagne SMPC doit être exécutée après validation de ces résultats; les méthodes conservées sont compatibles avec l'évaluateur V12D (test synthétique effectué), sans modifier les résultats V12D précédents.

Tests dans l'environnement de préparation : plan, blocs indivisibles, LOSO synthétique et compatibilité des scores avec target_eval V12D. Aucune exécution sur les CSV AquaSmart réels dans cet environnement.
