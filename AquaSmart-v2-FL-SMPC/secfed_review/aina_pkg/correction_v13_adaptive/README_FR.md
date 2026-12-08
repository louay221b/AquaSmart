# SecFed V13 — validation de la personnalisation adaptative existante

## Périmètre

Ce paquet ajoute uniquement l'évaluation de la règle adaptative de `twin_adaptive.py` fournie par l'encadrante. Une copie exacte de ce fichier est archivée sous `reference/` pour la traçabilité (ne pas l'exécuter directement). Aucun nouveau sélecteur, aucune nouvelle stratégie FL, aucune modification de V13 Weight, V12C, V12D ou V12E. AquaSmart = uniquement estimation rétrospective du poids (`log1p(fish_weight_g)`), BDG2 = consommation électrique (`log1p(kWh)`).

Règle originale : `d=max(0,(MSE_reg-LOO_loc)/(LOO_loc+1e-8))`, `lambda=lmax/((1+n/n0)*(1+d))`. LOO utilise uniquement les n observations locales, en normalisation donneur fixe. Grille originale : lmax = 0.01, 0.1, 1, 10, 100, 1000 ; n0 = 5, 20, 50, 200. Le modèle proximal utilise la même valeur alpha que Fixed Proximal dans V13 Weight/V12C, à la différence du script exploratoire original (local_common). Ce choix contrôle l'effet de lambda. La règle et sa résolution analytique restent identiques à alpha fixé. L'intercept est exclu de la pénalité Ridge et inclus dans la pénalité proximale. Aucun sélecteur LOO de lambda n'est ajouté.

Les configurations régionales, les donneurs, les pseudo-cibles de validation, les partitions temporelles, les prefixes locaux chronologiques et les seeds sont ceux du protocole de référence. La grille adaptative est réglée au seed 0 sur les pseudo-cibles donneuses uniquement, avec leur validation temporelle interne : moyenne RMSE des paires proxy/cap éligibles. La cible externe ne participe ni au réglage ni à l'entraînement régional. Les baselines sont recalculées avec leurs hyperparamètres figés et comparées à chaque score de référence (tolérance absolue 1e-5 ; arrêt si écart supérieur). Aucune décision n'est prise sur les scores test. À n=0 seuls les modèles sans adaptation sont applicables. Aucun remplissage des caps indisponibles. Les comparaisons sont appariées par site/partition/seed/cap. Le bootstrap temporel par blocs de 7 jours (500 tirages, nombre de tirages valides enregistré) est conditionnel aux modèles et sites évalués.

Il s'agit d'une analyse locale en clair ; l'équivalence du modèle régional sous SMPC a déjà été étudiée dans V13 Weight SMPC et V12D BDG2. Ce paquet ne valide pas une nouvelle exécution cryptographique de la personnalisation adaptative, ne constitue pas une nouvelle preuve de sécurité et ne simule pas un déploiement IoT réel.

## Exécution sous WSL2, depuis aina_pkg

Prérequis : conserver les dossiers `correction_v13_weight`, `correction_v12c`, `SecFed_Digital_Twin_code`, le manifeste V6 dans `correction_v10/references`, ainsi que `transfer_v13_weight` et `transfer_v12c_bdg2`. Les CSV doivent être identiques aux expériences précédentes. Aucune dépendance supplémentaire. Les dossiers de résultats nouveaux ne remplacent pas les anciens. Si un gel existe déjà, ne pas l'écraser ; réutiliser le SHA enregistré et la phase test pour reprendre.

```bash
source ~/.venvs/secfed-v12d/bin/activate
python -m zipfile -e /mnt/c/Users/dell/Downloads/SecFed_V13_adaptive.zip .
python -m unittest discover -s correction_v13_adaptive/tests -v

python correction_v13_adaptive/run_v13_adaptive.py --dataset weight --phase freeze --reference-dir transfer_v13_weight --output-dir transfer_v13_adaptive_weight
HASH_AW=$(sha256sum transfer_v13_adaptive_weight/v13_adaptive_plan.json | cut -d' ' -f1)
python correction_v13_adaptive/run_v13_adaptive.py --dataset weight --phase test --dataset-dir ../../dataset --reference-dir transfer_v13_weight --output-dir transfer_v13_adaptive_weight --plan-sha256 "$HASH_AW" --accept-retrospective-test

python correction_v13_adaptive/run_v13_adaptive.py --dataset bdg2 --phase freeze --reference-dir transfer_v12c_bdg2 --output-dir transfer_v13_adaptive_bdg2
HASH_AB=$(sha256sum transfer_v13_adaptive_bdg2/v13_adaptive_plan.json | cut -d' ' -f1)
python correction_v13_adaptive/run_v13_adaptive.py --dataset bdg2 --phase test --dataset-dir bdg2_dataset --reference-dir transfer_v12c_bdg2 --output-dir transfer_v13_adaptive_bdg2 --plan-sha256 "$HASH_AB" --accept-retrospective-test

python -m zipfile -c SecFed_V13_adaptive_results.zip transfer_v13_adaptive_weight transfer_v13_adaptive_bdg2
python -m zipfile -t SecFed_V13_adaptive_results.zip
```

Attendu : Weight 355 scénarios dont 275 adaptations locales, BDG2 900 dont 750 adaptations locales. Les 230 modèles régionaux de référence sont reproduits en clair pour obtenir les paramètres, sans nouvelle recherche de leurs hyperparamètres. Les résultats incluent des checkpoints par site/partition (reprise possible), la grille et les hyperparamètres retenus, les diagnostics locaux d et lambda, les RMSE appariés, la synthèse CSV et le bootstrap. Les résultats d'une campagne ne préjugent pas d'une amélioration. Ne pas choisir de nouveau réglage après observation du test.

Tests réalisés avant livraison : trois tests unitaires (comparaison avec les fonctions mathématiques originales, deux pipelines synthétiques dont contrôle de fuite et rejet d'un score de référence altéré), gel des deux plans sur les archives de référence réelles. Pas de réexécution sur les CSV réels dans l'environnement de préparation.
