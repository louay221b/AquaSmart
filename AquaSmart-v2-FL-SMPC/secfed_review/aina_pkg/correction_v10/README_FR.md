# SecFed V10 — expérience « Pourquoi fédérer ? » (rareté des données locales)

**Objectif scientifique.** Vérifier si FedAvg suivi d'une personnalisation SGD apporte une valeur ajoutée par rapport à un modèle Ridge entraîné exclusivement sur les données locales, lorsque chaque site dispose de peu d'exemples. Aucune amélioration n'est présupposée. Les résultats sont une **analyse exploratoire rétrospective** sur les jeux et fenêtres test déjà étudiés ; ils ne constituent pas une évaluation confirmatoire indépendante.

## Protocole fixé avant le test

- Unité d'échantillonnage : **intervalles de poids** en aquaculture (5, 10, 15, 20, 30, tous) ; **building-hours** sur BDG2 (25, 50, 100, 300, 1000, 3000 observations/site).
- Cohortes et calendriers strictement identiques à V5/V6. Même test chronologique complet à tous les caps, non utilisé pour choisir les paramètres. Pour V5, la partition originale **fit+inner-validation** sert de pool de réentraînement comme dans V5 ; pour BDG2, le pool original de 3 000 observations tirées de fit+validation comme dans V6.
- Cinq seeds [0,1,2,3,4] ; choix déterministe, aléatoire uniforme et **emboîté** au sein de chaque pool d'entraînement ; les observations sélectionnées sont identiques pour Local Ridge, FedAvg, Personalized SGD et Local Mean.
- Recalcul de l'imputation et de la mise à l'échelle sur le **seul sous-échantillon d'entraînement choisi** ; le prétraitement reste cependant mutualisé entre clients et **n'est pas privé**.
- Hyperparamètres par seed **figés à ceux déjà sélectionnés par V5/V6 sur la validation**, pour isoler l'effet du volume de données : ce n'est pas une recherche du meilleur hyperparamétrage pour chaque cap. Une étude complémentaire avec réoptimisation sur validation indépendante serait nécessaire pour revendiquer une comparaison complète des méthodes en régime rare.
- Modèles évalués : `local_ridge_common`, `fedavg`, `personalized_sgd`, `local_mean`. Le chemin FL est en clair pour cette étude de performance prédictive ; **ne pas présenter ce test comme une nouvelle exécution cryptographique SMPC**. L'équivalence numérique de l'agrégation cryptographique a déjà été mesurée en V7.
- Critère principal : test **micro-RMSE**. Secondaires : macro-RMSE, nombre de sites où la personnalisation fait mieux que la Ridge locale, moyennes et SD sur seeds. Les cinq seeds ne sont **pas des réplications temporelles indépendantes**.
- **Reproduction de contrôle :** le point de cap maximum doit reproduire les scores originaux V5/V6 (tolérance absolue 1e-6), faute de quoi le script s'arrête et ne livre pas un fichier de résultats utilisable.
- Le code exige le manifeste V5/V6 original et vérifie la compatibilité des empreintes des CSV (comme les scripts originaux).

## Installation

Extraire `correction_v10/` à côté de `correction_v1/` ... `correction_v9/` et `sims/` dans `AquaSmart-v2-FL-SMPC/secfed_review/aina_pkg/`.

Depuis ce dossier, avec ton environnement virtuel Windows activé :

```powershell
python -m pip install -r requirements.txt
python -m unittest discover -s correction_v10/tests -v
```

## Aquaculture : préparer le plan, puis l'exécuter

Le CSV local d'origine doit se trouver dans `AquaSmart-v2-FL-SMPC/dataset/`.

```powershell
python correction_v10/run_scarcity.py --dataset aquaculture --phase freeze --output-dir scarcity_results
```

La commande affiche un SHA-256. Remplacer `<SHA_AQUA>` par l'empreinte affichée :

```powershell
python correction_v10/run_scarcity.py --dataset aquaculture --phase test --dataset-dir ../../dataset --output-dir scarcity_results --plan-sha256 <SHA_AQUA> --accept-retrospective-test
python correction_v10/plot_scarcity.py --results scarcity_results/aquaculture_scarcity_test.json --output-dir scarcity_results/figures_aqua
```

Sous PowerShell, utiliser le SHA sans chevrons (`--plan-sha256 abc123...`). Le dossier `../../dataset` est relatif à `aina_pkg` et suppose la structure du dépôt fournie.

## BDG2 : préparer le plan, puis l'exécuter

Le dossier local `bdg2_dataset/` doit contenir `metadata.csv`, `weather.csv`, `electricity.csv` et correspondre aux SHA-256 consignés dans l'audit V6. Prend beaucoup plus de temps que l'étude aquacole, car l'évaluation porte sur toutes les heures de test.

```powershell
python correction_v10/run_scarcity.py --dataset bdg2 --phase freeze --output-dir scarcity_results
python correction_v10/run_scarcity.py --dataset bdg2 --phase test --dataset-dir bdg2_dataset --output-dir scarcity_results --plan-sha256 <SHA_BDG2> --accept-retrospective-test
python correction_v10/plot_scarcity.py --results scarcity_results/bdg2_scarcity_test.json --output-dir scarcity_results/figures_bdg2
```

Remplacer `<SHA_BDG2>` par le hash imprimé à l'étape freeze. Vérifier le chemin réel vers les fichiers BDG2.

## Fichiers produits

- `*_scarcity_plan.json` : plan pré-enregistré, options gelées et signature des manifestes V5/V6.
- `*_scarcity_test.json` : résultats **réellement calculés** pour chaque seed et cap, RMSE micro/macro et par site, contrôle de reproduction du scénario pleine taille.
- `scarcity_micro_macro.pdf/png` : deux courbes comparatives avec moyenne et ±1 SD sur seeds.
- `scarcity_relative_gain.pdf/png` : avantage micro-RMSE de Local Ridge − Personalized FL (positif = personnalisation favorable).
- `scarcity_summary.csv` : tableau analytique de toutes les méthodes et caps.

Les scripts **ne contiennent aucun résultat de l'expérience de rareté pré-calculé**. Aucun graphique ne sera produit avant le calcul avec les datasets réels.

## Interprétation et limites

Si le FL gagne avec peu d'exemples, c'est un **indice exploratoire** d'utilité dans ce régime, pas une preuve universelle ni un résultat confirmatoire indépendant. Si la Ridge locale gagne, publier également ce résultat et réduire la portée des revendications sur l'avantage du FL.

Les hyperparamètres sont hérités des campagnes complètes V5/V6 et peuvent défavoriser certaines méthodes à petits caps. La personnalisation est post-entraînement. Le contrôleur expérimental peut voir les contributions ; cette étude ne teste pas la confidentialité de bout en bout. Les données aquacoles sont des estimations contemporaines `log1p(fish_weight_g)` et non une prédiction de ration future ; BDG2 utilise `log1p(kWh)`.

## Lancement automatisé sous PowerShell (optionnel)

Depuis `aina_pkg`, avec l'environnement virtuel activé, le helper vérifie l'accord pour la réévaluation rétrospective, prépare le plan s'il est absent, calcule le SHA-256 du plan, lance le test, puis génère les figures. Il refuse d'écraser les résultats existants.

```powershell
.\correction_v10\run_windows.ps1 -Dataset aquaculture -DatasetDir "../../dataset" -AcceptRetrospectiveTest
.\correction_v10\run_windows.ps1 -Dataset bdg2 -DatasetDir "bdg2_dataset" -AcceptRetrospectiveTest
```

Si la politique PowerShell bloque les scripts, utiliser les commandes Python explicites ci-dessus ; ne change pas les règles de sécurité de ton poste uniquement pour ce helper.
