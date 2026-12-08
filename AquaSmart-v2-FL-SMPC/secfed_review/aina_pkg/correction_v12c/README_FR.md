# SecFed V12C — personnalisation adaptative et validation temporelle

Extension indépendante à extraire **dans aina_pkg**, à côté de `correction_v10`, `correction_v12` et `SecFed_Digital_Twin_code`. Ne modifie aucun fichier V1–V12B. Python/Windows, numpy et pandas déjà installés. Le code réutilise `SecFed_Digital_Twin_code/sims/rcore.py` (FedAvg) et le prétraitement DO original. BDG2 utilise le manifeste V6 dans `correction_v10/references/v6_bdg2_manifest.json` et la même construction de variables/filtrage que V6. Il lit les trois CSV par blocs, une seule fois par lancement, avec des réservoirs aléatoires bornés pour les donneurs; l'ordre chronologique est conservé pour les préfixes locaux. Les empreintes des données originales sont vérifiées. Ne pas substituer un CSV modifié.

## Démarrage PowerShell depuis aina_pkg

```powershell
python -m unittest discover -s correction_v12c/tests -v
python correction_v12c/run_v12c.py --dataset do --phase freeze --output-dir transfer_v12c_do
$hashDO = (Get-FileHash transfer_v12c_do/v12c_plan.json -Algorithm SHA256).Hash.ToLower()
python correction_v12c/run_v12c.py --dataset do --phase test --dataset-dir ../../dataset --output-dir transfer_v12c_do --plan-sha256 $hashDO --accept-retrospective-test
```

Puis BDG2 :

```powershell
python correction_v12c/run_v12c.py --dataset bdg2 --phase freeze --output-dir transfer_v12c_bdg2
$hashBDG = (Get-FileHash transfer_v12c_bdg2/v12c_plan.json -Algorithm SHA256).Hash.ToLower()
python correction_v12c/run_v12c.py --dataset bdg2 --phase test --dataset-dir bdg2_dataset --output-dir transfer_v12c_bdg2 --plan-sha256 $hashBDG --accept-retrospective-test
```

`--phase audit` avec les mêmes arguments que `test` ne lance pas les modèles : vérifie les données et écrit `coverage.json`. `test` effectue automatiquement cet audit avant l'entraînement. Si un fold est entièrement inéligible, le programme s'arrête : transmettre `coverage.json`, sans changer de dates après inspection des scores. Un site avec moins de 100 observations locales ne produit que les caps réalisables, et les tailles de cohorte sont indiquées par cap et fold. Reprendre avec la **même commande test**, même plan et même dossier si interrompu : les checkpoints JSON terminés par cible sont repris, pas les cibles interrompues; les données sont relues. Ne pas relancer freeze dans un dossier existant. Pour une version modifiée du code utiliser un nouveau dossier.

```powershell
Compress-Archive -Path transfer_v12c_do,transfer_v12c_bdg2 -DestinationPath SecFed_V12C_results.zip
```

## Protocole gelé

Pour chaque dataset deux folds d'évaluation successifs : DO (coupures internes 10 et 20 juillet 2021, coupures externes 20 juillet et 10 août 2021; évaluations entre 20 juillet et 10 août puis après 10 août); BDG2 (coupures internes 1er juillet 2016 et 1er janvier 2017, coupures externes 1er janvier et 1er juillet 2017; évaluations premier et second semestres 2017). DO sépare les bins avant replay; aucun chevauchement entre train et test. BDG2 retire les deux jours précédant chaque frontière pertinente. Dans le rolling-origin, une période évaluée au fold précédent peut devenir une période d'entraînement au fold suivant; aucune sélection de paramètres sur les scores de test. Les calendriers restent rétrospectifs et non indépendants de l'historique de recherche.

Pour chaque cible externe, les donneurs matures ont au moins 100 observations aux deux coupures d'entraînement. La cible est exclue de la normalisation, de l'entraînement global et du tuning. Deux pseudo-cibles internes sont choisies déterministement parmi les donneurs ayant au moins 20 observations de validation. Les modèles internes excluent la cible externe et la pseudo-cible interne. Le tuning utilise uniquement la validation temporelle des pseudo-cibles et le seed 0; les modèles finaux sont refaits avec les cinq seeds. Le choix des deux pseudo-cibles est une réduction de coût (pas une validation exhaustive leave-two-out). Une cible externe a besoin de >=5 observations avant la coupure et >=20 observations de test; au moins trois donneurs et deux pseudo-cibles sont nécessaires. Les exclusions sont déclarées par l'audit, non basées sur les erreurs. On ne consulte jamais des labels de validation supplémentaires de la cible externe. Calibrations imbriquées préfixes 0,5,10,25,50,100. Pour BDG2, n désigne des building-hours, potentiellement simultanées, pas des heures distinctes. Donneurs BDG2: échantillon uniforme borné de 3000 lignes par étape et seed. Donneurs DO: toutes les fenêtres disponibles. Ces choix diffèrent de V12A/V12B; une comparaison directe des scores avec les anciens résultats n'est pas une ablation contrôlée.

## Méthodes et sélection

- Moyenne des donneurs; FedAvg global (grille alpha, learning rate, rounds); Persistence pour DO.
- Moyenne locale, Ridge locale, Ridge à normalisation donneurs et Snapshot Ridge pour DO: alpha sélectionné par cap sur les pseudo-cibles; la Ridge locale n'utilise que les n lignes de la cible pour ajuster ses coefficients et sa normalisation, mais bénéficie d'hyperparamètres choisis sur donneurs pour une comparaison conservatrice.
- FedAvg + SGD local: choix de learning rate et epochs par cap, alpha global.
- Proximale fixe: MSE + alpha||slopes||² + lambda||theta-theta_global||².
- Proximale data-aware: lambda=c/(n+1).
- Proximale data/compatibility-aware: lambda=c/(n+1)*clip(RMSE_donneur_train/max(RMSE_global_sur_calibration,1e-8),0.25,4). Hypothèse: un écart plus fort au modèle global diminue l'ancrage; peut être défavorable, à tester. c et lambda choisis séparément pour chaque famille en moyenne sur caps positifs de validation, avec erreur relative au global pour pondérer les caps.
- Sélection: choisit par cap parmi les méthodes disponibles selon les résultats de validation des pseudo-cibles, y compris Persistence en DO; aucun oracle de test et pas de choix à partir des scores de la cible. Ce sélecteur est dépendant du cap et de la population donneuse, pas une garantie individuelle contre le negative transfer.

Les grilles complètes figurent dans le plan JSON. Les résultats de tuning sont conservés dans les checkpoints. Toutes les familles sont rapportées, même défavorables. A zéro observation, aucun modèle local n'est ajusté. Les méthodes à zéro données incluent les baselines constantes et, pour DO, Persistence utilise la dernière mesure courante. Le transfert est en clair; pas de nouvelle preuve de confidentialité. V12D sera nécessaire pour l'architecture cryptographique.

## Sorties

`v12c_plan.json`, `coverage.json`, `checkpoints/` (tuning, hyperparamètres, scores quotidiens SSE et effectifs, résultats), `v12c_results.json`, `v12c_summary.csv` (moyenne égale des RMSE cible-seed, victoires, gains par cap et fold), `v12c_bootstrap.csv` (intervalles descriptifs à 95% des gains absolus conditionnels aux modèles ajustés, bootstrap mobile de blocs de 7 jours, 500 tirages communs aux méthodes et sites; un tirage sans observation sur un site est écarté et décompté). Les seeds ne sont pas des réplications indépendantes. La couverture du bootstrap peut être insuffisante; absence de ligne signifie comparaison indisponible ou calendrier trop court. DO ajoute une sensibilité sur origines horaires multiples de quatre, sans chevauchement des heures brutes au sein d'un site; cette analyse ne rend pas les observations indépendantes. Les checkpoints peuvent contenir des statistiques de performance par site: ne pas publier automatiquement comme données privées.

## Vérification locale avant distribution

8 tests unitaires/synthétiques: cohérence des moments, régularisation, réservoir, exclusion de la cible, invariance du tuning aux résultats de test, zero-shot, lecteur BDG2/calendrier/empreinte et replay DO/non-chevauchement. Une intégration synthétique de 30 scénarios avec la fonction FedAvg originale et un freeze DO ont été réalisés. Pas d'exécution sur les CSV réels dans cet environnement. Ni les scores ni le temps réel d'exécution ne sont garantis.
