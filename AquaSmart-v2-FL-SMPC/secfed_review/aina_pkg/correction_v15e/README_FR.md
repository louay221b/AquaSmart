# SecFed V15E — Validation prédictive sur toutes les observations éligibles

Cette extension ne modifie aucun fichier V14–V15D et n'effectue pas de nouveaux rounds SMPC. Elle valide en clair les estimateurs précédemment intégrés à SMPC (V15B/C), sur le cache original et sur le dataset BDG2 2016–2017 complet. Elle ne prouve pas l'équivalence cryptographique ni les coûts du SMPC sur toutes les observations. Une telle campagne serait une validation distincte.

## Protocole

- Même filtre que V15A : bâtiment identifié et surface finie strictement positive, consommation finie strictement positive, trois observations météo finies, années 2016–2017, sept features identiques, cible log1p. Toutes les observations éligibles sont conservées, y compris celles au-delà de 1500 par site-mois. Les zéros et les relevés météo manquants restent exclus. Pas d'imputation. Pas de nouvelles données.
- SHA-256 des trois CSV bruts comparés au manifeste V6; 360 blocs mensuels écrits par flux sur disque, taille et SHA vérifiés avant usage. Le cache V15A préexistant est vérifié séparément. Garder le cache complet local (quelques Go possibles); ne pas l'envoyer. Prévoir de l'espace disque et exécuter sous WSL2. Aucun pickle externe non fiable.
- Deux fenêtres: apprentissage Jan–Déc 2016, test Jan–Déc 2017; apprentissage Avr 2016–Mar 2017, test Avr–Déc 2017. Les fenêtres se recouvrent; ne pas les agréger comme des répétitions indépendantes. 14 sites donateurs, cible entièrement exclue des statistiques collectives.
- Cold start: labels tirés sans remise dans l'historique du site cible (strictement avant le test); caps imbriqués 0/5/10/20/50/100; EB diagonal, complet, isotrope; ridge régional, local fixe et ajusté, proximal ajusté, FedAvg full-batch. Le FedAvg est un nouveau comparateur déterministe 40 rounds et 3 pas locaux à LR borné par la courbure; il n'est PAS la reproduction du FedAvg minibatch V14. Ridge/EB statiques non clippés comme V15A; modèle dynamique clippé comme V15C. Même alpha 0.1, sauf sélection locale LOO sur les labels passés. Le modèle régional statique n'est pas appelé Secure Ridge car cette campagne est en clair.
- Dynamique: prédire le mois entier avant d'acquérir les 20/100 labels du mois, puis actualiser. Même KF-site/global/Q=0 et six comparateurs conventionnels V15C (9 méthodes au total), plus 4 comparateurs à hyperparamètres ajustés sur l'historique des labels déjà disponibles (13). Les comparateurs partent du modèle régional sans label. Six scénarios: aucun ajout, décalages 0.3/1, montée progressive à 1, décalage récurrent 1, amplification par 1.5 des résidus au modèle régional fixe. Dérive injectée à partir du 6e mois de test. L'amplification des résidus est un stress synthétique et non une preuve d'une dérive de variance pure. Scénario sans injection = variations réelles observées, mais pas de labels de panne ni de vérité terrain attestée.
- RMSE exacte sur toutes les observations via moments suffisants (aucun échantillonnage de test), MAE/couverture/largeur pour KF-site et KF-global calculées sur toutes les lignes en blocs. Le détecteur V15C est inchangé. Pas de correction V15F ni d'affirmation de détection d'événements réels. Comparaison des RMSE, couvertures et alertes du cache original, première fenêtre, trois scénarios originaux, à tous les CSV de référence (tolérance absolue 1e-7). Les différences sample/full incluent l'effet du changement des ensembles de labels, des donateurs et des observations de test; elles n'isolent pas causalement un seul facteur.
- IC descriptifs à 95% par bootstrap apparié des sites (5000 réplications), moyenne des mois et graines au niveau du site; aucune indépendance supposée entre mois ou graines. Les cohortes de donateurs se chevauchent, donc ces IC ne sont pas des garanties de généralisation. Comparaison de toutes les baselines séparément. Aucun seuil de gain imposé pour déclarer le run réussi: résultats négatifs conservés.

## Exécution

Depuis aina_pkg, après activation de ~/.venvs/secfed-v12d :

```
python -m unittest discover -s correction_v15e/tests -v
python correction_v15e/run_v15e.py --phase freeze --output-dir transfer_v15e_quick
HASH_V15E=$(sha256sum transfer_v15e_quick/v15e_plan.json | cut -d' ' -f1)
python correction_v15e/run_v15e.py --phase run --dataset-dir bdg2_dataset --sample-cache work_v15a/bdg2_cache.pkl --work-dir work_v15e_full_cache --output-dir transfer_v15e_quick --plan-sha256 "$HASH_V15E"
```

Quick = 2 cibles, 1 graine, deux fenêtres, deux modes; le cache complet est construit une fois. Si status.json indique complete :

```
python correction_v15e/run_v15e.py --phase freeze --full --output-dir transfer_v15e_full
HASH_V15E=$(sha256sum transfer_v15e_full/v15e_plan.json | cut -d' ' -f1)
python correction_v15e/run_v15e.py --phase run --dataset-dir bdg2_dataset --sample-cache work_v15a/bdg2_cache.pkl --work-dir work_v15e_full_cache --output-dir transfer_v15e_full --plan-sha256 "$HASH_V15E"
python -m zipfile -c SecFed_V15E_results.zip transfer_v15e_quick transfer_v15e_full
python -m zipfile -t SecFed_V15E_results.zip
```

Full : 60 commissions en clair, 13 800 scores cold-start, 491 400 RMSE mensuelles, 75 600 scores de monitoring et 75 600 scores d'intervalles. Toutes les campagnes sont disjointes dans leurs répertoires; Quick est un sous-ensemble, ne pas le compter deux fois. Les checkpoints et les CSV ne contiennent pas de lignes brutes. Les fichiers cache ne sont pas envoyés. Les résultats agrégés ne sont pas anonymisés par DP; ne pas les publier sans autorisation.

## Validation locale

Tests synthétiques: conservation exacte du nombre de lignes au-delà du cap original, identité du scoring par moments, reproduction de la mathématique V15C et des métriques, sélection LOO, structure du protocole et bootstrap. Aucun CSV brut BDG2 fourni dans l'environnement de préparation; campagne réelle à lancer sur la machine utilisateur. Les fichiers `reference_ss_math.py` et `reference_ss_eval.py` viennent de V15C fix; seul l'import local du second a été renommé. Les CSV de référence viennent de V15C (références V15A).
