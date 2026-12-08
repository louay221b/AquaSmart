# SecFed V15F — calibration locale et surveillance causale

Extension rétrospective de V15E, sans nouvelle opération SMPC ni modification du filtre de Kalman. Les six fichiers de référence issus de la campagne Full V15E sont verrouillés par SHA-256. Les caches locaux existants sont vérifiés par bloc. Ne transmettez pas les caches ou les labels locaux.

## Protocole
- Deux fenêtres V15E et deux modes de données (sample/full), analysés séparément. Quick: deux sites, une graine. Full: 15 sites, cinq graines. Deux budgets de labels, six scénarios.
- Rejouer les innovations KF-site avant mise à jour, avec les mêmes hyperparamètres, labels et injections. Contrôler le score signé et les alertes d'origine contre les CSV V15E, tolérance 1e-7.
- Les cinq premiers mois, identiques pour tous les scénarios, servent à la calibration locale. Pas d'alerte de surveillance pendant cette période pour les nouveaux détecteurs. La période finale de 7 ou 4 mois commence au sixième mois (injection). Les comparaisons incluent Original full horizon et Original matched (même horizon que les nouveaux détecteurs).
- Paramètres fixés dans le plan: médiane et MAD avec plancher, seuil 3, CUSUM bilatéral k=0.5 h=5, EWMA lambda=0.3 L=3 (variance nominale de démarrage), EWMA unilatéral du log de l'énergie d'innovation blanchie, avec plancher d'échelle. Ce dernier réagit à l'énergie résiduelle, y compris un biais moyen, et n'est pas un test de variance pure. Aucun seuil sélectionné sur les mois finaux.
- Critères descriptifs par mode/fenêtre/budget: taux d'alerte nominal <=10%, maximum par site <=50%, détection de la dérive forte au moins égale à celle du détecteur original sur le même horizon moins cinq points de pourcentage. Aucune garantie de passer ces critères; aucun choix automatique de gagnant.
- Rapporter alertes sur l'horizon, alertes pendant la phase active des dérives récurrentes, délais conditionnels aux détections et délais censurés. Bootstrap apparié de 5000 tirages par site, descriptif.

Attention: la période sans injection est un proxy nominal, pas une vérité terrain d'absence de dérive. La période initiale de calibration est courte. Les fenêtres et scénarios se recouvrent, les données ont déjà été analysées en V15E, donc cette expérience est exploratoire, pas une confirmation indépendante. Pas de garantie théorique de taux de fausses alertes. Les innovations utilisent seulement les labels mensuels disponibles, pas tous les labels d'évaluation.

## Exécution depuis aina_pkg sous WSL2

```bash
python -m unittest discover -s correction_v15f/tests -v
python correction_v15f/run_v15f.py --phase freeze --output-dir transfer_v15f_quick
HASH_V15F=$(sha256sum transfer_v15f_quick/v15f_plan.json | cut -d' ' -f1)
python correction_v15f/run_v15f.py --phase run --v15e-dir transfer_v15e_full --work-dir work_v15e_full_cache --sample-cache work_v15a/bdg2_cache.pkl --output-dir transfer_v15f_quick --plan-sha256 "$HASH_V15F"
python correction_v15f/run_v15f.py --phase freeze --full --output-dir transfer_v15f_full
HASH_V15F=$(sha256sum transfer_v15f_full/v15f_plan.json | cut -d' ' -f1)
python correction_v15f/run_v15f.py --phase run --v15e-dir transfer_v15e_full --work-dir work_v15e_full_cache --sample-cache work_v15a/bdg2_cache.pkl --output-dir transfer_v15f_full --plan-sha256 "$HASH_V15F"
python -m zipfile -c SecFed_V15F_results.zip transfer_v15f_quick transfer_v15f_full
python -m zipfile -t SecFed_V15F_results.zip
```

Les sorties comprennent innovations.csv, decisions.csv, trajectories.csv, calibration.csv, summary.csv, criteria.csv, paired_bootstrap.csv et status.json. Elles contiennent des scores d'innovation agrégés sur les labels locaux, qui peuvent être sensibles en production; l'export est réservé à cette expérience sur BDG2 public. Ne pas exporter ces diagnostics d'un déploiement privé sans autorisation.
