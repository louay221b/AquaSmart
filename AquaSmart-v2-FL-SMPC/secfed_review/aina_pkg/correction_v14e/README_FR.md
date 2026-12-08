# SecFed V14E — Audit des événements candidats de pesée

Audit indépendant des résultats V13/V14D. Aucune modification des fichiers existants, aucune nouvelle interpolation, aucun entraînement.

## Sources et périmètre
- Udanor et al., Data in Brief 43 (2022), 108400, DOI 10.1016/j.dib.2022.108400 : pesées physiques tous les 14 jours.
- Abdi et al., Aquaculture Journal 6(4) (2026), 62, DOI 10.3390/aquacj6040062, section 3.2 : calendrier reconstruit du 19 juin 2021, 17 dates possibles à 14 jours d'intervalle, 70 événements candidats rapportés dans les huit bassins. Ces événements ne sont pas des pesées indépendamment confirmées par des journaux physiques.
- Manifeste V5 inclus : contrôle SHA-256 de tous les CSV historiques; audit des huit bassins de la cohorte. Les données brutes doivent rester sur la machine locale.

## Exécution depuis aina_pkg sous WSL2

```bash
source ~/.venvs/secfed-v12d/bin/activate
python -m unittest discover -s correction_v14e/tests -v
python correction_v14e/audit_weighings.py --phase freeze --output-dir transfer_v14e_weight_audit_fix
HASH_WA=$(sha256sum transfer_v14e_weight_audit_fix/v14e_plan.json | cut -d' ' -f1)
python correction_v14e/audit_weighings.py --phase audit --dataset-dir ../../dataset --output-dir transfer_v14e_weight_audit_fix --plan-sha256 "$HASH_WA"
python -m zipfile -c SecFed_V14E_audit_results.zip transfer_v14e_weight_audit_fix
python -m zipfile -t SecFed_V14E_audit_results.zip
```

Le gel refuse d'écraser un plan. Pour reprendre un audit après interruption, réutiliser le plan existant et son hash. Le programme demande numpy et pandas déjà présents. Les cinq tests couvrent la priorité de created_at, les dates, l'interpolation synthétique, les conflits de labels, et le plan/les seuils. Les CSV réels n'ont pas été exécutés dans l'environnement de préparation.

## Correctif du schéma temporel (version 2)

Lorsque `created_at` et `Date` coexistent, sélectionner explicitement `created_at` (premier champ correspondant au protocole historique pour le schéma signalé). Ne pas fusionner les deux colonnes. Les autres ambiguïtés continuent à provoquer une erreur. La colonne effectivement choisie reste enregistrée dans `pond_audit.csv`. Le code ayant changé, figer un nouveau plan dans le nouveau dossier ; conserver le plan initial pour la traçabilité. Les seuils, le calendrier et les empreintes du dataset restent inchangés.

## Sorties
- `v14e_audit.json` : résumé, nombre de dates candidates, couverture, empreinte du plan.
- `candidate_events.csv` : une ligne par date candidate et bassin, poids modal, ambiguïtés, nombre de jours observés par capteur et moyenne des caractéristiques antérieures.
- `interpolation_diagnostics.csv` : comparaison descriptive entre valeurs observées hors calendrier et interpolation mathématique des deux dates candidates adjacentes présentes. Ce calcul rétrospectif n'est jamais utilisé pour créer un label ou une caractéristique.
- `pond_audit.csv` : couverture et qualité des dates/labels.
- `fold_coverage.csv` : nombre de candidats utilisables pour les partitions historiques, avec seuils alternatifs.
- `shared_sensor_diagnostics.csv` : égalités exactes des moyennes aux horodatages communs après nettoyage/clipping V5, diagnostic seulement (clipping et valeurs constantes peuvent accroître les égalités).

## Choix méthodologiques
La date seule peut porter un poids, mais ne compte jamais comme heure d'observation d'un capteur. Le temps reste celui du fichier sans conversion UTC. Aucun événement manquant n'est reconstitué. Le poids retenu est le mode unique positif inférieur à 2000 g; toute date contenant plusieurs poids valides est exclue de la couverture principale, même si un mode existe. Les six variables sont nettoyées selon les plages historiques V5, puis agrégées en moyennes horaires, journalières et enfin sur les 14 jours précédant strictement la date candidate. Une journée-capteur requiert 12 heures distinctes observées; le seuil principal exploratoire exige trois journées par capteur, et 1/7/14 journées sont également rapportées. Ce n'est pas une reproduction du protocole Abdi et al. Les seuils sont figés avant inspection des résultats. Aucune mesure de performance n'est calculée : d'abord vérifier si l'effectif et les partitions permettent une analyse de sensibilité défendable. Les dates reconstruites ne constituent pas une vérité terrain vérifiée. Ne pas remplacer les résultats V13 par ceux de l'audit.
