# SecFed V12A — Transfert vers un site BDG2 à données rares

Extraire `correction_v12` dans `AquaSmart-v2-FL-SMPC/secfed_review/aina_pkg`, à côté de `correction_v10`. Ne remplace aucun fichier V1–V11. Utilise les dépendances déjà installées et le manifeste V6 fourni par V10.

Depuis `aina_pkg`, dans PowerShell :

```powershell
python -m unittest discover -s correction_v12/tests -v
python correction_v12/run_transfer.py --phase freeze --output-dir transfer_v12a_results
$hash = (Get-FileHash transfer_v12a_results/v12a_plan.json -Algorithm SHA256).Hash.ToLower()
python correction_v12/run_transfer.py --phase test --dataset-dir bdg2_dataset --output-dir transfer_v12a_results --plan-sha256 $hash --accept-retrospective-test
```

Le dossier BDG2 doit contenir les mêmes CSV que V6, validés par l'audit. Si le dossier est ailleurs, utiliser son chemin réel. Le programme évalue 15 sites × 5 seeds × 6 caps, avec un modèle collectif entraîné uniquement sur les 14 autres sites par seed/site. Les résultats sont exclusivement ceux du site cible. Le script compare aussi la moyenne des donneurs à zéro observation et une Ridge avec le scaler partagé pour contrôler l'effet du prétraitement. Les résultats ne sont jamais écrasés.

Sorties : `v12a_plan.json`, `v12a_results.json` (450 scénarios et scores individuels), `v12a_summary.csv` (moyennes, gains appariés, victoires/défaites). Les configurations sont héritées de V6, donc la sélection historique a pu inclure les sites cibles. Les tests temporels ont déjà été examinés ; c'est une expérience rétrospective, pas une validation indépendante de nouveaux sites. Les sous-échantillons sont emboîtés et aléatoires, pas une simulation de l'arrivée chronologique. L'entraînement est en clair : pas de nouvelle preuve cryptographique. Les tests unitaires ne remplacent pas l'exécution sur les vrais CSV.
