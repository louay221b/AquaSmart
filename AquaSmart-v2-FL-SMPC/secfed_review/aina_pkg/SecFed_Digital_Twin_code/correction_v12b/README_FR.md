# V12B — Cold start des Digital Twins AquaSmart

Extension additive au code original fourni dans SecFed_Digital_Twin_code(2).zip. Aucun fichier original n'est modifié. Le dossier racine de cette archive est autonome; ne pas écraser les dossiers V11 du dépôt.

## Protocole
- Même CSV (SHA-256 LF), huit bassins, 5 554 fenêtres historiques et 4 891 fenêtres test, même horizon de 1 h, même prétraitement et coupure du 10 août 2021 que le manifeste original.
- Leave-one-pond-out : sept donneurs utilisent leurs fenêtres d'entraînement originales; le huitième est exclu du modèle global et de son scaler. Chaque bassin est cible à tour de rôle. 5 seeds, 40 modèles collectifs, 240 scénarios.
- Caps 0/5/10/25/50/100 fenêtres étiquetées : préfixes chronologiques imbriqués du pool historique cible, identiques entre seeds. Les fenêtres se chevauchent. Zéro signifie aucune fenêtre d'entraînement étiquetée, pas absence de télémétrie courante. Le test commun reste postérieur au cutoff; ce n'est pas une simulation prospective à partir de la première observation.
- FedAvg et personnalisation SGD gardent les paramètres originaux. Baselines : persistence (delta=0), moyenne des deltas donneurs, moyenne locale, ridge snapshot, ridge historique local et ridge historique avec scaler donneur. Pas de sélection sur le test. Critère principal : macro-RMSE cible et gain apparié face à ridge historique; comparer aussi à persistence et FedAvg global. Micro-RMSE calculée par seed puis moyennée. Les seeds ne constituent pas des répétitions temporelles indépendantes.
- Contrôle additionnel : reproduction plaintext des cinq runs originaux à cohorte complète, séparée de V12B. Comparer les moyennes obtenues au tableau 8 du manuscrit; ne pas interpréter V12B si la reproduction diverge sans explication.
- V12B est une expérience exploratoire de transfert en clair, non une nouvelle démonstration cryptographique. La couche sécurisée sera évaluée séparément. Les CSV et les anciens résultats ne sont pas inclus.

## Windows PowerShell
Depuis le dossier `SecFed_Digital_Twin_code` extrait dans `aina_pkg` :

```powershell
python -m pip install -r requirements.txt
python -m unittest discover -s correction_v12b/tests -v
python correction_v12b/run_transfer_do.py --phase freeze --output-dir transfer_v12b_results
$hash = (Get-FileHash transfer_v12b_results/v12b_plan.json -Algorithm SHA256).Hash.ToLower()
python correction_v12b/run_transfer_do.py --phase test --dataset-dir ../../../dataset --output-dir transfer_v12b_results --plan-sha256 $hash --accept-retrospective-test
Compress-Archive -Path transfer_v12b_results\* -DestinationPath SecFed_V12B_results.zip
```

Si les dépendances épinglées sont déjà installées, inutile de réinstaller. Le chemin `../../../dataset` suppose l'extraction dans `aina_pkg/SecFed_Digital_Twin_code`; sinon utiliser un chemin absolu. Si un run échoue après création du contrôle, utiliser un nouveau dossier de sortie et refaire freeze; ne pas écraser les artefacts antérieurs. Le run V12B ne nécessite pas Bubblewrap/WSL. Pour reproduire les anciens runs sécurisés, suivre le README original.

## Sorties
- `v12b_plan.json` : protocole, empreintes du code et du manifeste.
- `v12b_original_control.json` : reproduction numérique plaintext du benchmark DO à cohorte complète.
- `v12b_results.json` : résultats individuels, donneurs et tailles de données, résumés.
- `v12b_summary.csv` : macro/micro-RMSE, gains et victoires appariées.

Six tests unitaires sur données synthétiques ont réussi; le freeze a été vérifié. Les CSV réels n'étaient pas disponibles lors de la préparation de cette extension. Aucun score V12B n'est précalculé.
