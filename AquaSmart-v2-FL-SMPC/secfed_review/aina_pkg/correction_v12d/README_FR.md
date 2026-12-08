# V12D — Secure Knowledge Transfer

Extension indépendante de V12C. Aucun fichier historique n'est modifié. Le pilote choisit deux cibles par période et dataset selon un ordre SHA-256 fixe, seed 0, sans consulter les scores de test. Les configurations et sélections sont reprises des checkpoints V12C. `--full` (sur freeze ET test, dans un nouveau dossier) étend à toutes les cibles et seeds, jusqu'à 230 entraînements. Chaque modèle collectif est réutilisé pour tous les budgets locaux disponibles. Ne pas généraliser les résultats du pilote à tous les 1375 scénarios.

## Hypothèses et limites

- Hôte, préparateur des partitions et vérificateur hors ligne de confiance. Ils lisent les données afin de reproduire exactement V12C et d'établir la référence en clair. Le préparateur fournit uniquement les lignes d'entraînement du donneur à son sandbox. Ce n'est pas une protection contre l'administrateur hôte ni une démonstration de prétraitement distribué de bout en bout.
- Le coordinateur est un processus distinct et n'a pas les lignes des donneurs, les clés privées des donneurs, les fenêtres de calibration de la cible ni les moments de test. Le coordinateur observe les effectifs publics, les agrégats autorisés et les messages masqués. La cible reçoit uniquement les agrégats autorisés et adapte/évalue dans un sandbox séparé. Le vérificateur recueille les scores, pas les données de calibration. Le tuning V12C est hors ligne et en clair; V12D protège le réentraînement collectif avec paramètres gelés, pas la recherche des paramètres.
- Réutilisation du protocole V11, roster fixe, signatures Ed25519, clés éphémères X25519, masques pair à pair et mTLS. Enrôlement V11 adapté aux vérifications X.509 strictes (SKI, AKI, KeyUsage). Pas de récupération de dropout; échec/abandon si participation incomplète. Pas de garantie contre collusion, empoisonnement, inférence depuis les agrégats ou différences entre rosters, ni confidentialité différentielle. Hôte partagé, pas de déploiement multisite physique.
- Agrégation de moyenne X et y, variance centrée, puis poids FedAvg à chaque round, enfin MSE d'entraînement des donneurs pour la compatibilité. Normalisation à deux passes pour limiter l'annulation numérique. Quantification 1e12 pour statistiques et 1e8 pour paramètres; contrôle d'équivalence absolu 1e-5 pour les paramètres de chaque round, scaler, moyenne y, RMSE donneurs et RMSE des méthodes cibles. Si le contrôle échoue, conserver le résultat et l'analyser; ne pas augmenter arbitrairement la tolérance.
- Mesure des octets des trames applicatives V11 (pas des octets réseau TLS/TCP/IP), du temps de provisionnement et du temps de l'entraînement sécurisé sur une seule machine. Le temps plaintext est le calcul local de référence, pas une baseline distribuée mTLS. Le temps de prétraitement et l'évaluation de la cible ne sont pas inclus dans le temps d'entraînement sécurisé.
- Clés, certificats et lignes de travail temporaires supprimés en fin de chaque run (pas d'effacement forensique garanti). Les sorties comportent des modèles collectifs et scores par cible: ne pas diffuser si considérés sensibles.

## Exécution (WSL2 Linux)

Depuis PowerShell dans `aina_pkg`, extraire le zip à la racine. Ne pas renommer les dossiers V12C ni `SecFed_Digital_Twin_code`. Vérifier sous Windows les versions utilisées pour V12C: `python -c "import numpy,pandas; print(numpy.__version__,pandas.__version__)"`. Dans WSL, réutiliser de préférence l'environnement Linux V11 s'il contient les dépendances compatibles. Sinon, exemple:

```bash
sudo apt update
sudo apt install -y bubblewrap python3-venv
python3 -m venv ~/.venvs/secfed-v12d
source ~/.venvs/secfed-v12d/bin/activate
python -m pip install numpy pandas cryptography
cd /mnt/c/Users/dell/AquaSmart/AquaSmart-v2-FL-SMPC/secfed_review/aina_pkg
```

Si possible installer les mêmes versions numpy/pandas qu'en V12C. Les divergences de replay sont bloquées avant le lancement cryptographique. Tester d'abord le mTLS et le vrai sandbox (pas de fallback en mode campagne):

```bash
SECFED_TEST_ISOLATED=1 python -m unittest discover -s correction_v12d/tests -v
```

Puis AquaSmart:

```bash
python correction_v12d/run_v12d.py --dataset do --phase freeze --reference-dir transfer_v12c_do --output-dir transfer_v12d_do
HASH_DO=$(sha256sum transfer_v12d_do/v12d_plan.json | cut -d' ' -f1)
python correction_v12d/run_v12d.py --dataset do --phase test --dataset-dir ../../dataset --reference-dir transfer_v12c_do --output-dir transfer_v12d_do --plan-sha256 "$HASH_DO"
```

BDG2:

```bash
python correction_v12d/run_v12d.py --dataset bdg2 --phase freeze --reference-dir transfer_v12c_bdg2 --output-dir transfer_v12d_bdg2
HASH_BDG=$(sha256sum transfer_v12d_bdg2/v12d_plan.json | cut -d' ' -f1)
python correction_v12d/run_v12d.py --dataset bdg2 --phase test --dataset-dir bdg2_dataset --reference-dir transfer_v12c_bdg2 --output-dir transfer_v12d_bdg2 --plan-sha256 "$HASH_BDG"
```

En cas d'interruption, relancer la commande test avec le même plan; les checkpoints terminés seront repris. Si le sandbox échoue (permissions user namespace/AppArmor, etc.), transmettre les logs et ne pas désactiver l'isolation. Si le plan existe, ne pas refaire freeze. Ne pas modifier V12C ni ses manifests, les empreintes sont vérifiées. Le pilote n'implique pas de nouveau tuning.

Depuis PowerShell dans `aina_pkg` après les deux campagnes:

```powershell
Compress-Archive -Path transfer_v12d_do,transfer_v12d_bdg2 -DestinationPath SecFed_V12D_results.zip
```

Fichiers: v12d_plan.json, v12d_results.json, v12d_summary.csv, checkpoints. Ne pas joindre les secrets, fichiers d'entrée ni dataset. 
