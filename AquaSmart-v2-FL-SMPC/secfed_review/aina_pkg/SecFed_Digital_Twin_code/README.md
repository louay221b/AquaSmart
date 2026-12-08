# SecFed et jumeau numérique prédictif AquaSmart

Ce dossier reproduit l'expérience de prévision de l'oxygène dissous à une heure menée sur les huit bassins du cas AquaSmart. Chaque service maintient un état de trois heures consécutives, entraîne sa contribution fédérée, masque ses mises à jour et adapte localement le modèle partagé. Les services publient les statistiques nécessaires au calcul des RMSE par agrégation sécurisée.

## Récupération et emplacement des fichiers

Sous Windows, utiliser **Extraire tout** et garder le dossier `SecFed_Digital_Twin_code` à part dans le projet AquaSmart. Lancer les scripts depuis ce dossier. Le module principal du jumeau est `correction_v11/pond_twin.py`. Le plan du rejeu se trouve dans `correction_v11/pond_twin_plan.json`. Les scripts `correction_v11/run_lab.py` et `correction_v11/verify_replay.py` exécutent et vérifient l'expérience.

Les sources Python peuvent être ouvertes sous Windows. Pour reproduire l'exécution à clients isolés, utiliser Linux, par exemple WSL si Bubblewrap et les espaces de noms utilisateur y sont disponibles. Indiquer le chemin du dossier `dataset` du dépôt AquaSmart dans les commandes ci-dessous.

## Reproduction sous Linux

Utiliser Python 3.12 et Bubblewrap avec espaces de noms utilisateur activés. Les CSV des huit bassins se trouvent dans le répertoire `AquaSmart-v2-FL-SMPC/dataset` du dépôt AquaSmart. Le manifeste fixe les empreintes et accepte les fins de ligne LF ou CRLF. Le code V11 de référence provient du commit `7dd2d3aa70835bc84a0789e3b144bcce3c5d1989`.

Depuis le dossier `SecFed_Digital_Twin_code`, exécuter les commandes suivantes avec un chemin de sortie neuf. Le vérificateur charge les fichiers publics hors du coordinateur pour comparer le résultat à une exécution en clair.

```bash
python3 -m pip install -r requirements.txt
dataset_dir=/chemin/vers/AquaSmart/AquaSmart-v2-FL-SMPC/dataset
mkdir -p replay

for seed in 0 1 2 3 4; do
  python3 correction_v11/run_lab.py \
    --dataset-dir "$dataset_dir" --plan correction_v11/pond_twin_plan.json \
    --seed "$seed" --output "replay/seed${seed}_coordinator.json"
  python3 correction_v11/verify_replay.py \
    --dataset-dir "$dataset_dir" --plan correction_v11/pond_twin_plan.json \
    --result "replay/seed${seed}_coordinator.json" --output "replay/seed${seed}_verified.json"
done
```

Les commandes produisent cinq comparaisons cryptographiques de 40 rounds et leurs journaux d'agrégation dans le dossier `replay`. Les graines changent l'ordre de SGD sur le même découpage temporel. Le laboratoire utilise huit services isolés sur un hôte Linux. Pour une inférence locale, `PondState.observe` reçoit une moyenne horaire complète. Après trois heures consécutives, `PondState.forecast` utilise les paramètres et la normalisation de la sortie privée du client. `run_lab.py` efface ses répertoires temporaires, y compris les sorties privées.

Les mesures et scores sont exprimés sur l'échelle enregistrée, compte tenu de l'écart entre certains en-têtes CSV et l'article de la source. La prévision est évaluée uniquement lorsque l'historique et la cible horaire sont observés. Le rejeu ne teste ni les délais de télémétrie réels ni le retour de commande vers le bassin.

[CSV du dépôt AquaSmart](https://github.com/louay221b/AquaSmart/tree/research/improve-experiments/AquaSmart-v2-FL-SMPC/dataset)

[Jeu de données d’origine publié par Udanor et al.](https://doi.org/10.34740/kaggle/dsv/2681778)

## Analyse par bassin

Exécuter les commandes suivantes après le rejeu. Elles reconstruisent les erreurs à partir des journaux du coordinateur et des données publiques, puis génèrent la figure.

```bash
PYTHONPATH=correction_v11 python3 diagnostics/pond_diagnostics.py \
  --dataset-dir "$dataset_dir" --plan correction_v11/pond_twin_plan.json \
  --results-dir replay --output pond_metrics.csv
python3 -m pip install matplotlib==3.10.8
python3 diagnostics/plot_pond_diagnostics.py --csv pond_metrics.csv --output fig_twin_pond_errors.pdf
```
