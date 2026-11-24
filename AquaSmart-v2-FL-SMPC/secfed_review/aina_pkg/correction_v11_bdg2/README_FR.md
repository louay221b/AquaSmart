# V11-BDG2 — SecFed avec 15 clients indépendants

**But scientifique.** Répliquer l'expérience des clients indépendants V11 sur les **15 sites BDG2** (5 seeds, paramètres V6 figés) sans retoucher FedAvg, la personnalisation ou le protocole de masquage. Chaque client lit uniquement son propre paquet de données pendant l'exécution isolée. Le coordinateur n'a pas de montage des données ou clés privées des clients.

## Ce qui est vérifié / ce qui ne l'est pas

- L'extension V11-BDG2 a été testée sur des données **synthétiques** : 5 tests unitaires et un test réseau mTLS avec 15 clients et un coordinateur, plus un rejeu numérique synthétique. **Aucune nouvelle mesure BDG2 réelle n'a été générée ici.** Les résultats officiels dépendent de l'exécution sur les CSV originaux de l'utilisateur.
- Le préparateur `prepare_bdg2.py` doit lire les trois CSV agrégés originaux `metadata.csv`, `weather.csv`, `electricity.csv`. Il vérifie leurs empreintes grâce à l'audit V6 et fabrique des paquets `private/seed*/SITE.npz` contenant un échantillon train de 3 000 observations et les moments du test pour chaque site. Cette étape est **un préparateur de laboratoire de confiance** ; les données brutes sont accessibles au préparateur, donc il ne s'agit pas de confidentialité de bout en bout vis-à-vis de lui.
- L'exécution V11 isole ensuite chaque rôle en espaces de noms Linux de processus et de montage via **Bubblewrap**, communique en mTLS 1.3, possède une clé de signature Ed25519 privée et une clé X25519 temporaire par round, et traite uniquement des agrégats sur le coordinateur.
- L'expérience vérifie le **cas non collusif et un roster complet**. Une absence de site au démarrage provoque un abandon sans agrégat ; les récupérations avancées contre les déconnexions tardives ne sont pas implémentées. Un administrateur de l'hôte Linux peut toujours accéder aux données et secrets ; cette expérience ne l'empêche pas.
- Il n'y a **pas de nouveau modèle appris ni de recherche d'hyperparamètres** : le protocole V6 utilise les mêmes 7 caractéristiques, la même cible `log1p(kWh)`, les mêmes calendriers, 3 000 lignes d'entraînement refit par site et les configurations de chacun des 5 seeds.

## Étape A — Installation des scripts (Windows PowerShell)

Tu es normalement dans :

```powershell
cd "C:\Users\dell\AquaSmart\AquaSmart-v2-FL-SMPC\secfed_review\aina_pkg"
```

Décompresser l'archive du paquet dans les Téléchargements et suivre **`INSTALLER_V11_BDG2.ps1`** à la racine de l'archive :

```powershell
& "$env:USERPROFILE\Downloads\SecFed_V11_BDG2_Experiment\INSTALLER_V11_BDG2.ps1" -TargetDir (Get-Location).Path
```

L'installateur refuse de remplacer des fichiers existants et vérifie la version de `secure_aggregation.py`. Si tu as modifié les fichiers V11, garde tes modifications et corrige la divergence avant de poursuivre.

## Étape B — Préparer les données V6 (Windows, venv activée)

```powershell
& "..\..\.venv\Scripts\Activate.ps1"
python -m unittest discover -s correction_v11_bdg2/tests -v
Test-Path .\bdg2_dataset\electricity.csv
Test-Path .\bdg2_dataset\weather.csv
Test-Path .\bdg2_dataset\metadata.csv
python .\correction_v11_bdg2\prepare_bdg2.py --dataset-dir .\bdg2_dataset --out .\bdg2_v11_prepared
```

**Arrête-toi si les empreintes SHA-256 divergent.** Ce serait un autre dataset que V6. La préparation refuse d'écraser un répertoire existant. Le paquet `bdg2_v11_prepared/private` contient des données de site sensibles : ne le publie pas sur GitHub.

## Étape C — Lancer les clients isolés (Linux / WSL2 Ubuntu)

**La V11 ne fonctionne pas avec le lanceur Bubblewrap depuis Windows PowerShell natif.** L'étape d'isolation exige Ubuntu Linux avec espaces de noms utilisateur activés (WSL2 possible, dépend de la configuration). Dans Ubuntu :

```bash
sudo apt update
sudo apt install -y bubblewrap python3-venv python3-pip
python3 -m venv ~/secfed-bdg2-venv
source ~/secfed-bdg2-venv/bin/activate
cd /mnt/c/Users/dell/AquaSmart/AquaSmart-v2-FL-SMPC/secfed_review/aina_pkg
python -m pip install -r requirements.txt
python -m unittest discover -s correction_v11_bdg2/tests -v
mkdir -p bdg2_v11_results
python correction_v11_bdg2/run_bdg2_lab.py --prepared bdg2_v11_prepared --seed 0 --output bdg2_v11_results/bdg2_seed0_server.json
python correction_v11_bdg2/verify_bdg2.py --prepared bdg2_v11_prepared --result bdg2_v11_results/bdg2_seed0_server.json --output bdg2_v11_results/bdg2_seed0_verified.json
```

Les fichiers `.npz` de sites restent uniquement accessibles à leurs propres processus lors du round. La sortie `verified.json` est produite par un **oracle hors ligne de confiance** qui relit tous les paquets pour vérifier l'équivalence, jamais par le coordinateur. Un diagnostic `bwrap: ... Operation not permitted` signifie que les espaces de noms ne sont pas accessibles dans cette installation Linux : il faut corriger l'environnement, **pas** désactiver l'isolation en prétendant que l'expérience a réussi.

Une fois `seed0` vérifiée :

```bash
for seed in 1 2 3 4; do
  python correction_v11_bdg2/run_bdg2_lab.py --prepared bdg2_v11_prepared --seed "$seed" --output "bdg2_v11_results/bdg2_seed${seed}_server.json" || break
  python correction_v11_bdg2/verify_bdg2.py --prepared bdg2_v11_prepared --result "bdg2_v11_results/bdg2_seed${seed}_server.json" --output "bdg2_v11_results/bdg2_seed${seed}_verified.json" || break
done
python correction_v11_bdg2/summarize_bdg2.py --results-dir bdg2_v11_results --output-dir bdg2_v11_summary
```

Les sorties comprennent les scores globaux/personnalisés, les différences vis-à-vis du texte brut V6, l'erreur maximale de somme sécurisée, les volumes applicatifs et les temps par round. Ne compare pas directement la latence V11 (15 clients persistants + calcul local) aux benchmarks V8 (topologie différente).

### Cas d'absence (facultatif)

```bash
python correction_v11_bdg2/run_bdg2_lab.py --prepared bdg2_v11_prepared --seed 0 --omit-site Bear --timeout 12 --output bdg2_v11_results/bdg2_omitted_Bear.json
```

Résultat attendu : `aborted: true`, `aggregate_emitted: false`.

## Interprétation scientifique

L'expérience est réussie seulement si :

1. Les 15 clients complets se connectent et présentent des clés authentifiées ; les espaces de noms PID/montage sont distincts.
2. La normalisation est obtenue par agrégation sécurisée et non par une moyenne centrale des données en phase d'exécution.
3. Chaque seed respecte son nombre de rounds et la borne de quantification par round.
4. Les scores FedAvg et Personalized FL reproduisent les valeurs figées de V6 (comparaison de référence dans `verify_bdg2.py`).
5. Le coordinateur n'écrit aucun paramètre personnalisé individuel. Le vérificateur hors ligne ne fait pas partie de la topologie protégée.

**Sans vrais résultats V11-BDG2, aucune revendication supplémentaire sur l'article AINA 2027 ne peut être faite.**
