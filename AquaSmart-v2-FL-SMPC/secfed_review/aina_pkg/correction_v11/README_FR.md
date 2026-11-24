# SecFed V11 — Expérience à clients indépendants

La V7B calcule ses mises à jour en clair dans le contrôleur. La V11 lance un coordinateur et huit services de site séparés. Chaque service lit son propre CSV, prépare ses données, génère sa clé TLS et sa clé de signature, entraîne sa contribution FedAvg, la masque, puis adapte le modèle global localement. La clé X25519 est renouvelée pour chaque agrégation. Les certificats sont émis par une autorité temporaire hors ligne à partir de CSR. L'autorité reçoit les CSR et les clés Ed25519 publiques.

Le coordinateur utilise une liste de clés de vérification provisionnée hors bande. Il traite les annonces signées et les vecteurs masqués, puis diffuse les sommes décodées. Les statistiques de normalisation et les statistiques d'évaluation passent aussi par l'agrégation sécurisée. Le coordinateur connaît les identités, les effectifs publics, les agrégats et les métadonnées du protocole. Les paramètres personnalisés sont écrits dans le répertoire privé du site. Le lanceur de laboratoire détruit ses répertoires temporaires en fin d'expérience.

## Rejouer l'expérience AquaSmart

Depuis `AquaSmart-v2-FL-SMPC/secfed_review/aina_pkg`, utiliser Python 3.12 et Bubblewrap sur Linux avec les espaces de noms utilisateur activés.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s correction_v11/tests -v
mkdir -p v11_results

for seed in 0 1 2 3 4; do
  python correction_v11/run_lab.py --dataset-dir ../../dataset --seed "$seed" \
    --output "v11_results/aqua_seed${seed}_server.json"
  python correction_v11/verify_replay.py --dataset-dir ../../dataset \
    --result "v11_results/aqua_seed${seed}_server.json" \
    --output "v11_results/aqua_seed${seed}_verified.json"
done

python correction_v11/run_lab.py --dataset-dir ../../dataset --seed 0 \
  --omit-site IoTPond2 --timeout 12 --output v11_results/omitted_site.json
```

Le plan `aqua_plan.json` reprend les dates, les huit sites et les hyperparamètres figés de V5. Il accepte les CSV d'origine et leur version Git avec fins de ligne LF. Le refit porte sur 353 intervalles et le test sur les 213 intervalles chronologiquement postérieurs. Les cinq graines font varier l'ordre SGD sur la même partition temporelle. Le masquage utilise l'aléa de la bibliothèque cryptographique, indépendant des graines ML.

Le serveur et les huit clients tournent chacun dans des espaces de noms PID et montage distincts. Seul le fichier CSV d'un site est monté dans son service. Le coordinateur vérifie l'inaccessibilité des chemins privés et le lanceur vérifie que les espaces de noms sont distincts. Les rôles communiquent via TLS 1.3 sur loopback. Les compteurs mesurent les trames applicatives dans les deux sens, longueur de trame incluse. Les mesures de durée incluent l'attente et le calcul local du round et excluent le démarrage, la lecture des CSV et le handshake. Il n'y a pas de comparaison de performances entre cette topologie persistante et les bancs V7–V8.

Le script `verify_replay.py` tourne séparément sur les données publiques. Il vérifie la borne par agrégation avec la même entrée globale que le client, puis mesure séparément l'écart à une trajectoire FedAvg entièrement en clair. Pour la normalisation, l'échelle de point fixe vaut `10^12`. Pour le modèle et les statistiques d'évaluation, elle vaut `10^8`. Les comparaisons de scores utilisent les agrégats des sommes d'erreurs quadratiques, des RMSE locaux et des moments des cibles.

## Lancer les rôles sur des machines distinctes

Déployer le code sur le coordinateur, l'autorité de certification et les machines des huit sites. Installer les dépendances. Distribuer le même plan, la même graine et le même identifiant de session aléatoire à tous les rôles. Les exemples supposent que la machine du coordinateur répond au nom DNS `secfed.example.org`.

1. Sur chaque machine de rôle, créer des répertoires privés `secrets` et `request`. Exécuter `python correction_v11/enrollment.py enroll ID secrets request` avec le nom du site ou `coordinator`.
2. Transférer les fichiers publics de `request` via un canal qui authentifie le site, dans `inbox/ID` chez l'autorité. Depuis l'autorité, exécuter `python correction_v11/enrollment.py issue correction_v11/aqua_plan.json inbox public --server-dns secfed.example.org`. Distribuer `public/ca.pem`, `public/identities.json` et le certificat `inbox/ID/tls.crt` à chaque rôle de manière authentifiée. Les fichiers de `secrets` restent sur la machine qui les a générés.
3. Démarrer le coordinateur et les huit clients avec les options communes ci-dessous. Chaque client utilise son fichier `site.csv`.

```bash
# Exécuter cette affectation sur chaque machine avec la même valeur de RUN_ID.
common=(--plan correction_v11/aqua_plan.json --seed 0 --run-id "$RUN_ID"
        --port 8043 --ca public/ca.pem --cert credentials/tls.crt
        --tls-key secrets/tls.pem --identities public/identities.json)

# Coordinateur
python correction_v11/roles.py coordinator "${common[@]}" --host 0.0.0.0 \
  --output server.json

# Client (SITE doit correspondre à l'identité provisionnée)
python correction_v11/roles.py site "${common[@]}" --host secfed.example.org \
  --server-dns secfed.example.org --site "$SITE" --dataset site.csv \
  --identity-key secrets/identity.pem --personal-output personalized.json
```

## Portée

L'expérience couvre un coordinateur honnête mais curieux et des clients honnêtes non collusifs. Les agrégats et métadonnées restent visibles. Le système ne fournit aucune garantie de confidentialité différentielle, ni protection contre un coordinateur malveillant, les collusions ou un administrateur de l'hôte de laboratoire. Le cohortage est fixe et toute absence entraîne l'abandon de l'exécution. La récupération après dropout relève du protocole et des mesures V7. Cette campagne porte sur AquaSmart. BDG2 et une topologie sur plusieurs machines physiques restent à évaluer avec les rôles V11.
