# V12E — microbenchmark distribué et tests négatifs

Extraction dans `aina_pkg`, à côté de `correction_v12d` et `SecFed_Digital_Twin_code` déjà installés. Aucun fichier V12D modifié. WSL2, environnement `secfed-v12d`, Bubblewrap obligatoire pour le CLI. Ne pas désactiver l'isolation en cas d'échec.

## Protocole

- Deux modes appariés : agrégation V11/V12D (X25519, masques pair à pair, Ed25519, mTLS) et agrégation en clair avec signature Ed25519, mêmes processus indépendants, même mTLS persistant, mêmes vecteurs, même provisionnement. Les identités TLS et les signatures sont vérifiées dans les deux modes. La baseline n'est pas confidentielle vis-à-vis du coordinateur.
- Vecteurs artificiels indépendants, uniformes dans [-1,1], générés hors ligne par un préparateur de confiance. Les seeds ne fixent pas les clés cryptographiques. Pas d'entraînement ML, pas de CSV réels nécessaires ; V12D couvre déjà les modèles réels.
- Variation du nombre de donneurs (3,5,7,10,15,20) à d=64 ; dimension (7,8,64,256,1024,2048) à K=7 ; délai avant chaque envoi client (0,5,20,50 ms) à K=7,d=64. 14 configurations distinctes, 5 seeds, 2 modes, 20 rounds : 140 sessions normales, 2800 rounds (1400 SMPC, 1400 plain). Six sessions négatives distinctes : 1 round valide puis perturbation du round 2 ; pas d'agrégat publié pour ce round, arrêt. Pilot `--quick`: 2 configurations, seed 0, 3 rounds, 4 sessions normales + 6 négatives. Ordre des modes alterné selon seed, mesures par round disponibles (analyse avec/sans premier round possible). Pas de prétention d'échantillonnage indépendant des rounds d'une même session.
- Les délais sont des pauses applicatives côté client avant chaque annonce ou upload, **pas une simulation RTT**, pas de perte de paquets ou WAN. Tous les processus tournent sur un hôte Linux avec boucle locale.
- Comparaison contre la somme exacte des mêmes vecteurs par vérificateur de confiance (tolérance absolue 1e-5). Les tests négatifs couvrent signature invalide, rejeu d'un upload de la session précédente (round précédent), dimension incorrecte, résidu négatif, identité d'upload incohérente avec certificat mTLS, fermeture de connexion après annonce et avant upload. Il s'agit de tests de rejet/fail closed, pas d'une preuve de sécurité malveillante ou de récupération dropout.
- Mesures : `wall_sec` comprend démarrage des services, connexions et agrégations; `provision_sec` comprend génération de clés/certificats et préparation des petits vecteurs. Les `round_records` incluent attente réseau/applicative et vérification/agrégation, hors provisionnement. `frame_bytes` = trames applicatives JSON + longueur, comptées au coordinateur en émission/réception, pas les octets physiques TLS/TCP/IP. CPU user + system, RSS maximal en KiB par processus Linux (incluant Python et bibliothèques, pas un pic global synchronisé). Le delta entre modes inclut masquage, échanges supplémentaires, formats de sérialisation et vérifications; ne mesure pas exclusivement le coût des primitives crypto.
- Complexité attendue : K(K-1)/2 paires, K(K-1) dérivations côté clients, diffusion du roster à K clients => O(K²) métadonnées ; masques de longueur d calculés côté clients => O(K²d) opérations totales, somme au coordinateur O(Kd) plus signatures/roster. Trafic applicatif O(K²+Kd), baseline signée O(Kd) (taille d'un élément et métadonnées supposées bornées). Ne pas confondre coût total et coût par client. Dimension maximale 2048 imposée par V11.
- Limites : hôte/préparateur de confiance, roster fixe, pas de récupération dropout, pas de collusion malveillante couverte, pas de benchmark de protocole concurrent indépendant (comparaison à la baseline distribuée signée seulement). Une comparaison externe (p.ex. protocole tolérant aux dropouts) doit être menée à part en respectant son modèle de menace.

## Commandes WSL2

```bash
cd /mnt/c/Users/dell/AquaSmart/AquaSmart-v2-FL-SMPC/secfed_review/aina_pkg
source ~/.venvs/secfed-v12d/bin/activate
SECFED_TEST_ISOLATED=1 python -m unittest discover -s correction_v12e/tests -v
python correction_v12e/run_v12e.py --phase freeze --output-dir transfer_v12e_quick --quick
HASH_E=$(sha256sum transfer_v12e_quick/v12e_plan.json | cut -d' ' -f1)
python correction_v12e/run_v12e.py --phase test --output-dir transfer_v12e_quick --plan-sha256 "$HASH_E" --quick
```

Après vérification du pilote :

```bash
python correction_v12e/run_v12e.py --phase freeze --output-dir transfer_v12e_full
HASH_E_FULL=$(sha256sum transfer_v12e_full/v12e_plan.json | cut -d' ' -f1)
python correction_v12e/run_v12e.py --phase test --output-dir transfer_v12e_full --plan-sha256 "$HASH_E_FULL"
python -m zipfile -c SecFed_V12E_results.zip transfer_v12e_quick transfer_v12e_full
python -m zipfile -t SecFed_V12E_results.zip
```

Le plan est immuable. Pour reprendre après interruption, relancer la même commande `--phase test` (même environnement et hash). Les checkpoints terminés sont réutilisés, même si un contrôle est négatif : conserver ces résultats pour diagnostic, ne pas les supprimer silencieusement. En cas de modification du code/protocole, utiliser un nouveau dossier et figer un nouveau plan.

Archives : `v12e_plan.json`, `environment.json`, `v12e_results.json`, `v12e_summary.csv`, `checkpoints/*.json`. Les clés et fichiers temporaires ne sont pas exportés.
