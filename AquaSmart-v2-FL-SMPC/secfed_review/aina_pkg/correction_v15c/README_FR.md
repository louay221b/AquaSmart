# SecFed V15C — Secure Distributed State-Space Population Twin

Objectif : reproduire exactement `ss_twin_v2.py` de V15A (sans bruit de confidentialité), avec les services authentifiés et isolés de V15B. Ce paquet est autonome côté code. Il réutilise le cache généré localement par V15A. Ne jamais charger un pickle de provenance inconnue.

## Protocole

- 15 cibles BDG2, chacune exclue des 14 donateurs. Toutes les lignes **du cache échantillonné** des mois 1–12 (2016) pour les donateurs, mois 13–24 (2017) pour la cible. Le cache de 360 blocs est vérifié bloc par bloc contre V15A.
- Une publication par cible, indépendante de la graine de calibration. 5 graines de labels, 20/100 labels mensuels, décalages synthétiques 0/0.3/1 sur log-cible à partir du mois 18. L'évaluation précède l'actualisation mensuelle. Aucun échange collectif après la publication dans le modèle évalué.
- Cinq sommes à roster fixe, échelle 10^12 : moyennes (7), variances (7), Gram triangulaire et produit croisé clippés (44), deux moments de variance de bruit (2), moments diagonaux corrigés de dispersion et de dérive (16). Les contributions sont normalisées par des effectifs publics pour éviter le débordement. R1 conserve exactement le clipping et le centrage de V15A même sans bruit DP. La somme des moments de bruit doit précéder R2, qui utilise la variance collective. Le prior est le modèle régional ridge de V15A, alpha=0.1.
- Le coordinateur ne reçoit que les sommes, les métadonnées et les messages masqués. La préparation hors ligne et l'hôte restent de confiance. Le chemin CLI impose Bubblewrap (aucun repli sans isolation) et TLS 1.3. L'évaluation cible utilise un processus isolé. Le contrôleur expérimental de confiance calcule aussi la référence claire. Pas de garantie contre collusion, serveur malveillant, attaques par différenciation de rosters ou inférence sur agrégats. La politique single-use entre sessions et DP complète ne sont pas implémentées ici. La campagne LOSO réutilise les mêmes donneurs dans différentes sessions : ne pas confondre une publication par cible avec une protection globale contre la différenciation. Les 15 sessions sont des expériences rétrospectives, non une politique de publication sûre en production.
- Aucun changement au filtre ou au seuil d'alerte de V15A. Les échecs du monitor sont attendus et rapportés séparément de l'équivalence numérique. La comparaison porte sur les 9 méthodes et les sorties RMSE/monitor/coverage, ligne par ligne, avec égalité des clés et alertes et tolérance absolue 1e-7 sur les nombres. Le code conserve les trois CSV reproduits V15A et le script original pour audit. Les scripts cryptographiques dans stack/ sont copiés sans modification de V15B.

## WSL2

Depuis aina_pkg, venv secfed-v12d actif :

```bash
python -m zipfile -e /mnt/c/Users/dell/Downloads/SecFed_V15C_distributed_state_space_fix.zip .
SECFED_TEST_ISOLATED=1 python -m unittest discover -s correction_v15c/tests -v
python correction_v15c/run_v15c.py --phase freeze --output-dir transfer_v15c_quick
HASH_V15C=$(sha256sum transfer_v15c_quick/v15c_plan.json | cut -d' ' -f1)
python correction_v15c/run_v15c.py --phase run --cache work_v15a/bdg2_cache.pkl --output-dir transfer_v15c_quick --plan-sha256 "$HASH_V15C"
```

Quick : 2 cibles, 1 graine, 10 opérations, 140 contributions, 1296 RMSE, 288 alertes et 288 intervalles. Si équivalence réussie :

```bash
python correction_v15c/run_v15c.py --phase freeze --full --output-dir transfer_v15c_full
HASH_V15C=$(sha256sum transfer_v15c_full/v15c_plan.json | cut -d' ' -f1)
python correction_v15c/run_v15c.py --phase run --cache work_v15a/bdg2_cache.pkl --output-dir transfer_v15c_full --plan-sha256 "$HASH_V15C"
python -m zipfile -c SecFed_V15C_results.zip transfer_v15c_quick transfer_v15c_full
python -m zipfile -t SecFed_V15C_results.zip
```

Full : 15 publications, 75 opérations, 1050 contributions, 450 trajectoires de 12 mois, 48600 RMSE (9 méthodes), 10800 lignes monitor et 10800 lignes coverage (2 variantes). `summary.csv`, `metrics.json`, `status.json`, `checkpoints/`, trois CSV sécurisés, plan et environnement sont sauvegardés. Les temps/bytes sont mesurés pendant les sessions, hors transport TLS. Le coût d'évaluation cible n'est pas inclus dans `secure_wall_sec`. Ne pas compter Quick dans les totaux Full. En cas d'échec, garder le dossier et utiliser un nouveau nom pour une nouvelle campagne.

Les six tests synthétiques passent dans l'environnement de préparation. Ils incluent une comparaison mathématique et prédictive directe avec le code V15A et un échange mTLS entre processus. Par défaut, le test mTLS n'utilise pas Bubblewrap; pour tester aussi l'isolation sur WSL : `SECFED_TEST_ISOLATED=1 python -m unittest discover -s correction_v15c/tests -v`. L'exécution réelle BDG2 et l'isolation n'ont pas été testées dans l'environnement de préparation.

## Correction du contrôle d’isolation (révision 2)
Les processus du coordinateur et des donateurs restent vivants après les cinq sommes, en attente d’un signal public en lecture seule, pendant l’évaluation de la cible. Le site cible reste lui aussi vivant jusqu’au contrôle. Les identifiants des namespaces mount et PID de tous les acteurs sont alors vérifiés pour leur unicité et leur différence avec ceux du lanceur. Un échec ou un timeout interrompt la session, sans repli non isolé. Ce changement évite de comparer les identifiants d’anciens namespaces éventuellement recyclés. Les résultats mathématiques, le protocole cryptographique et les jeux de données restent inchangés. Les temps de session excluent l’évaluation cible et l’attente finale du signal, mais comprennent la courte attente de constat de fin des cinq sommes. Le lanceur et son signal sont dans le périmètre de confiance. Utiliser un nouveau plan (et un nouveau dossier si un ancien plan existe). Le test Bubblewrap réel reste à exécuter sous WSL2.
