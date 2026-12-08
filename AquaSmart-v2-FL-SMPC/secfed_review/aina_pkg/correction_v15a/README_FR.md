# SecFed V15A — Reproduction du prototype de l'encadrante (27/11/2026)

Objectif : reproduire les résultats originaux avant toute fusion avec l'infrastructure V14. Les fichiers `original/` (15 scripts et tous les CSV fournis) sont conservés byte pour byte. Le lanceur copie les scripts dans un répertoire de travail neuf et ne change que le chemin absolu de `bdg2_load.py`. Il conserve le cache échantillonné original (graine 12345, filtrage, 168 heures/bloc, sous-échantillonnage puis maximum 1500 lignes/site/mois). Les résultats ne constituent pas une nouvelle validation prospective. Les sommes du prototype ne sont pas les services V14 isolés. Aucun réglage n'est modifié, notamment le détecteur qui échoue dans le rapport original.

## WSL2

Depuis `AquaSmart-v2-FL-SMPC/secfed_review/aina_pkg`, dans l'environnement `~/.venvs/secfed-v12d` :

```bash
python -m unittest discover -s correction_v15a/tests -v
python correction_v15a/run_v15a.py --phase freeze --output-dir transfer_v15a
HASH_V15A=$(sha256sum transfer_v15a/v15a_plan.json | cut -d' ' -f1)
python correction_v15a/run_v15a.py --phase run --dataset-dir bdg2_dataset --work-dir work_v15a --output-dir transfer_v15a --plan-sha256 "$HASH_V15A"
python -m zipfile -c SecFed_V15A_results.zip transfer_v15a
python -m zipfile -t SecFed_V15A_results.zip
```

`bdg2_dataset` doit contenir les trois CSV originaux `metadata.csv`, `electricity.csv`, `weather.csv`. Leurs empreintes doivent correspondre au manifeste V6 utilisé par V14. Si elles diffèrent, ne pas contourner le contrôle, transmettre `raw_data_check.json`. Si une exécution s'interrompt, transmettre les logs et `status.json`. Pour une nouvelle tentative complète utiliser de nouveaux noms de dossier de résultats et de travail, sans écraser la première trace. Le dossier de travail contient le cache local et n'est pas à envoyer. Les résultats ne contiennent que les sorties CSV, logs, hashes et environnement. Les durées et octets du prototype sont consignés mais exclus du test d'identité numérique. Les variations de bibliothèques et du dataset d'origine peuvent empêcher une reproduction numérique exacte. Les empreintes de tableaux du cache ne sont pas comparables à celles de l'encadrante, qui n'a pas fourni son cache.

## Campagnes reproduites

- Tests du prototype SMPC, puis EB corrigé, 12 000 lignes.
- Agrégation EB réimplémentée, 45 sessions, 135 rounds, vérification séparée de l'accord numérique.
- Roster differencing et bruit des statistiques, version corrigée.
- Sélection LOSO et moniteur saisonnier (résultats négatifs conservés).
- Premier State-Space Twin, y compris le test sécurisé pour une cible.
- State-Space Twin v2 avec bruit par site, tests de robustesse et bruit R1/R2, 48 600 évaluations RMSE principales.

La simulation de dérive section 4.11 n'a pas de script d'exécution complet identifiable dans l'archive reçue (`bdg2_load.py` construit seulement le cache). Les anciens scripts remplacés sont archivés, pas exécutés par défaut. Les résultats de référence de DP sont une vérification de reproduction du prototype, pas une preuve DP. La politique single-use du prototype est en mémoire, et son transfert vers V14 devra examiner la persistance et l'identité des versions. Les chemins et les valeurs de référence sont enregistrés dans un plan figé. Les CSV sont comparés par clés, tolérances absolue et relative 1e-7, pas uniquement sur leurs moyennes. Une divergence n'est pas masquée : elle figure dans `comparison.json`. Les conditions scientifiques (notamment les alarmes) restent distinctes de l'identité des résultats.

Dépendances Python : numpy, pandas, cryptography. Les versions exactes sont enregistrées à l'exécution. Les tests synthétiques ne prouvent pas la reproduction du jeu de données réel.
