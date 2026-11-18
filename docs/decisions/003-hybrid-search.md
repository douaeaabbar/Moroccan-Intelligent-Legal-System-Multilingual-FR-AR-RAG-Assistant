# 003 — Recherche hybride BM25 + FAISS : non retenue pour l'application

- **Date** : 2026-11-18
- **Étape / branche** : `feat/hybrid-search` (basée sur `feat/evaluation`)

## Contexte
La recherche sémantique seule trouve le bon article en première position dans 76,5 % des cas
(décision 002). La feuille de route prévoit une recherche hybride. Il fallait vérifier si l'ajout
de mots-clés améliore ce score sur les 34 questions d'évaluation.

## Options étudiées
1. **BM25 (`rank-bm25`) + FAISS, fusion RRF** (choisie) : méthode de référence, sans poids à régler ;
   − une dépendance de plus.
2. **TF-IDF (scikit-learn) + FAISS** : aucune dépendance nouvelle ; − généralement moins adapté
   aux textes courts que BM25.

Règle fixée **avant** la mesure : l'application passe en hybride seulement si Recall@1 global
> 0,765, MRR global >= 0,829 et Recall@1 arabe >= 0,667.

## Décision
**L'application garde la recherche sémantique.** La règle n'est pas respectée, même après un essai
correctif unique (retrait des mots vides français et arabes de NLTK). Le code hybride reste dans
`src/legal_rag/hybrid.py`, testé, mais l'application ne l'utilise pas.

## Raison
Le score n'est pas amélioré : la version finale gagne 1 question en première position et en perd 6.
- Sans filtre, BM25 classait des articles sur des mots comme « de », « en », « un ».
- Les mots vides retirés, le résultat s'améliore, sans rattraper la recherche sémantique.
- RRF favorise les articles présents dans les deux listes : un article 1er en sémantique mais
  absent de BM25 peut être dépassé. Ce mécanisme a été observé sur deux questions avant le filtre.
- Beaucoup de questions n'emploient pas les mots de l'article attendu, et BM25 ne relie pas
  une question arabe à un article français.

## Résultat mesuré
| Métrique (34 questions) | Sémantique | Hybride | Hybride + mots vides |
|---|---|---|---|
| Recall@1 | **0,765** | 0,529 | 0,618 |
| Recall@3 | **0,853** | 0,735 | 0,794 |
| Recall@5 | **0,941** | 0,765 | 0,882 |
| MRR | **0,829** | 0,620 | 0,710 |
| nDCG@5 | **0,857** | 0,637 | 0,750 |
| Recall@1 arabe (9 questions) | **0,667** | 0,556 | 0,667 |
| Questions sans bon article dans le top 5 | **2** | 8 | 4 |

Fichiers : `eval/results/baseline.json`, `hybrid.json`, `hybrid_stopwords.json`.

## Limites
- 34 questions seulement, étiquettes relues par une seule personne.
- Corpus de 45 articles courts : le résultat ne vaut pas forcément pour un corpus plus grand.
- Paramètres RRF non réglés, volontairement, pour ne pas adapter le système au jeu d'évaluation.

## Suites possibles (non faites)
- Essayer un reranker multilingue, avec la même règle de décision.
- Refaire la mesure hybride si le corpus grandit, surtout en arabe.
- Créer un second jeu de questions avant tout réglage de paramètres.
