# data

Outils qui transforment des dossiers de sources dispersés en jeux de données dédoublonnés, puis les exportent au
format Hugging Face (parquet + fiche). Ils ne déplacent, ne changent et ne suppriment jamais les originaux.

| Étape | Outil | Ce qu'il fait |
|---|---|---|
| 1 | `inventory.py` | Empreinte SHA-256 de chaque fichier, repère les doublons exacts et les zips déjà dépaquetés |
| 2 | `build_index.py` | Une ligne par contenu distinct : copie de référence, catégorie, couche brute/dérivée |
| 3 | `build_unified.py` | Construit les tables du corpus principal : `lexicon`, `pairs`, `sentences`, segments audio |
| 3b | `build_religious.py` | Construit les tables des textes JW.org et Bible, gardées à part |
| 4 | `export_hf.py` | Écrit le dossier prêt à publier : parquet, découpage sans fuite, fiche, statistiques |

```bash
python3 export_hf.py --unified <tables-principales> --mt-ready <MT_READY> --out hf/delia-corpus-text --tools .
python3 export_hf.py --unified <tables-religieuses> --mt-ready <MT_READY> --out hf-religious --tools . --variant religious
```

`export_hf.py` a besoin de `pyarrow`.

## Règles des tables

- **Les couches restent séparées.** Les entrées de dictionnaire sont dans `lexicon`. `pairs` ne contient que des
  paires de mots courts, de phrases ou de paragraphes ; une définition longue n'y entre jamais.
- **Comparaison exacte après normalisation légère** (Unicode NFC, minuscules, ponctuation de bord retirée). L'orthographe
  n'est jamais réécrite : les variantes attestées sont gardées.
- **Chaque ligne liste ses sources** (colonne `sources`), pour retirer une source sans tout reconstruire.
- **Découpage sans fuite.** La répartition entraînement/validation/test dépend d'une empreinte stable du texte en
  langue locale : une phrase de test ne peut pas se retrouver en entraînement par une autre paire ou une autre couche, ni
  d'un jeu à l'autre.

## Jeux produits

- `delia-corpus-text` : le corpus principal.
- `delia-religious-text` : textes JW.org (versets mooré↔français) et transcriptions audio bibliques, publiés à part.

Les deux sont en accès sur demande, recherche et usage non commercial.
