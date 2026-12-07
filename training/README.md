# training

Affinage de NLLB-200 (600M) sur des paires mooré↔français.

```bash
pip install -r requirements.txt
python3 prepare_data.py     # écrit data/{train,validation,test}.jsonl
python3 train_nllb.py       # entraîne
python3 evaluate.py         # chrF++ et BLEU sur le test, comparés au modèle de base
```

- `prepare_data.py` lit le corpus déjà découpé (validation et test gelés) et ne les remélange jamais, pour que les
  scores restent comparables d'un entraînement à l'autre et avec le modèle de base.
- `prepare_data.py` ne lit pas, par défaut, le dossier des textes JW.org. Ajouter ces paires à l'entraînement est un
  choix explicite à faire et à écrire dans la fiche du modèle.
- Avant de publier un modèle : relancer `evaluate.py` sur le point de contrôle exact à publier, remplir
  `../models/MODEL_CARD_TEMPLATE.md` avec ces scores, et lancer le code d'exemple de la fiche une fois.
- Comparaison utile : le jeu public `burkimbia/mt-benchmark-public` (mooré↔français, dioula), pour avoir des scores
  comparables à ceux d'autres modèles du Burkina.
