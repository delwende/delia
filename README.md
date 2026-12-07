# Delia

Modèles et données d'IA pour les langues du Burkina Faso : mooré, dioula, fulfulde, avec le français.
Ce dépôt contient le code pour **réutiliser** les modèles, **refaire** les entraînements et **reconstruire** les données.
Les poids et les jeux de données sont sur Hugging Face : <https://huggingface.co/aikinggroup>.

*English: models and data for the languages of Burkina Faso (Mooré, Dioula, Fulfulde, with French). This repository holds the code to reuse the models, rerun the training and rebuild the data. Weights and datasets live on Hugging Face (organisation `aikinggroup`). Access is on request, for research and non-commercial use only.*

## Ce qui existe

| Quoi | Où | État |
|---|---|---|
| Corpus texte (dictionnaires, contes, proverbes, phrases, collecte communautaire) | `aikinggroup/delia-corpus-text` (dataset) | prêt en local, pas encore publié |
| Textes JW.org et Bible (jeu séparé) | `aikinggroup/delia-religious-text` (dataset) | prêt en local, pas encore publié |
| Traduction mooré↔français (NLLB affiné) | `aikinggroup/delia-nllb-mos-fra` (modèle) | à venir : entraînement à reprendre et à évaluer |
| Reconnaissance vocale mooré, dioula, fulfulde | exemple avec MMS de Meta (`examples/transcribe.py`) | modèle Delia à venir |

Rien n'est annoncé ici tant que ce n'est pas publié et mesuré.

## Accès

Tous les jeux de données et modèles publiés par Delia sont **en accès sur demande**, validé à la main, pour la
**recherche et un usage non commercial uniquement**. Chaque ligne de données porte une colonne `sources`, qui dit d'où
elle vient et permet de retirer une source si son détenteur le demande.

La sortie en mooré doit être relue par un locuteur avant tout usage important. Ces modèles ne sont pas un dispositif
médical.

## Utiliser un modèle

```bash
pip install -r requirements.txt
cd examples

# traduire (modèle de base NLLB aujourd'hui, modèle Delia dès sa publication)
python translate.py --src fra --tgt mos "Où avez-vous mal ?"

# transcrire un enregistrement (mooré, dioula ou fulfulde ; M4A/AAC accepté)
python transcribe.py enregistrement.m4a --lang mos
```

## Contenu du dépôt

```
examples/     traduire et transcrire, avec la lecture des audios de téléphone
training/     préparer les données, entraîner NLLB, évaluer
data/         reconstruire les jeux de données à partir des sources, et les exporter pour Hugging Face
models/       modèle de fiche (model card) à remplir pour chaque modèle publié
hf_publish/   publier un dossier sur Hugging Face (test à blanc par défaut, accès sur demande)
```

Voir `data/README.md`, `training/README.md` et `hf_publish/` pour le détail.

## Licence

- **Code de ce dépôt :** Apache-2.0 (voir `LICENSE`).
- **Données et modèles :** accès sur demande, recherche et usage non commercial seulement. Voir la fiche de chacun sur Hugging Face.
- Les modèles NLLB et MMS de Meta, dont les modèles Delia sont dérivés, sont eux-mêmes publiés en CC BY-NC 4.0.
