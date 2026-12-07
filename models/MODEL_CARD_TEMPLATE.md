---
# Copy this file as README.md in the Hugging Face model repository and fill every <...>.
pipeline_tag: translation            # translation | automatic-speech-recognition | text-generation
library_name: transformers
base_model: <the exact parent repository, e.g. facebook/nllb-200-distilled-600M>
language: [mos, fr]                  # ISO 639-3 / 639-1 codes
license: other
license_name: <cc-by-nc-4.0 if the parent is NLLB or MMS, the parent's licence otherwise>
datasets: [aikinggroup/delia-corpus-text, aikinggroup/delia-religious-text]   # only the ones really used
tags: [mooré, burkina-faso, low-resource]
extra_gated_prompt: >-
  Access is reviewed by hand. By requesting access you agree to use this model for research and
  non-commercial purposes only and to have Mooré output reviewed by a Mooré speaker before downstream use.
extra_gated_fields:
  Name: text
  Affiliation: text
  Intended use: text
  I agree to the terms above: checkbox
model-index:
- name: <repository name>
  results:
  - task: {type: translation, name: Translation}
    dataset: {name: <test set>, type: <dataset id>}
    metrics:
    - {type: chrf, value: <score>, name: chrF++ mos→fra}
---

# <Model name>

<One sentence: what it does, which languages, which direction.>

## Quick start

```python
<the shortest code that works, copied from examples/ and run once before publishing>
```

## What it is

| | |
|---|---|
| Parent model | <repository, licence> |
| Fine-tuned on | <datasets, number of examples, training stage> |
| Languages | <list> |
| Size | <parameters, disk size> |
| Code | https://github.com/delwende/delia (`training/`) |

## Measured quality

| Test set | Direction | chrF++ | BLEU | Parent model (no fine-tuning) |
|---|---|---|---|---|
| <our held-out test> | mos→fra | | | |
| <public benchmark, e.g. burkimbia/mt-benchmark-public> | | | | |

Scores are for the exact checkpoint in this repository. Say how they were computed (script, split, date).

## Limits

- <What it translates badly: long texts, names, numbers, health vocabulary...>
- Mooré output must be read by a Mooré speaker before it is used downstream.
- Not a medical device. Do not use it alone for medical decisions.

## Data

<Where the training data comes from, by family (`source` column of the datasets), and what was kept out.
Never include patient data or recordings of patients.>

## Licence and access

<Licence, why, and that access is on request for research and non-commercial use.>

## Citation

```bibtex
@misc{delia<year>,
  title  = {<title>},
  author = {AI-KING GROUP},
  year   = {<year>},
  url    = {https://huggingface.co/aikinggroup/<repository>}
}
```
