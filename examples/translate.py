"""Translate between Mooré, Dioula, French and English with an NLLB model.

    python translate.py --src fra --tgt mos "Où avez-vous mal ?"
    python translate.py --src mos --tgt fra "Yaa wãn ?"

Works today with the public NLLB-200 base model. When Delia's fine-tuned model is published on Hugging Face,
point --model at it (same code, same language codes):

    python translate.py --model aikinggroup/delia-nllb-mos-fra --src fra --tgt mos "..."

Languages: fra (French), mos (Mooré), dyu (Dioula), eng (English).
Fulfulde is not covered by NLLB for Burkina (only Nigerian Fulfulde, fuv_Latn), so it is not offered here.
Mooré output should be read by a Mooré speaker before it is used for anything that matters.
"""
import argparse

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

BASE_MODEL = "facebook/nllb-200-distilled-600M"
CODES = {"fra": "fra_Latn", "mos": "mos_Latn", "dyu": "dyu_Latn", "eng": "eng_Latn"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("text")
    ap.add_argument("--src", choices=CODES, required=True)
    ap.add_argument("--tgt", choices=CODES, required=True)
    ap.add_argument("--model", default=BASE_MODEL)
    ap.add_argument("--max-new-tokens", type=int, default=200)
    args = ap.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model, src_lang=CODES[args.src])
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model)
    model.eval()

    inputs = tokenizer(args.text, return_tensors="pt")
    with torch.no_grad():
        out = model.generate(**inputs, forced_bos_token_id=tokenizer.convert_tokens_to_ids(CODES[args.tgt]),
                             max_new_tokens=args.max_new_tokens)
    print(tokenizer.batch_decode(out, skip_special_tokens=True)[0])


if __name__ == "__main__":
    main()
