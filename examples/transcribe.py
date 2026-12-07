"""Transcribe a recording in Mooré, Dioula or Fulfulde with Meta's MMS.

    python transcribe.py recording.m4a --lang mos

--lang is the MMS language code: mos (Mooré), dyu (Dioula), ful (Fulfulde).
Any audio file works, including the M4A/AAC/3GP recordings phones produce (decoded by audio_decode.py,
which tries libsndfile, then PyAV, then ffmpeg).

When Delia's fine-tuned speech models are published, replace MODEL_ID with the Delia repository.
"""
import argparse
from pathlib import Path

import torch
from transformers import AutoProcessor, Wav2Vec2ForCTC

from audio_decode import decode_audio

MODEL_ID = "facebook/mms-1b-all"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("audio", type=Path)
    ap.add_argument("--lang", choices=["mos", "dyu", "ful"], required=True)
    ap.add_argument("--model", default=MODEL_ID)
    args = ap.parse_args()

    processor = AutoProcessor.from_pretrained(args.model)
    model = Wav2Vec2ForCTC.from_pretrained(args.model)
    processor.tokenizer.set_target_lang(args.lang)   # the language-specific vocabulary
    model.load_adapter(args.lang)                    # and its adapter weights
    model.eval()

    audio = decode_audio(args.audio.read_bytes())    # 16 kHz mono float32
    inputs = processor(audio, sampling_rate=16000, return_tensors="pt")
    with torch.no_grad():
        logits = model(**inputs).logits
    print(processor.decode(torch.argmax(logits, dim=-1)[0]))


if __name__ == "__main__":
    main()
