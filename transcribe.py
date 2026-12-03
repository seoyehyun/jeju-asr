"""학습한 Whisper 모델로 음성 파일을 전사한다 (데모/직접 써보기용).

  python transcribe.py --model /tmp/runs/medium/final 음성.wav [음성2.wav ...]
  python transcribe.py --model openai/whisper-medium 음성.wav     # 파인튜닝 전 모델과 비교

16kHz 모노 wav 가 아니면 ffmpeg 로 변환한다. 30초를 넘는 음성은 앞 30초만 인식한다
(학습한 조각이 30초 이내이므로 긴 음성은 먼저 나누어야 한다).
"""
import argparse
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np


def load_audio(path):
    """16kHz 모노 float32 로 읽기. 형식이 다르면 ffmpeg 로 변환."""
    try:
        with wave.open(str(path)) as w:
            if w.getframerate() == 16000 and w.getnchannels() == 1 and w.getsampwidth() == 2:
                return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
    except (wave.Error, EOFError):
        pass
    cmd = ["ffmpeg", "-v", "error", "-i", str(path), "-f", "s16le", "-ac", "1", "-ar", "16000", "-"]
    try:
        raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    except FileNotFoundError:
        sys.exit("ffmpeg 가 없습니다. 16kHz 모노 wav 로 변환하거나 ffmpeg 를 설치하세요.")
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="final 폴더 경로 또는 Hugging Face 모델 이름")
    ap.add_argument("files", nargs="+", type=Path)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = WhisperProcessor.from_pretrained(args.model)
    model = WhisperForConditionalGeneration.from_pretrained(args.model).to(device).eval()
    for f in args.files:
        audio = load_audio(f)
        feats = processor.feature_extractor(audio, sampling_rate=16000, return_tensors="pt").input_features.to(device)
        with torch.no_grad():
            ids = model.generate(input_features=feats, language="ko", task="transcribe", max_new_tokens=225)
        print(f"{f.name}: {processor.batch_decode(ids, skip_special_tokens=True)[0].strip()}")


if __name__ == "__main__":
    main()
