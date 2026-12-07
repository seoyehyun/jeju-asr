"""학습된 모델을 test 의 '고정 잡음 버전'에서 평가한다 (깨끗한 원본 포함). 증강 학습 전/후 모델을 같은 소리로 비교하기 위함.

  python eval_tools/eval_noisy.py --model runs/small_extra/final --n 200            # 200개 (재현 가능한 일정 간격 선택)
  python eval_tools/eval_noisy.py --model /tmp/runs/small_aug/final --n 0           # 0 = test 전체
조건은 augment.NOISY_CONDITIONS (백색 SNR20/10, 핑크 SNR10, 브라운 SNR5). CER 정의는 eval_baseline.py 와 같다.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))  # 프로젝트 루트 (train_whisper 등 핵심 모듈)
import argparse
import json
import sys
from pathlib import Path

from augment import NOISY_CONDITIONS
from eval_baseline import edit_distance, norm_for_cer
from train_whisper import read_manifest, subsample, transcribe

HERE = Path(__file__).resolve().parents[1]   # 프로젝트 루트


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", type=Path, default=HERE / "data")
    ap.add_argument("--split", default="test")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--tokens-per-sec", type=float, default=12)
    ap.add_argument("--out", type=Path, default=None, help="결과 json 저장 경로")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor
    device = "cuda" if torch.cuda.is_available() else "cpu"
    proc = WhisperProcessor.from_pretrained(args.model, language="korean", task="transcribe")
    model = WhisperForConditionalGeneration.from_pretrained(args.model).to(device).eval()
    model.generation_config.forced_decoder_ids = None
    rows = subsample(read_manifest(args.data, args.split), args.n)
    print(f"{args.model}: {args.split} {len(rows)}개, {device}")
    res = {}
    for name, k in [("원본(깨끗)", None)] + [(c[0], i) for i, c in enumerate(NOISY_CONDITIONS)]:
        hyps = transcribe(model, proc, rows, args.data, device, args.batch_size, args.tokens_per_sec, noisy_k=k)
        e = n = 0
        for r, h in zip(rows, hyps):
            ref = norm_for_cer(r["text"])
            e += edit_distance(ref, norm_for_cer(h))
            n += len(ref)
        res[name] = round(e / n * 100, 2)
        print(f"  {name:<16} CER {res[name]:.2f}%", flush=True)
    if args.out:
        args.out.write_text(json.dumps({"model": args.model, "n": len(rows), "cer": res}, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
