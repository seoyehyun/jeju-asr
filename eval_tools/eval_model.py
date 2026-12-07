"""저장된 모델(final/ 폴더)을 지정한 manifest 들에서 평가한다 (재학습 없이).

  # 추가 데이터 없이 학습한 예전 small 을 test_extra 에서 평가 (추가 데이터 효과 비교용)
  python eval_tools/eval_model.py --model /root/models/small_old/final --splits test_extra --out /root/runs/small_old_eval

결과: <out>/preds_<split>.jsonl, summary_<split>.json (train_whisper.py 와 같은 형식, CER 정의 동일).
split 이름은 data/manifests/<이름>.jsonl.
전체 fine-tuning 모델 폴더와 LoRA 어댑터 폴더(adapter_config.json 있음) 둘 다 지원한다. 어댑터는 기반 모델을 자동으로 받아 붙인다 (peft 필요).
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))  # 프로젝트 루트 (train_whisper 등 핵심 모듈)
import argparse
import json
import sys
from pathlib import Path

from eval_baseline import summarize
from train_whisper import read_manifest, transcribe

HERE = Path(__file__).resolve().parents[1]   # 프로젝트 루트


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="final/ 폴더 경로 (Hugging Face 형식)")
    ap.add_argument("--splits", nargs="+", default=["test_extra"])
    ap.add_argument("--data", type=Path, default=HERE / "data")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--tokens-per-sec", type=float, default=0, help="train_whisper.py 와 같은 값을 쓸 것 (기본 0=끔)")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = WhisperProcessor.from_pretrained(args.model, language="korean", task="transcribe")
    adapter_cfg = Path(args.model) / "adapter_config.json"
    if adapter_cfg.exists():  # LoRA 어댑터 폴더: 기반 모델(adapter_config 의 base_model_name_or_path) + 어댑터
        from peft import PeftModel
        base_name = json.load(open(adapter_cfg, encoding="utf-8"))["base_model_name_or_path"]
        print(f"LoRA 어댑터: 기반 모델 {base_name} + {args.model}")
        model = WhisperForConditionalGeneration.from_pretrained(base_name)
    else:
        model = WhisperForConditionalGeneration.from_pretrained(args.model)
    model.generation_config.language = "ko"
    model.generation_config.task = "transcribe"
    model.generation_config.forced_decoder_ids = None
    model.config.forced_decoder_ids = None
    if adapter_cfg.exists():
        model = PeftModel.from_pretrained(model, args.model)
    model = model.to(device)

    args.out.mkdir(parents=True, exist_ok=True)
    for split in args.splits:
        rows = read_manifest(args.data, split)
        hyps = transcribe(model, processor, rows, args.data, device, batch_size=args.batch_size,
                          tokens_per_sec=args.tokens_per_sec)
        preds = [{"id": r["id"], "category": r["category"], "ref": r["text"], "hyp": h} for r, h in zip(rows, hyps)]
        summ = summarize(preds)
        summ["_meta"] = {"model": str(args.model), "split": split, "tokens_per_sec": args.tokens_per_sec}
        with open(args.out / f"preds_{split}.jsonl", "w", encoding="utf-8") as f:
            for p in preds:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")
        (args.out / f"summary_{split}.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"[{split}] CER(%):", {k: (v["cer"], v["overlong"]) for k, v in summ.items() if k != "_meta"},
              "(CER, overlong 수)")


if __name__ == "__main__":
    main()
