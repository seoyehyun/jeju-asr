"""Whisper baseline 평가 (fine-tuning 없이 제주어 test set에 그대로 적용).

GPU 환경(Vessl)에서 실행할 것. 로컬 CPU로는 매우 느리다.

  python eval_baseline.py --models openai/whisper-small --split val --limit 64   # smoke test
  python eval_baseline.py --models openai/whisper-small openai/whisper-medium openai/whisper-large-v3

결과: results/baseline/<모델>/{preds_<split>.jsonl, summary_<split>.json}
CER: 공백을 제거한 문자 단위. 전체 값은 (총 편집거리 / 총 정답 글자수)로 계산 (발화별 평균 아님).
"""
import argparse
import json
import sys
import time
import wave
from collections import defaultdict
from pathlib import Path

import numpy as np

from preprocess import clean_text

HERE = Path(__file__).resolve().parent


def edit_distance(a, b):
    """Levenshtein 거리 (문자 단위)."""
    if not a:
        return len(b)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def norm_for_cer(s):
    return clean_text(s).replace(" ", "")


def load_wav(path):
    with wave.open(str(path)) as w:
        assert w.getframerate() == 16000 and w.getnchannels() == 1
        return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0


def summarize(rows):
    """rows: [{category, ref, hyp}] -> 카테고리별/전체 CER

    overlong: 예측 길이가 정답의 3배를 넘는 발화 수 (반복 환각 지표).
    cer_wo_overlong: overlong 발화를 뺀 CER (환각 영향 분리용 참고값).
    """
    agg = defaultdict(lambda: [0, 0, 0, 0, 0, 0])  # edits, ref_len, n, overlong, edits_wo, ref_wo
    for r in rows:
        ref, hyp = norm_for_cer(r["ref"]), norm_for_cer(r["hyp"])
        e = edit_distance(ref, hyp)
        over = len(hyp) > 3 * max(len(ref), 1)
        for key in (r["category"], "all"):
            a = agg[key]
            a[0] += e
            a[1] += len(ref)
            a[2] += 1
            a[3] += over
            if not over:
                a[4] += e
                a[5] += len(ref)
    return {k: {"cer": round(e / max(n_ref, 1) * 100, 2), "n": n, "ref_chars": n_ref,
                "overlong": ov, "cer_wo_overlong": round(e_wo / max(r_wo, 1) * 100, 2)}
            for k, (e, n_ref, n, ov, e_wo, r_wo) in agg.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=["openai/whisper-small"])
    ap.add_argument("--data", type=Path, default=HERE / "data")
    ap.add_argument("--split", default="test", help="data/manifests/<split>.jsonl 의 이름 (예: val, test, test_extra)")
    ap.add_argument("--out", type=Path, default=HERE / "results" / "baseline")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0, help="카테고리당 샘플 수 제한 (0=전체), smoke test용")
    ap.add_argument("--num-beams", type=int, default=1)
    ap.add_argument("--tokens-per-sec", type=float, default=0,
                    help="0=끔(max_new_tokens=440). 양수면 배치 최장 길이(초) x 값 + 20 토큰으로 생성 길이를 제한 (반복 환각 억제)")
    ap.add_argument("--no-repeat-ngram-size", type=int, default=0, help="0=끔. 반복 환각 억제용")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    if not torch.cuda.is_available():
        print("[warn] GPU가 없습니다. 매우 느립니다. Vessl workspace에서 실행하세요.", file=sys.stderr)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    rows_in = [json.loads(l) for l in open(args.data / "manifests" / f"{args.split}.jsonl", encoding="utf-8")]
    if args.limit:
        per, picked = defaultdict(int), []
        for r in rows_in:
            if per[r["category"]] < args.limit:
                per[r["category"]] += 1
                picked.append(r)
        rows_in = picked
    rows_in.sort(key=lambda r: r["duration"])  # 길이순 배치 -> 패딩 낭비 감소
    print(f"{args.split}: {len(rows_in)}개 샘플")

    table = {}
    for name in args.models:
        print(f"\n=== {name} ===")
        t0 = time.time()
        processor = WhisperProcessor.from_pretrained(name)
        model = WhisperForConditionalGeneration.from_pretrained(name, torch_dtype=dtype).to(device).eval()
        preds = []
        for i in range(0, len(rows_in), args.batch_size):
            batch = rows_in[i:i + args.batch_size]
            audios = [load_wav(args.data / r["audio"]) for r in batch]
            feats = processor(audios, sampling_rate=16000, return_tensors="pt").input_features.to(device, dtype)
            max_new = 440
            if args.tokens_per_sec > 0:
                max_new = min(440, int(max(r["duration"] for r in batch) * args.tokens_per_sec) + 20)
            gen_kw = {"no_repeat_ngram_size": args.no_repeat_ngram_size} if args.no_repeat_ngram_size else {}
            with torch.no_grad():
                ids = model.generate(feats, language="ko", task="transcribe",
                                     num_beams=args.num_beams, max_new_tokens=max_new, **gen_kw)
            hyps = processor.batch_decode(ids, skip_special_tokens=True)
            for r, h in zip(batch, hyps):
                preds.append({"id": r["id"], "category": r["category"], "ref": r["text"], "hyp": h.strip()})
            if (i // args.batch_size) % 10 == 0:
                print(f"  {min(i + args.batch_size, len(rows_in))}/{len(rows_in)}", flush=True)

        summ = summarize(preds)
        summ["_meta"] = {"model": name, "split": args.split, "seconds": round(time.time() - t0, 1),
                         "num_beams": args.num_beams, "limit": args.limit,
                         "tokens_per_sec": args.tokens_per_sec, "no_repeat_ngram_size": args.no_repeat_ngram_size}
        out_dir = args.out / name.replace("/", "__")
        out_dir.mkdir(parents=True, exist_ok=True)
        with open(out_dir / f"preds_{args.split}.jsonl", "w", encoding="utf-8") as f:
            for p in preds:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")
        (out_dir / f"summary_{args.split}.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1), encoding="utf-8")
        table[name] = summ
        print("  CER(%):", {k: v["cer"] for k, v in summ.items() if k != "_meta"})
        del model
        if device == "cuda":
            torch.cuda.empty_cache()

    print(f"\n[CER % — {args.split}, 공백 제거]")
    cats = ["read", "answer", "dialogue", "all"]
    print(f"{'model':<32}" + "".join(f"{c:>10}" for c in cats))
    for name, s in table.items():
        print(f"{name:<32}" + "".join(f"{s.get(c, {}).get('cer', float('nan')):>10}" for c in cats))


if __name__ == "__main__":
    main()
