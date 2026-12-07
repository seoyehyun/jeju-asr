"""추가 데이터 효과 분석: 모델별로 '추가 데이터 없음' vs '있음'을 짝지은 부트스트랩으로 비교한다.

  python eval_tools/analyze_extra.py

비교 쌍 (같은 설정, 추가 데이터 유무만 다름):
  small : runs/small_base  vs runs/small_extra
  medium: runs/medium_base vs runs/medium_extra
  large : runs/large_base  vs runs/large_extra   (large_base 는 예전 LoRA 학습 결과)
평가 세트: test(1,021), test_extra(702), 각 preds_<split>.jsonl 의 발화 단위 CER 합산.
부트스트랩은 발화 단위로 뽑으므로 같은 화자 발화의 상관을 무시해 구간을 좁게 잡는다.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))  # 프로젝트 루트 (train_whisper 등 핵심 모듈)
import json
import random
import sys
from pathlib import Path

from eval_baseline import edit_distance, norm_for_cer

HERE = Path(__file__).resolve().parents[1]   # 프로젝트 루트
PAIRS = [("small", "runs/small_base", "runs/small_extra"),
         ("medium", "runs/medium_base", "runs/medium_extra"),
         ("large (LoRA)", "runs/large_base", "runs/large_extra")]
SPLITS = ["test_extra", "test"]


def load(p):
    return {json.loads(l)["id"]: json.loads(l) for l in open(p, encoding="utf-8")}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    print("| 모델 | 평가 세트 | 추가 데이터 없음 | 추가 데이터 있음 | 개선(포인트) | 95% 구간(짝지은 부트스트랩) |")
    print("|---|---|---|---|---|---|")
    for name, a, b in PAIRS:
        for sp in SPLITS:
            A, B = load(HERE / a / f"preds_{sp}.jsonl"), load(HERE / b / f"preds_{sp}.jsonl")
            ids = sorted(set(A) & set(B))
            ref = {i: norm_for_cer(A[i]["ref"]) for i in ids}
            ea = {i: edit_distance(ref[i], norm_for_cer(A[i]["hyp"])) for i in ids}
            eb = {i: edit_distance(ref[i], norm_for_cer(B[i]["hyp"])) for i in ids}
            ln = {i: max(len(ref[i]), 1) for i in ids}
            tot = lambda e, s: sum(e[i] for i in s) / sum(ln[i] for i in s) * 100
            rng = random.Random(0)
            diffs = []
            for _ in range(1000):
                s = [ids[rng.randrange(len(ids))] for _ in ids]
                diffs.append(tot(ea, s) - tot(eb, s))
            diffs.sort()
            print(f"| {name} | {sp} ({len(ids)}) | {tot(ea, ids):.2f} | {tot(eb, ids):.2f} | "
                  f"{tot(ea, ids) - tot(eb, ids):.2f} | {diffs[25]:.2f} ~ {diffs[974]:.2f} |")


if __name__ == "__main__":
    main()
