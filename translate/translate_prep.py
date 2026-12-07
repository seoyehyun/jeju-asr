"""번역 시험 준비: 제주어 텍스트 -> 표준어 번역기에 넣을 입력을 만든다.

  python translate/translate_prep.py --n 150 --out translate
  python translate/translate_prep.py --n 150 --ft runs/large_extra --out translate_extra

비교하는 세 가지 입력 (같은 test 발화 n 개, 유형별 비율 유지):
  gold : 사람이 적은 정답 제주어 (번역기 자체의 상한)
  base : 튜닝 전 Whisper 가 적은 것
  ft   : 내 파인튜닝 모델이 적은 것
세 조건의 텍스트를 한 줄로 섞고 중복은 하나로 합쳐 번역기에는 조건 이름 없이 불투명한 key 로만 준다
(번역기가 어느 조건인지 모른 채 번역하게 하기 위해). 조건 <-> key 대응은 key_map.json 에 따로 저장한다.

만드는 것 (<out>/):
  PROMPT.md          번역기에게 줄 지시문 + 고정 few-shot 예시 (모든 배치에 공통)
  batches/batch_XX.json   [{"key": "k0001", "text": "..."}, ...]  (번역할 입력)
  key_map.json       key -> 텍스트, (id, 조건) -> key, 표준어 정답
번역 결과는 out/results/batch_XX.json 에 [{"key": "k0001", "standard": "..."}] 로 저장하고 translate/translate_score.py 로 채점한다.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))  # 프로젝트 루트 (train_whisper 등 핵심 모듈)
import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

from eval_baseline import edit_distance, norm_for_cer

HERE = Path(__file__).resolve().parents[1]   # 프로젝트 루트

DEFAULTS = {
    "base": "results/baseline/openai__whisper-large-v3",
    "ft": "runs/large_extra",
}

PROMPT = """# 제주어 -> 표준어 번역

입력은 제주어 발화를 한글로 받아 적은 텍스트다 (음성인식 결과나 사람이 적은 표기). 표기가 일정하지 않고 오인식이 섞여 있을 수 있다.
각 입력을 **자연스러운 표준 한국어 구어체 한 문장**으로 번역해라.

규칙
- 제주어 어휘/어미를 표준어로 바꾼다 (예: 겅허난 -> 그러니까, -헨 -> -해서, 하영 -> 많이).
- 의미를 추가하거나 설명을 덧붙이지 않는다. 입력에 없는 내용은 만들지 않는다.
- 입력이 뜻을 알아볼 수 없을 만큼 깨져 있어도 입력에 있는 글자만 근거로 가장 그럴듯한 표준어로 옮기되, 억지로 문장을 꾸며내지 않는다.
- 구두점은 쓰지 않아도 된다. 출력은 번역문만.
- 응답 형식: JSON 배열 [{"key": "...", "standard": "..."}], 입력과 같은 key 를 그대로 쓴다.

예시 (참고용)
__FEWSHOT__
"""


def load_jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]


def cer(ref, hyp):
    r = norm_for_cer(ref)
    return edit_distance(r, norm_for_cer(hyp)) / max(len(r), 1) * 100


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="test")
    ap.add_argument("--n", type=int, default=150, help="번역 시험에 쓸 test 발화 수 (0=전체)")
    ap.add_argument("--base", default=DEFAULTS["base"])
    ap.add_argument("--ft", default=DEFAULTS["ft"])
    ap.add_argument("--batch-size", type=int, default=30)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, default=HERE / "translate")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    man = {r["id"]: r for r in load_jsonl(HERE / "data" / "manifests" / f"{args.split}.jsonl")}
    base = {r["id"]: r["hyp"] for r in load_jsonl(HERE / args.base / f"preds_{args.split}.jsonl")}
    ft = {r["id"]: r["hyp"] for r in load_jsonl(HERE / args.ft / f"preds_{args.split}.jsonl")}
    ids = [i for i in man if i in base and i in ft]

    # 유형별 비율을 유지하며 n 개 추출 (seed 고정)
    rng = random.Random(args.seed)
    by_cat = defaultdict(list)
    for i in ids:
        by_cat[man[i]["category"]].append(i)
    if args.n and args.n < len(ids):
        pick = []
        for cat, lst in sorted(by_cat.items()):
            k = max(1, round(args.n * len(lst) / len(ids)))
            pick += rng.sample(lst, min(k, len(lst)))
    else:
        pick = list(ids)
    pick.sort()

    # 텍스트 중복 제거 + 불투명 key (조건 정보 없음)
    text2key, texts = {}, []
    cond_key = {}  # "id|cond" -> key
    for i in pick:
        for cond, t in (("gold", man[i]["text"]), ("base", base[i]), ("ft", ft[i])):
            t = t.strip()
            if t not in text2key:
                text2key[t] = None
                texts.append(t)
            cond_key[f"{i}|{cond}"] = t
    order = list(range(len(texts)))
    rng.shuffle(order)  # 조건이 섞이도록 순서를 섞는다
    keys = {}
    for rank, j in enumerate(order, 1):
        keys[texts[j]] = f"k{rank:04d}"
    cond_key = {c: keys[t] for c, t in cond_key.items()}
    key_text = {k: t for t, k in keys.items()}

    # 고정 few-shot: train 에서 제주어/표준어 표기가 꽤 다른 중간 길이 발화 12개
    train = load_jsonl(HERE / "data" / "manifests" / "train.jsonl")
    cand = [r for r in train if 10 <= len(norm_for_cer(r["text"])) <= 35 and cer(r["standard"], r["text"]) >= 30]
    shots = random.Random(7).sample(cand, 12)
    fewshot = "\n".join(f"- {r['text']}  ->  {r['standard']}" for r in shots)

    out = args.out
    (out / "batches").mkdir(parents=True, exist_ok=True)
    (out / "results").mkdir(exist_ok=True)
    (out / "PROMPT.md").write_text(PROMPT.replace("__FEWSHOT__", fewshot), encoding="utf-8")
    items = [{"key": k, "text": key_text[k]} for k in sorted(key_text)]
    nb = 0
    for s in range(0, len(items), args.batch_size):
        nb += 1
        (out / "batches" / f"batch_{nb:02d}.json").write_text(
            json.dumps(items[s:s + args.batch_size], ensure_ascii=False, indent=1), encoding="utf-8")
    meta = {
        "args": {k: str(v) for k, v in vars(args).items()},
        "ids": pick,
        "standard": {i: man[i]["standard"] for i in pick},
        "category": {i: man[i]["category"] for i in pick},
        "cond_key": cond_key,
        "key_text": key_text,
        "fewshot_ids": [r["id"] for r in shots],
    }
    (out / "key_map.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"발화 {len(pick)}개 x 3조건 = {len(pick) * 3}개 입력 -> 중복 제거 후 번역할 텍스트 {len(items)}개, 배치 {nb}개")
    print(f"저장: {out}/ (PROMPT.md, batches/, key_map.json)")
    print("유형별:", {c: sum(1 for i in pick if man[i]['category'] == c) for c in sorted(by_cat)})


if __name__ == "__main__":
    main()
