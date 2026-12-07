"""센터 자료(제주학연구센터, 표기가 가장 정확한 제주어)를 기준으로 '모델 출력 글자 -> 센터 표기 글자' 후처리 규칙을 만든다.

  python data_tools/make_spelling_rules.py --eval runs/small_v3/jst_eval --out lm/center_spelling_rules.json

과정
  1) eval_tools/eval_jst.py 가 저장한 받아쓰기(hyp/)와 센터 정답을 글자 단위로 정렬해서, 같은 자리에서 다르게 적힌 글자 쌍을 센다.
  2) '표기 차이'만 규칙으로 남긴다: 초성이 같고, 받침이 같거나 ㅆ<->ㅅ 만 다른, 모음 차이 (예: 랜->렌, 햄->헴, 갔->갓, 되->뒈).
     자음이 다른 쌍(영국->연극 등)은 그 자료의 주제 낱말이라 규칙에서 뺀다.
  3) 쌍이 --min-cnt 번 이상, 그 글자가 출력에 나온 횟수의 --min-ratio 이상에서 같은 센터 표기로 바뀔 때만 채택한다.
  4) 같은 방식으로 파일 단위 5분할 교차검증(규칙을 만들 때 안 쓴 파일로 평가)을 해서 효과를 출력한다.
적용은 spelling.py (실시간 UI 가 사용). 규칙 파일은 사람이 열어 고칠 수 있는 JSON.
주의: 센터 표기에 맞추는 규칙이라 AI Hub(139-2, 016) 표기로 평가하면 오히려 나빠진다. 센터 표기로 보고 싶을 때만 쓴다.
"""
import argparse
import collections
import difflib
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
HERE = Path(__file__).resolve().parents[1]
from eval_tools.eval_external import score_one, total  # noqa: E402

ES, EN = 20, 19              # 종성 ㅆ, ㅅ 의 번호


def parts(c):
    k = ord(c) - 0xAC00      # (코드-0xAC00) = 초성*588 + 중성*28 + 종성
    return k // 588, (k % 588) // 28, k % 28


def spelling_variant(x, y):
    """초성이 같고 받침이 같거나(ㅆ/ㅅ) 모음만 다른 글자 쌍."""
    (c1, _, f1), (c2, _, f2) = parts(x), parts(y)
    return x != y and c1 == c2 and (f1 == f2 or {f1, f2} == {ES, EN})


def refchars(it):
    s = " ".join(re.sub(r"\([^)]*\)", "", l) for l in it["jeju"])
    return re.sub(r"[^가-힣]", "", s)


def hypchars(h, skip):
    return re.sub(r"[^가-힣]", "", h)[skip:]          # 음성 앞의 제목 낭독(점수 제외 구간)을 건너뜀


def learn(mids, items, hyp, skips, min_cnt, min_ratio):
    pairs, occ = collections.Counter(), collections.Counter()
    for m in mids:
        r, h = refchars(items[m]), hypchars(hyp[m], skips[m]["skipped_chars"])
        occ.update(h)
        for op, a0, a1, b0, b1 in difflib.SequenceMatcher(None, h, r, autojunk=False).get_opcodes():
            if op == "replace" and a1 - a0 == b1 - b0:
                for x, y in zip(h[a0:a1], r[b0:b1]):
                    if spelling_variant(x, y):
                        pairs[(x, y)] += 1
    best = {}
    for (x, y), c in pairs.items():
        if c >= min_cnt and c / occ[x] >= min_ratio and (x not in best or c > best[x][1]):
            best[x] = (y, c, occ[x])
    return best


def apply_rules(text, rules):
    return re.sub(r"[가-힣]", lambda m: rules.get(m.group(0), m.group(0)), text)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval", type=Path, required=True, help="eval_jst.py 의 --out 폴더")
    ap.add_argument("--model", default=None, help="규칙을 만들 모델 (results.json 의 키 일부, 기본: 마지막 모델)")
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", type=Path, default=HERE / "lm" / "center_spelling_rules.json")
    ap.add_argument("--min-cnt", type=int, default=3)
    ap.add_argument("--min-ratio", type=float, default=0.6)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    res = json.loads((args.eval / "results.json").read_text(encoding="utf-8"))
    models = list(res["per_file"])
    model = next((m for m in models if args.model and args.model in m), models[-1])
    tag = model.replace("\\", "/").strip("/").replace("/", "__")
    hyp = json.loads((args.eval / "hyp" / f"{tag}.json").read_text(encoding="utf-8"))
    skips = res["per_file"][model]
    items = {i["mid"]: i for i in json.loads((HERE / args.data / "jst_items.json").read_text(encoding="utf-8")) if i["mid"] in skips}
    mids = list(items)

    def ev(test, rules):
        a = [score_one(refchars(items[m]), hyp[m]) for m in test]
        b = [score_one(refchars(items[m]), apply_rules(hyp[m], rules)) for m in test]
        return total(a), total(b)

    L = lambda tr: {x: y for x, (y, c, n) in learn(tr, items, hyp, skips, args.min_cnt, args.min_ratio).items()}
    old = [m for m in mids if items[m].get("old_eval")]
    rest = [m for m in mids if not items[m].get("old_eval")]
    r = L(rest)
    b, f = ev(old, r)
    print(f"모델 {model}\n[장 분리] 49개(1~5장)로 만든 규칙 {len(r)}개 -> 기존 11개(6장) CER {b:.2f} -> {f:.2f}")
    bs, fs = [], []
    for seed in range(10):
        ms = mids[:]
        random.Random(seed).shuffle(ms)
        folds = [ms[i::5] for i in range(5)]
        for k in range(5):
            tr = [m for j in range(5) if j != k for m in folds[j]]
            rr = L(tr)
            b, f = ev(folds[k], rr)
            n = sum(score_one(refchars(items[m]), hyp[m])["ref_len"] for m in folds[k])
            bs.append(b * n)
            fs.append(f * n)
    tot = sum(score_one(refchars(items[m]), hyp[m])["ref_len"] for m in mids) * 10
    print(f"[5분할 교차검증, 10회 평균] 60개 CER {sum(bs)/tot:.2f} -> {sum(fs)/tot:.2f}")

    full = learn(mids, items, hyp, skips, args.min_cnt, args.min_ratio)      # 최종 규칙은 60개 전체로
    order = sorted(full.items(), key=lambda kv: -kv[1][1])
    print(f"\n최종 규칙 {len(full)}개 (글자 -> 센터 표기, 바뀐 횟수/출력에 나온 횟수)")
    for x, (y, c, n) in order:
        print(f"  {x} -> {y}   ({c}/{n})")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({
        "_설명": "모델 출력 글자 -> 제주학연구센터 표기. make_spelling_rules.py 가 만들었고 사람이 고쳐도 된다. 센터 표기 기준이라 AI Hub 표기로 평가하면 나빠진다.",
        "_모델": model, "_옵션": {"min_cnt": args.min_cnt, "min_ratio": args.min_ratio},
        "_교차검증_CER": {"전": round(sum(bs) / tot, 2), "후": round(sum(fs) / tot, 2)},
        "rules": {x: y for x, (y, c, n) in order}}, ensure_ascii=False, indent=1), encoding="utf-8")
    print("저장:", args.out)


if __name__ == "__main__":
    main()
