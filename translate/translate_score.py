"""번역 시험 채점: 번역 결과를 표준어 정답(`standard`)과 CER 로 비교한다.

  python translate/translate_score.py --dir translate

입력: <dir>/key_map.json (translate/translate_prep.py 가 만듦), <dir>/results/*.json ([{"key","standard"}, ...])
출력: 조건(gold / base / ft)별 표준어 CER, 발화 단위 부트스트랩 95% 구간, ft 가 base 보다 나은 정도(짝지은 차이),
      base 에서 뜻이 사라졌던 발화(번역 CER >= 60%)가 ft 에서 얼마나 복구됐는지, 번역이 비어 있는 개수.
CER 정의는 eval_baseline.py 와 같다 (공백 제거, 한글/공백 외 문자 제거).
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))  # 프로젝트 루트 (train_whisper 등 핵심 모듈)
import argparse
import json
import random
import sys
from pathlib import Path

from eval_baseline import edit_distance, norm_for_cer


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", type=Path, default=Path("translate"))
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--results", default="results", help="번역 결과 폴더 이름 (예: GPT 번역은 results_gpt)")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    meta = json.load(open(args.dir / "key_map.json", encoding="utf-8"))
    trans = {}
    for p in sorted((args.dir / args.results).glob("*.json")):
        for r in json.load(open(p, encoding="utf-8")):
            trans[r["key"]] = r["standard"]
    need = set(meta["cond_key"].values())
    missing = need - set(trans)
    print(f"번역 결과 {len(trans)}개 / 필요한 {len(need)}개, 누락 {len(missing)}개")
    if missing:
        print("  누락 예:", sorted(missing)[:5], "-> 누락된 발화는 채점에서 제외")

    conds = ["gold", "base", "ft"]
    ids = [i for i in meta["ids"] if all(meta["cond_key"][f"{i}|{c}"] in trans for c in conds)]
    ref = {i: norm_for_cer(meta["standard"][i]) for i in ids}
    err = {c: {} for c in conds}  # c -> id -> (edit, len)
    cer_id = {c: {} for c in conds}
    empty = {c: 0 for c in conds}
    for i in ids:
        for c in conds:
            hyp = trans[meta["cond_key"][f"{i}|{c}"]]
            if not norm_for_cer(hyp):
                empty[c] += 1
            e = edit_distance(ref[i], norm_for_cer(hyp))
            err[c][i] = (e, max(len(ref[i]), 1))
            cer_id[c][i] = e / max(len(ref[i]), 1) * 100

    def total(c, sel):
        return sum(err[c][i][0] for i in sel) / sum(err[c][i][1] for i in sel) * 100

    rng = random.Random(0)
    n = len(ids)
    draws = [[ids[rng.randrange(n)] for _ in range(n)] for _ in range(args.boot)]
    print(f"\n채점 발화 {n}개, 정답 = 데이터의 표준어(`standard`), CER(%) 공백 제거")
    print(f"{'입력':<6}{'표준어 CER':>12}{'95% 구간':>18}{'빈 번역':>8}")
    names = {"gold": "정답 제주어(상한)", "base": "튜닝 전 Whisper", "ft": "내 파인튜닝"}
    for c in conds:
        bs = sorted(total(c, d) for d in draws)
        print(f"{c:<6}{total(c, ids):>12.2f}{f'{bs[int(args.boot*0.025)]:.1f}-{bs[int(args.boot*0.975)-1]:.1f}':>18}{empty[c]:>8}   {names[c]}")
    diffs = sorted(total("base", d) - total("ft", d) for d in draws)
    print(f"\nbase - ft 차이(짝지은 부트스트랩): {total('base', ids) - total('ft', ids):.2f} 포인트, "
          f"95% 구간 {diffs[int(args.boot*0.025)]:.2f} ~ {diffs[int(args.boot*0.975)-1]:.2f} (0 을 포함하지 않으면 유의)")

    lost = [i for i in ids if cer_id["base"][i] >= 60]
    rec20 = [i for i in lost if cer_id["ft"][i] <= 20]
    rec40 = [i for i in lost if cer_id["ft"][i] <= 40]
    worse = [i for i in ids if cer_id["ft"][i] >= cer_id["base"][i] + 20]
    print(f"\n번역이 크게 틀린(표준어 CER>=60%) base 발화 {len(lost)}개 중 ft 에서 <=20% {len(rec20)}개, <=40% {len(rec40)}개 복구")
    print(f"ft 가 base 보다 20포인트 이상 나빠진 발화 {len(worse)}개")
    cats = sorted(set(meta["category"].values()))
    print("\n유형별 표준어 CER")
    for cat in cats:
        sel = [i for i in ids if meta["category"][i] == cat]
        if sel:
            print(f"  {cat:<9}(n={len(sel):>3}) " + "  ".join(f"{c}={total(c, sel):.1f}" for c in conds))


if __name__ == "__main__":
    main()
