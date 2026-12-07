"""AI Hub 016 한국어 방언 발화(제주도) 라벨 -> 학습용 조각 계획(plan016.jsonl).  오디오 없이 라벨만 읽는다.

  python data_tools/select016.py --labels "<...>/01.데이터/1.Training" --out plan016.jsonl        # 라벨 폴더(압축 풀린 것) 또는
  python data_tools/select016.py --labels 제주도_학습용데이터_1.zip --out plan016.jsonl           # 라벨 zip (Vessl 에서 aihubshell 로 받은 것)

규칙 (라벨만으로 정할 수 있는 것을 전부 여기서 정한다; Vessl 에서는 이 결과만 따라 오디오를 자른다)
  1) 글: dialect_form 사용. {웃음 등} 표지는 지우고, 알 수 없는 구간 ((xxx)), 이름/상호 가림(&name1&, #이름#, @이름), *, 숫자가 남는 발화는 제외.
     말더듬 조각(-미-, 어-)은 지우고, 문장부호/한글 외 문자는 제거. 한글과 공백만 남긴다.
  2) 연속한 발화(간격 --max-gap 초 이하, 모두 사용 가능)를 --min-len ~ --max-len 초 조각으로 이어 붙인다 (평균 2.7초짜리 발화를 학습에 맞는 길이로).
  3) 조각의 방언 어절 비율(eojeol 이 standard 와 다른 것)이 --min-ratio 이상인 조각만 남긴다. 어절 하나가 같은 표준어로 표시된 노이즈는 센 것에서 뺀다.
  4) 대화별 방언 비율이 높은 순서로 순위(rank)를 매긴다. 오디오를 받을 때 순위가 높은 대화부터 쓴다.
출력: 한 줄에 조각 하나 {conv, seg, start, end, dur, text, standard, ratio, age, rank}  + 요약을 화면에 출력.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))  # 프로젝트 루트 (train_whisper 등 핵심 모듈)
import argparse
import collections
import glob
import json
import re
import sys
import zipfile
from pathlib import Path

HANGUL = re.compile(r"[^가-힣\s]")


def clean_text(d):
    """dialect_form -> 학습용 글. 쓸 수 없으면 None."""
    d = re.sub(r"\{[^}]*\}", " ", d or "")                     # {laughing} 등 소리 표지
    if re.search(r"\(\(|&|#|\*|@|\d", d):                       # 알 수 없는 구간, 이름 가림, 숫자
        return None
    out = []
    for tok in d.split():
        if tok.endswith("-"):                                    # 어-, -미-  (말더듬 조각)
            continue
        out.append(tok.split("-")[-1])                           # -친했-친했던 -> 친했던
    s = HANGUL.sub(" ", " ".join(out))
    s = re.sub(r"\s+", " ", s).strip()
    return s or None


def iter_labels(src):
    p = Path(src)
    if p.suffix.lower() == ".zip":
        with zipfile.ZipFile(p) as z:
            for n in z.namelist():
                if n.lower().endswith(".json"):
                    yield json.loads(z.read(n).decode("utf-8"))
    else:
        for f in glob.glob(str(p / "**" / "*.json"), recursive=True):
            try:
                yield json.load(open(f, encoding="utf-8"))
            except Exception:
                continue


def dialect_tokens(u):
    """(방언 어절 수, 어절 수). 방언 표시가 있어도 표준어와 같은 어절(노이즈)은 방언으로 세지 않는다."""
    n = dia = 0
    for e in u.get("eojeolList") or []:
        a = HANGUL.sub("", e.get("eojeol") or "")
        b = HANGUL.sub("", e.get("standard") or "")
        if not a:
            continue
        n += 1
        if e.get("isDialect") and a != b:
            dia += 1
    return dia, n


def plan_conversation(j, args):
    spk_age = {s.get("id"): s.get("age", "") for s in j.get("speaker", [])}
    utts = []
    for u in j.get("utterance", []):
        t = clean_text(u.get("dialect_form"))
        if t is None or u.get("start") is None or u.get("end") is None or u["end"] <= u["start"]:
            utts.append(None)           # 사용 불가 발화는 조각을 끊는 표지로 남긴다
            continue
        dia, n = dialect_tokens(u)
        std = clean_text(u.get("standard_form")) or ""
        utts.append({"start": u["start"], "end": u["end"], "text": t, "std": std, "dia": dia, "n": max(n, len(t.split())),
                     "spk": u.get("speaker_id")})
    segs, cur = [], []

    def flush():
        nonlocal cur
        if cur and cur[-1]["end"] - cur[0]["start"] >= args.min_len:
            dia, n = sum(x["dia"] for x in cur), sum(x["n"] for x in cur)
            segs.append({"start": round(cur[0]["start"], 2), "end": round(cur[-1]["end"], 2),
                         "dur": round(cur[-1]["end"] - cur[0]["start"], 2), "text": " ".join(x["text"] for x in cur),
                         "standard": " ".join(x["std"] for x in cur), "ratio": round(dia / max(n, 1), 3),
                         "age": spk_age.get(cur[0]["spk"], "")})
        cur = []
    for u in utts:
        if u is None:
            flush()
            continue
        if cur and (u["start"] - cur[-1]["end"] > args.max_gap or u["end"] - cur[0]["start"] > args.max_len):
            flush()
        cur.append(u)
    flush()
    return segs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out", type=Path, default=Path("plan016.jsonl"))
    ap.add_argument("--min-len", type=float, default=4.0)
    ap.add_argument("--max-len", type=float, default=25.0)
    ap.add_argument("--max-gap", type=float, default=1.0)
    ap.add_argument("--min-ratio", type=float, default=0.15, help="조각의 방언 어절 비율 하한")
    ap.add_argument("--min-conv-ratio", type=float, default=0.15, help="대화 전체의 방언 어절 비율 하한")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    convs, n_conv = [], 0
    for j in iter_labels(args.labels):
        n_conv += 1
        segs = plan_conversation(j, args)
        if not segs:
            continue
        tot = sum(s["dur"] for s in segs)          # 대화 방언 비율: 사용 가능한 조각 전체의 시간 가중 평균
        convs.append((j["id"], sum(s["ratio"] * s["dur"] for s in segs) / tot, segs))
    print(f"대화 {n_conv}개 읽음, 조각이 생긴 대화 {len(convs)}개")
    convs = [c for c in convs if c[1] >= args.min_conv_ratio]
    convs.sort(key=lambda c: -c[1])
    rows, per_age, by_rank = [], collections.Counter(), collections.defaultdict(float)
    for rank, (cid, cr, segs) in enumerate(convs):
        for k, s in enumerate(segs):
            if s["ratio"] < args.min_ratio:
                continue
            rows.append({"conv": cid, "seg": k, **s, "conv_ratio": round(cr, 3), "rank": rank})
            per_age[s["age"]] += s["dur"]
            by_rank[rank] += s["dur"] / 3600
    args.out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    hrs = sum(r["dur"] for r in rows) / 3600
    print(f"대화 방언비율 >= {args.min_conv_ratio} 인 대화 {len(convs)}개, 조각 방언비율 >= {args.min_ratio} 인 조각 {len(rows):,}개, {hrs:.1f}시간")
    print(f"조각 길이 평균 {sum(r['dur'] for r in rows)/max(len(rows),1):.1f}초, 방언비율 평균 {sum(r['ratio'] for r in rows)/max(len(rows),1):.3f}")
    print("연령별 시간:", {a: round(v / 3600, 1) for a, v in sorted(per_age.items())})
    acc, marks = 0.0, {}
    for rk in sorted(by_rank):
        acc += by_rank[rk]
        for m in (25, 50, 80, 100, 150):
            if acc >= m and m not in marks:
                marks[m] = rk + 1
    print("누적 시간 -> 필요한 대화 수(방언 비율 높은 순):", marks)
    print("저장:", args.out)


if __name__ == "__main__":
    main()
