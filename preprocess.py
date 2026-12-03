"""AI Hub 139-2 (중·노년층 방언, 제주도) -> Whisper 학습용 데이터 변환.

하는 일
  1. 단어 단위 타임스탬프를 이용해 긴 녹음을 30초 이내 청크로 분할
  2. 비식별화 토큰(#이름# 등)이 있는 구간은 오디오째로 제외
  3. 라벨 정제 (제주어 표기만 남김, 표준어 번역은 보조 필드로 보관)
  4. train/val/test 분리: 읽기 발화는 문장(script) 단위, 자발 발화·대화는 화자 단위
  5. 청크 wav + manifest(jsonl) + 통계(stats.json) 저장

표준 라이브러리만 사용 (Vessl 등 어디서든 pip 없이 실행 가능).

사용 예
  python preprocess.py                       # 기본 경로, 전체 처리
  python preprocess.py --limit 50            # 카테고리별 50개 파일만 (동작 확인용)
  python preprocess.py --data-root <경로> --out <출력경로>
"""
import argparse
import json
import random
import re
import sys
import wave
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_DATA_ROOT = (HERE.parents[3] / "Modamal" / "음성선별") if len(HERE.parents) > 3 else HERE / "raw"
DEFAULT_OUT = HERE / "data"

SRC_DIR, LAB_DIR = "01.원천데이터", "02.라벨링데이터"
CATEGORY_KEYS = {"따라말하기": "read", "질문에답하기": "answer", "2인발화": "dialogue"}

KEEP_RE = re.compile(r"[^가-힣 ]")  # 한글 음절과 공백만 남김
WS_RE = re.compile(r"\s+")


def parse_time(s):
    h, m, x = s.split(":")
    return int(h) * 3600 + int(m) * 60 + float(x)


def clean_text(s):
    """라벨 텍스트 정제. 한글/공백 외 문자는 제거한다."""
    return WS_RE.sub(" ", KEEP_RE.sub("", s)).strip()


def find_roots(data_root):
    """01.원천데이터와 02.라벨링데이터를 모두 가진 폴더(Validation/Training 등)를 찾는다."""
    roots = []
    stack = [(Path(data_root), 0)]
    while stack:
        p, depth = stack.pop()
        if (p / SRC_DIR).is_dir() and (p / LAB_DIR).is_dir():
            roots.append(p)
            continue
        if depth < 4 and p.is_dir():
            stack.extend((c, depth + 1) for c in p.iterdir() if c.is_dir())
    return sorted(roots)


def category_of(name):
    for key, cat in CATEGORY_KEYS.items():
        if key in name:
            return cat
    return None


def iter_items(roots, limit):
    """(category, wav_path, label_path) 생성. 라벨 폴더 이름 VL_ <-> 원천 폴더 VS_ 대응."""
    for root in roots:
        for lab_cat_dir in sorted((root / LAB_DIR).iterdir()):
            cat = category_of(lab_cat_dir.name)
            if cat is None:
                continue
            src_cat_dir = root / SRC_DIR / lab_cat_dir.name.replace("VL_", "VS_", 1)
            if not src_cat_dir.is_dir():
                print(f"[warn] 원천 폴더 없음: {src_cat_dir}", file=sys.stderr)
                continue
            files = sorted(lab_cat_dir.glob("*.json"))
            if limit:
                files = files[:limit]
            for jp in files:
                wp = src_cat_dir / (jp.stem + ".wav")
                if wp.exists():
                    yield cat, wp, jp
                else:
                    print(f"[warn] wav 없음: {wp.name}", file=sys.stderr)


def make_chunks(segs, max_len, max_gap, pad, min_len, stats):
    """세그먼트 리스트 -> [(start, end, [seg...])]. 마스킹 세그먼트는 청크 경계로 쓰고 제외."""
    # 1) 마스킹/빈 세그먼트를 경계로 연속 구간(run)으로 나눈다
    runs, cur = [], []
    for s in segs:
        if "#" in (s["dialect"] or "") or not clean_text(s["dialect"] or ""):
            stats["segments_masked_or_empty"] += 1
            if cur:
                runs.append(cur)
                cur = []
            runs.append(None)  # 경계 표시 (패딩이 이 구간을 침범하지 않게)
        else:
            cur.append(s)
    if cur:
        runs.append(cur)

    # 2) run 안에서 길이/무음 기준으로 그리디 분할
    groups = []
    for run in runs:
        if run is None:
            continue
        g = [run[0]]
        for s in run[1:]:
            too_long = s["_b"] - g[0]["_a"] > max_len
            long_gap = s["_a"] - g[-1]["_b"] > max_gap
            if too_long or long_gap:
                groups.append(g)
                g = [s]
            else:
                g.append(s)
        groups.append(g)

    # 3) 이웃 세그먼트(마스킹 포함)와의 간격 중간까지만 패딩
    all_sorted = segs
    index = {id(s): i for i, s in enumerate(all_sorted)}
    chunks = []
    for g in groups:
        a, b = g[0]["_a"], g[-1]["_b"]
        if b - a > max_len:  # 단일 세그먼트가 너무 긴 경우
            stats["chunks_dropped_too_long"] += 1
            continue
        i0, i1 = index[id(g[0])], index[id(g[-1])]
        prev_end = all_sorted[i0 - 1]["_b"] if i0 > 0 else 0.0
        next_start = all_sorted[i1 + 1]["_a"] if i1 + 1 < len(all_sorted) else None
        ca = max(a - pad, (prev_end + a) / 2 if i0 > 0 else a - pad, 0.0)
        cb = b + pad if next_start is None else min(b + pad, (b + next_start) / 2)
        if cb - ca < min_len:
            stats["chunks_dropped_too_short"] += 1
            continue
        chunks.append((ca, cb, g))
    return chunks


def group_speakers(items_speakers):
    """같은 파일에 함께 등장한 화자(2인발화)는 같은 그룹으로 묶는다 (union-find)."""
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for spk_list in items_speakers:
        for s in spk_list:
            find(s)
        for s in spk_list[1:]:
            parent[find(s)] = find(spk_list[0])
    return {s: find(s) for s in parent}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT, help="AI Hub 데이터가 있는 폴더 (하위에서 자동 탐색)")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--max-len", type=float, default=28.0, help="청크 최대 길이(초). Whisper 한도 30초보다 여유")
    ap.add_argument("--min-len", type=float, default=1.0)
    ap.add_argument("--max-gap", type=float, default=2.0, help="이 이상 무음이면 청크를 끊음(초)")
    ap.add_argument("--pad", type=float, default=0.15, help="청크 앞뒤 여유(초)")
    ap.add_argument("--val-ratio", type=float, default=0.1)
    ap.add_argument("--test-ratio", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=0, help="카테고리당 처리할 파일 수 제한 (0=전체)")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    roots = find_roots(args.data_root)
    if not roots:
        sys.exit(f"데이터를 찾지 못했습니다: {args.data_root}")
    print("데이터 루트:", *[str(r) for r in roots], sep="\n  ")

    stats = Counter()
    # ---- 1단계: 라벨만 읽어 청크 계획 + 화자 목록 수집 ----
    plan = []  # (cat, wav, label_meta, chunks)
    for cat, wp, jp in iter_items(roots, args.limit):
        j = json.load(open(jp, encoding="utf-8"))
        segs = j["transcription"]["segments"]
        for s in segs:
            s["_a"], s["_b"] = parse_time(s["startTime"]), parse_time(s["endTime"])
        segs = sorted((s for s in segs if s["_b"] > s["_a"]), key=lambda s: s["_a"])
        stats[f"files_{cat}"] += 1
        chunks = make_chunks(segs, args.max_len, args.max_gap, args.pad, args.min_len, stats)
        meta = {
            "speakers": [sp["speakerId"] for sp in j["speaker"]],
            "script_id": j["script"].get("scriptId"),
            "file": wp.stem,
        }
        plan.append((cat, wp, meta, chunks))

    # ---- 2단계: split ----
    # 읽기 발화(read): 모든 화자가 같은 문장을 나눠 읽으므로 화자 분리가 불가능 -> 문장(script) 단위로 분리
    # 자발 발화(answer, dialogue): 화자 그룹 단위로 분리 (화자 겹침 없음), 시간 비율을 카테고리별로 맞춤
    spk_group = group_speakers([m["speakers"] for c, _, m, _ in plan if c != "read"])
    ratios = {"train": 1 - args.val_ratio - args.test_ratio, "val": args.val_ratio, "test": args.test_ratio}
    rng = random.Random(args.seed)

    def unit_of(cat, meta):
        return ("script", meta["script_id"]) if cat == "read" else ("spk", spk_group[meta["speakers"][0]])

    unit_hours = defaultdict(lambda: defaultdict(float))  # unit -> cat -> hours
    cat_total = defaultdict(float)
    for cat, _, meta, chunks in plan:
        h = sum(cb - ca for ca, cb, _ in chunks) / 3600
        unit_hours[unit_of(cat, meta)][cat] += h
        cat_total[cat] += h
    units = sorted(unit_hours, key=str)
    rng.shuffle(units)
    units.sort(key=lambda u: -sum(h / cat_total[c] for c, h in unit_hours[u].items()))  # 큰 단위부터
    cur = {sp: defaultdict(float) for sp in ratios}
    unit_split = {}
    for u in units:
        def score(sp):  # 이 단위가 기여하는 카테고리에서 목표 대비 부족분이 큰 split 선택
            return sum(h / cat_total[c] * (ratios[sp] - cur[sp][c] / cat_total[c]) for c, h in unit_hours[u].items())
        best = max(ratios, key=score)
        unit_split[u] = best
        for c, h in unit_hours[u].items():
            cur[best][c] += h
    print("split 단위:", Counter((u[0], s) for u, s in unit_split.items()))

    def split_of(cat, meta):
        return unit_split[unit_of(cat, meta)]

    # 참고: 읽기 발화는 test 화자가 train에도 등장할 수 있음 (문장은 겹치지 않음)
    read_spk = defaultdict(set)
    for cat, _, meta, _ in plan:
        if cat == "read":
            read_spk[split_of(cat, meta)].update(meta["speakers"])
    stats["read_test_speakers_also_in_train"] = len(read_spk["test"] & read_spk["train"])
    stats["read_test_speakers"] = len(read_spk["test"])

    # ---- 3단계: 오디오 자르기 + manifest 작성 ----
    for sp in ("train", "val", "test"):
        (args.out / "audio" / sp).mkdir(parents=True, exist_ok=True)
    (args.out / "manifests").mkdir(parents=True, exist_ok=True)
    manifests = {sp: open(args.out / "manifests" / f"{sp}.jsonl", "w", encoding="utf-8") for sp in ("train", "val", "test")}
    hours = defaultdict(float)
    counts = Counter()

    for cat, wp, meta, chunks in plan:
        sp = split_of(cat, meta)
        if not chunks:
            continue
        with wave.open(str(wp)) as w:
            sr, nch, sw = w.getframerate(), w.getnchannels(), w.getsampwidth()
            if (sr, nch) != (16000, 1):
                stats["files_skipped_bad_format"] += 1
                continue
            for ci, (ca, cb, g) in enumerate(chunks):
                text = clean_text(" ".join(s["dialect"] for s in g))
                if not text:
                    stats["chunks_dropped_empty_text"] += 1
                    continue
                if any(re.search(r"[0-9A-Za-z]", s["dialect"] or "") for s in g):
                    stats["chunks_dropped_nonkorean_chars"] += 1
                    continue
                standard = clean_text(" ".join((s["standard"] or s["dialect"]) for s in g))
                w.setpos(int(ca * sr))
                frames = w.readframes(int((cb - ca) * sr))
                cid = f"{meta['file']}__{ci:02d}"
                rel = f"audio/{sp}/{cid}.wav"
                with wave.open(str(args.out / rel), "wb") as o:
                    o.setnchannels(1)
                    o.setsampwidth(sw)
                    o.setframerate(sr)
                    o.writeframes(frames)
                dur = len(frames) / (sw * sr)
                rec = {"id": cid, "audio": rel, "text": text, "standard": standard,
                       "category": cat, "speakers": meta["speakers"], "script_id": meta["script_id"],
                       "duration": round(dur, 3), "source": meta["file"],
                       "start": round(ca, 3), "end": round(cb, 3)}
                manifests[sp].write(json.dumps(rec, ensure_ascii=False) + "\n")
                counts[(sp, cat)] += 1
                hours[(sp, cat)] += dur / 3600
    for f in manifests.values():
        f.close()

    # ---- 요약 ----
    print("\n[split x category]  청크 수 / 시간(h)")
    for sp in ("train", "val", "test"):
        row = "  ".join(f"{c}: {counts[(sp, c)]:>5} / {hours[(sp, c)]:5.2f}" for c in ("read", "answer", "dialogue"))
        print(f"  {sp:<5} {row}   | 합계 {sum(counts[(sp, c)] for c in CATEGORY_KEYS.values())} / {sum(hours[(sp, c)] for c in CATEGORY_KEYS.values()):.2f}h")
    print("\n[통계]")
    for k, v in sorted(stats.items()):
        print(f"  {k}: {v}")
    out = {"args": {k: str(v) for k, v in vars(args).items()}, "stats": dict(stats),
           "counts": {f"{a}/{b}": v for (a, b), v in counts.items()},
           "hours": {f"{a}/{b}": round(v, 3) for (a, b), v in hours.items()}}
    (args.out / "stats.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n저장 위치: {args.out}")


if __name__ == "__main__":
    main()
