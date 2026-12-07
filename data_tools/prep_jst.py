"""제주학 아카이브 '제주어 어휘'(제주 사난 제줏사름 구술 자료) -> 학습/평가 manifest.

  python data_tools/prep_jst.py convert --jst external/jst --out data                       # mp3 -> 16kHz wav, 글 파싱, 장(章) 정보, 기존 평가 11개 표시
  python data_tools/prep_jst.py segment --out data --model runs/small_extra/final_ct2_int8  # 쉼 단위로 자르고 받아쓰기 결과와 대사를 정렬해 조각 만들기
  결과: data/audio/jst/*.wav, data/manifests/train_jst.jsonl, test_jst.jsonl, 점검 보고서(콘솔)

자료 형식: 본문은 제목 3줄(총서, 장, 번호. 제목) 뒤에 `○`/`●` 로 시작하는 제주어 대사와, 바로 다음 줄의 표준어 번역이 번갈아 나온다.
음성 맨 앞에는 제목이 읽힌다. 괄호 안(예: 곹(ㄱㆍㅌ))은 아래아 표기이므로 괄호째 지운다 (eval_tools/eval_external.py 와 같은 규칙).
평가용은 장 단위로 나눈다: 처음 평가에 썼던 11개가 속한 장 전체를 평가로, 나머지 장은 학습으로 (같은 장의 낱말/말투가 양쪽에 섞이지 않게).
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))  # 프로젝트 루트 (train_whisper 등 핵심 모듈)
import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

SR = 16000
MARKS = ("○", "●", "◎")
HERE = Path(__file__).resolve().parents[1]   # 프로젝트 루트


def parse_body(body):
    """-> (장 이름, 번호/제목, 제주어 줄 목록, 표준어 줄 목록)"""
    lines = [l.strip() for l in body.replace("​", "").split("\n") if l.strip()]
    chapter = next((l for l in lines if re.match(r"제\d+장", l)), "")
    title = next((l for l in lines if re.match(r"\d+\.\s", l)), "")
    jeju, std = [], []
    for i, l in enumerate(lines):
        if not l.startswith(MARKS):
            continue
        raw = re.sub(r"\([^)]*\)", "", l[1:]).strip()
        nxt = lines[i + 1] if i + 1 < len(lines) else ""
        jeju.append(raw)
        std.append("" if nxt.startswith(MARKS) else nxt)
    return chapter, title, jeju, std


def hangul_spaced(s):
    return re.sub(r"\s+", " ", re.sub(r"[^가-힣\s]", " ", s)).strip()


def only_hangul(s):
    return re.sub(r"[^가-힣]", "", s)


def ffmpeg_exe():
    import shutil
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def decode16k(path):
    p = subprocess.run([ffmpeg_exe(), "-v", "error", "-i", str(path), "-f", "s16le", "-ac", "1", "-ar", str(SR), "-"], capture_output=True, check=True)
    return np.frombuffer(p.stdout, np.int16).astype(np.float32) / 32768.0


def write_wav(path, x):
    import wave
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes())


# ---------------------------------------------------------------- convert
def cmd_convert(args):
    jst, out = Path(args.jst), Path(args.out)
    idx = json.loads((jst / "index.json").read_text(encoding="utf-8"))
    (out / "audio" / "jst_full").mkdir(parents=True, exist_ok=True)
    old = [json.loads(l) for l in open(HERE / "external" / "jejuhak" / "parsed.jsonl", encoding="utf-8")]
    old_keys = {only_hangul("".join(o["jeju_lines"]))[:40]: o["id"] for o in old}
    items = []
    for mid, d in idx.items():
        if d["cid"] != "210404" or len(d["body"]) < 200:
            continue
        chapter, title, jeju, std = parse_body(d["body"])
        if not jeju:
            continue
        key = only_hangul("".join(jeju))[:40]
        x = decode16k(jst / "mp3" / f"{mid}.mp3")
        write_wav(out / "audio" / "jst_full" / f"{mid}.wav", x)
        items.append({"mid": mid, "title_page": d["title"], "chapter": chapter, "title": title, "jeju": jeju, "std": std,
                      "dur": round(len(x) / SR, 2), "old_eval": old_keys.get(key)})
    (out / "jst_items.json").write_text(json.dumps(items, ensure_ascii=False, indent=1), encoding="utf-8")
    ev = [i for i in items if i["old_eval"]]
    chs = sorted({i["chapter"] for i in items})
    print(f"항목 {len(items)}개, 총 {sum(i['dur'] for i in items)/3600:.2f}시간, 평균 {np.mean([i['dur'] for i in items]):.1f}초, 최대 {max(i['dur'] for i in items):.1f}초")
    print(f"기존 평가 11개 중 대응된 것: {len(ev)}개 -> 장: {sorted({i['chapter'] for i in ev})}")
    print("장별 항목 수:", {c: sum(1 for i in items if i['chapter'] == c) for c in chs})


# ---------------------------------------------------------------- segment
def silence_pieces(x, min_gap=0.3, max_len=28.0):
    """에너지로 말 구간을 찾고, min_gap 이상 쉬는 곳에서 자른다. 경계는 쉼의 가운데."""
    fr = int(0.02 * SR)
    n = len(x) // fr
    rms = np.sqrt((x[:n * fr].reshape(n, fr) ** 2).mean(1)) + 1e-9
    thr = max(1.8 * np.percentile(rms, 10), 0.012)
    sp = rms > thr
    # 짧은 구멍 메우기
    gap = int(min_gap / 0.02)
    cuts, i = [], 0
    while i < n:
        if not sp[i]:
            j = i
            while j < n and not sp[j]:
                j += 1
            if j - i >= gap and i > 0 and j < n:
                cuts.append((i + j) // 2)
            i = j
        else:
            i += 1
    bounds = [0] + [c * fr for c in cuts] + [len(x)]
    pieces = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        # 너무 긴 조각은 가장 조용한 지점에서 둘로
        stack = [(a, b)]
        while stack:
            s, e = stack.pop(0)
            if (e - s) / SR <= max_len:
                pieces.append((s, e))
                continue
            lo, hi = s + int(10 * SR), e - int(10 * SR)
            seg = np.abs(x[lo:hi])
            k = int(np.argmin(np.convolve(seg, np.ones(fr) / fr, "same"))) + lo
            stack = [(s, k), (k, e)] + stack
    # 1.2초 미만 조각은 앞 조각에 붙인다
    merged = []
    for s, e in pieces:
        if merged and (e - s) / SR < 1.2 and (e - merged[-1][0]) / SR <= max_len:
            merged[-1] = (merged[-1][0], e)
        else:
            merged.append((s, e))
    return merged


def align(hyps, lines, edit_distance, max_take=4):
    """조각 i 가 대사 k..k' 를 순서대로 가져가도록 편집거리 합이 최소인 배정 (조각이 대사를 하나도 안 가져갈 수도 있음: 제목 낭독/잡음)."""
    m, n = len(hyps), len(lines)
    INF = 10 ** 9
    dp = [[INF] * (n + 1) for _ in range(m + 1)]
    back = [[None] * (n + 1) for _ in range(m + 1)]
    dp[0][0] = 0
    for i in range(1, m + 1):
        h = only_hangul(hyps[i - 1])
        for k in range(n + 1):
            # 대사 0개: 조각 전부 오류(삽입)로 센다 (제목 낭독 등)
            c = dp[i - 1][k] + len(h)
            if c < dp[i][k]:
                dp[i][k], back[i][k] = c, (k, 0)
            for t in range(1, max_take + 1):
                if k - t < 0:
                    break
                ref = only_hangul("".join(lines[k - t:k]))
                c = dp[i - 1][k - t] + edit_distance(ref, h)
                if c < dp[i][k]:
                    dp[i][k], back[i][k] = c, (k - t, t)
    # 끝에서 대사를 다 쓴 상태로 마치도록 (남는 대사는 비용으로)
    k = n
    best = min(range(n + 1), key=lambda kk: dp[m][kk] + sum(len(only_hangul(l)) for l in lines[kk:]))
    k = best
    assign = [None] * m
    for i in range(m, 0, -1):
        pk, t = back[i][k]
        assign[i - 1] = (pk, pk + t)
        k = pk
    return assign


def cmd_segment(args):
    sys.path.insert(0, str(HERE))
    from eval_baseline import edit_distance
    from realtime_asr import FasterBackend
    out = Path(args.out)
    items = json.loads((out / "jst_items.json").read_text(encoding="utf-8"))
    be = FasterBackend(args.model, args.threads)
    (out / "audio" / "jst").mkdir(parents=True, exist_ok=True)
    ev_chapters = {i["chapter"] for i in items if i["old_eval"]}
    rows_train, rows_test, drops = [], [], 0
    cers = []
    for it in items:
        x = decode16k(out / "audio" / "jst_full" / f"{it['mid']}.wav")
        pieces = silence_pieces(x)
        hyps = [be(x[s:e]) for s, e in pieces]
        lines = ([it["title"].split(". ", 1)[-1]] if it["title"] else []) + it["jeju"]
        stds = ([""] if it["title"] else []) + it["std"]
        assign = align(hyps, lines, edit_distance)
        for pi, ((s, e), h, (a, b)) in enumerate(zip(pieces, hyps, assign)):
            if b <= a:
                continue
            if it["title"] and a == 0 and b == 1:   # 제목만
                continue
            if it["title"] and a == 0:               # 제목 + 대사가 한 조각이면 제목 뺀 대사만 라벨로 (음성에는 제목이 들어 있어 위험 -> 버림)
                drops += 1
                continue
            text = hangul_spaced(" ".join(lines[a:b]))
            ref, hy = only_hangul(text), only_hangul(h)
            cer = edit_distance(ref, hy) / max(len(ref), 1)
            if (e - s) / SR < 1.0 or cer > args.max_cer:
                drops += 1
                continue
            cers.append(cer)
            rid = f"{it['mid']}_{pi:02d}"
            write_wav(out / "audio" / "jst" / f"{rid}.wav", x[s:e])
            row = {"id": rid, "audio": f"audio/jst/{rid}.wav", "text": text, "standard": hangul_spaced(" ".join(stds[a:b])),
                   "category": "jst", "duration": round((e - s) / SR, 3), "speakers": [it["mid"]], "chapter": it["chapter"]}
            (rows_test if it["chapter"] in ev_chapters else rows_train).append(row)
    man = out / "manifests"
    for name, rows in (("train_jst", rows_train), ("test_jst", rows_test)):
        (man / f"{name}.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
        print(f"{name}: {len(rows)}조각, {sum(r['duration'] for r in rows)/3600:.2f}시간")
    print(f"버린 조각 {drops}개, 남은 조각의 모델-라벨 CER 평균 {np.mean(cers)*100:.1f}% (정렬이 맞으면 모델 CER 수준 20~30% 안팎)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("convert")
    p.add_argument("--jst", default="external/jst")
    p.add_argument("--out", default="data")
    p = sub.add_parser("segment")
    p.add_argument("--out", default="data")
    p.add_argument("--model", default="runs/small_extra/final_ct2_int8")
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--max-cer", type=float, default=0.7, help="모델 받아쓰기와 라벨 CER 이 이보다 크면 정렬 실패로 보고 버림")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    {"convert": cmd_convert, "segment": cmd_segment}[args.cmd](args)


if __name__ == "__main__":
    main()
