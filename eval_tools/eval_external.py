"""외부 코퍼스(제주학연구센터 구술 자료) 검증: 음성 + 같은 이름의 txt 로 받아쓰기 CER 을 잰다.

  python eval_tools/eval_external.py prepare --src "../jejuhak archive" --out external/jejuhak
  python eval_tools/eval_external.py transcribe --out external/jejuhak --models openai/whisper-small runs/small_extra/final
  python eval_tools/eval_external.py score --out external/jejuhak --pairs small=openai/whisper-small,runs/small_extra/final

자료 형식 (이 코퍼스 전용 파서)
  - txt: 위쪽에 제목 3줄(제주학총서.., 제n장.., n. 제목), 그 뒤 대사가 `○`/`●`/`◎` 로 시작하는 제주어 줄이고,
    바로 다음 들여쓴 줄이 표준어 번역이다.
  - 제주어 줄의 괄호 안(예: `몰(ㅁㆍㄹ)린`)은 아래아가 들어간 낱자모 표기이므로 괄호째 지운다.
  - 음성 맨 앞에는 제목을 표준어로 읽는 부분이 있다. 이 부분은 정답에 넣지 않고, 점수에서도 제외한다:
    모델 출력의 앞부분을 비용 없이 건너뛸 수 있게 정렬한다 (정답 전체는 다 맞춰야 하고, 출력의 뒤쪽 군더더기는 오류로 센다).

점수: 공백 제거 문자 단위 CER (총 편집거리 / 총 정답 글자수), 자모 단위 CER 도 같이 계산. 파일 단위 부트스트랩으로 구간 계산.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))  # 프로젝트 루트 (train_whisper 등 핵심 모듈)
import argparse
import json
import random
import re
import subprocess
import sys
import unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]   # 프로젝트 루트
MARKS = ("○", "●", "◎")


# ------------------------------------------------------------------ 텍스트 처리
def only_hangul(s):
    return re.sub(r"[^가-힣]", "", s)


def parse_txt(text):
    """txt -> (제주어 줄 목록, 표준어 줄 목록). 괄호 표기는 지운다."""
    text = text.replace("​", "")
    lines = text.split("\n")
    jeju, std = [], []
    for i, l in enumerate(lines):
        s = l.strip()
        if not s.startswith(MARKS):
            continue
        raw = re.sub(r"\([^)]*\)", "", s[1:]).strip()      # (ㅎㆍㄴ) 같은 아래아 표기 삭제
        nxt = next((x.strip() for x in lines[i + 1:] if x.strip()), "")
        jeju.append(raw)
        std.append("" if nxt.startswith(MARKS) else nxt)
    return jeju, std


def jamo(s):
    return unicodedata.normalize("NFD", only_hangul(s)).replace("ᄋ", "")


# ------------------------------------------------------------------ 정렬 점수
def semi_global(ref, hyp):
    """정답 전체를 다 맞추되, 출력(hyp)의 앞부분은 비용 없이 건너뛸 수 있는 편집 거리.
    돌려주는 값: (편집 거리, 건너뛴 앞부분의 글자 수)."""
    m, n = len(ref), len(hyp)
    prev = [0] * (n + 1)
    start = list(range(n + 1))
    for i in range(1, m + 1):
        cur = [i] + [0] * n
        cs = [0] * (n + 1)
        cs[0] = 0
        for j in range(1, n + 1):
            best, bs = prev[j - 1] + (ref[i - 1] != hyp[j - 1]), start[j - 1]
            if prev[j] + 1 < best:
                best, bs = prev[j] + 1, start[j]
            if cur[j - 1] + 1 < best:
                best, bs = cur[j - 1] + 1, cs[j - 1]
            cur[j], cs[j] = best, bs
        prev, start = cur, cs
    return prev[n], start[n]


def score_one(ref_text, hyp_text):
    r, h = only_hangul(ref_text), only_hangul(hyp_text)
    e, skip = semi_global(r, h)
    rj, hj = jamo(ref_text), jamo(hyp_text)
    ej, _ = semi_global(rj, hj)
    return {"edits": e, "ref_len": len(r), "skipped_chars": skip, "jamo_edits": ej, "jamo_len": len(rj)}


def total(rows, key_e="edits", key_l="ref_len"):
    return sum(r[key_e] for r in rows) / max(sum(r[key_l] for r in rows), 1) * 100


# ------------------------------------------------------------------ prepare
def ffmpeg_exe():
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        return "ffmpeg"


def cmd_prepare(args):
    src, out = Path(args.src), Path(args.out)
    (out / "audio").mkdir(parents=True, exist_ok=True)
    txts = sorted(src.glob("*.txt"), key=lambda p: int(re.findall(r"(\d+)\.txt$", p.name)[0]))
    items = []
    for t in txts:
        num = int(re.findall(r"(\d+)\.txt$", t.name)[0])
        mp3 = next((m for m in src.glob("*.mp3") if re.findall(r"(\d+)\.mp3$", m.name) == [str(num)]), None)
        if mp3 is None:
            print(f"음성 없음: {t.name}")
            continue
        jeju, std = parse_txt(t.read_text(encoding="utf-8-sig"))
        wav = out / "audio" / f"{num:02d}.wav"
        subprocess.run([ffmpeg_exe(), "-y", "-v", "error", "-i", str(mp3), "-ac", "1", "-ar", "16000", str(wav)], check=True)
        import wave
        with wave.open(str(wav)) as w:
            dur = w.getnframes() / w.getframerate()
        items.append({"id": f"{num:02d}", "audio": f"audio/{num:02d}.wav", "duration": round(dur, 1),
                      "jeju_lines": jeju, "standard_lines": std,
                      "jeju": " ".join(only_hangul_spaced(x) for x in jeju), "standard": " ".join(std)})
    with open(out / "parsed.jsonl", "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    tot = sum(i["duration"] for i in items)
    print(f"{len(items)}개 파일, 음성 {tot:.0f}초, 대사 {sum(len(i['jeju_lines']) for i in items)}줄 -> {out/'parsed.jsonl'}")


def only_hangul_spaced(s):
    return re.sub(r"\s+", " ", re.sub(r"[^가-힣\s]", "", s)).strip()


# ------------------------------------------------------------------ transcribe
def cmd_transcribe(args):
    sys.path.insert(0, str(HERE))
    import app  # Transcriber (28초 이하 조각으로 나눠 인식, 반복 환각 억제용 길이 제한 포함)
    import numpy as np
    import wave

    out = Path(args.out)
    items = [json.loads(l) for l in open(out / "parsed.jsonl", encoding="utf-8")]
    (out / "hyp").mkdir(exist_ok=True)
    for model in args.models:
        tag = model.replace("\\", "/").strip("/").replace("/", "__")
        path = out / "hyp" / f"{tag}.json"
        if path.exists() and not args.force:
            print(f"건너뜀(이미 있음): {tag}")
            continue
        print(f"=== {model}", flush=True)
        tr = app.Transcriber(model)
        hyp = {}
        for it in items:
            with wave.open(str(out / it["audio"])) as w:
                x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
            hyp[it["id"]] = tr(app.to_16k_mono(16000, x))
            print(f"  {it['id']}: {hyp[it['id']][:50]}", flush=True)
        path.write_text(json.dumps(hyp, ensure_ascii=False, indent=1), encoding="utf-8")
        del tr


# ------------------------------------------------------------------ score
def cmd_score(args):
    out = Path(args.out)
    items = {json.loads(l)["id"]: json.loads(l) for l in open(out / "parsed.jsonl", encoding="utf-8")}
    ids = sorted(items)
    hyps = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted((out / "hyp").glob("*.json"))}
    res = {}
    for tag, h in hyps.items():
        res[tag] = {i: score_one(items[i]["jeju"], h.get(i, "")) for i in ids}
    rng = random.Random(0)
    draws = [[ids[rng.randrange(len(ids))] for _ in ids] for _ in range(1000)]

    def ci(tag, key_e="edits", key_l="ref_len"):
        v = sorted(total([res[tag][i] for i in d], key_e, key_l) for d in draws)
        return v[25], v[974]

    print(f"파일 {len(ids)}개, 정답 글자 {sum(res[next(iter(res))][i]['ref_len'] for i in ids)}자 (제주어 대사만, 공백 제거)")
    print(f"{'모델':<40}{'CER %':>8}{'95% 구간':>14}{'자모 CER %':>12}{'건너뛴 앞부분(평균 글자)':>26}")
    summary = {}
    for tag in hyps:
        rows = [res[tag][i] for i in ids]
        lo, hi = ci(tag)
        summary[tag] = {"cer": round(total(rows), 2), "ci": [round(lo, 1), round(hi, 1)], "jamo_cer": round(total(rows, "jamo_edits", "jamo_len"), 2),
                        "avg_skipped": round(sum(r["skipped_chars"] for r in rows) / len(rows), 1)}
        print(f"{tag:<40}{summary[tag]['cer']:>8.2f}{f'{lo:.1f}-{hi:.1f}':>14}{summary[tag]['jamo_cer']:>12.2f}{summary[tag]['avg_skipped']:>26.1f}")
    pairs = []
    for spec in args.pairs or []:
        name, rest = spec.split("=")
        a, b = [x.replace("\\", "/").strip("/").replace("/", "__") for x in rest.split(",")]
        pairs.append((name, a, b))
    for name, a, b in pairs:
        diffs = sorted(total([res[a][i] for i in d]) - total([res[b][i] for i in d]) for d in draws)
        d0 = total([res[a][i] for i in ids]) - total([res[b][i] for i in ids])
        print(f"{name}: 튜닝 전 - 튜닝 후 = {d0:.2f} 포인트, 파일 단위 부트스트랩 95% 구간 {diffs[25]:.2f} ~ {diffs[974]:.2f}")
        summary[f"diff_{name}"] = {"diff": round(d0, 2), "ci": [round(diffs[25], 2), round(diffs[974], 2)]}
    print("\n파일별 CER %")
    print(f"{'id':<5}" + "".join(f"{t[:28]:>30}" for t in hyps))
    for i in ids:
        print(f"{i:<5}" + "".join(f"{res[t][i]['edits'] / max(res[t][i]['ref_len'], 1) * 100:>30.1f}" for t in hyps))
    (out / "results.json").write_text(json.dumps({"summary": summary, "per_file": res}, ensure_ascii=False, indent=1), encoding="utf-8")


# ------------------------------------------------------------------ 번역 시험 (조건을 가린 입력 만들기 / 채점)
def cmd_translate_prep(args):
    """사람이 적은 제주어(gold)와 각 모델의 받아쓰기를 섞어 불투명한 key 로만 번역기에 준다."""
    out = Path(args.out)
    items = {json.loads(l)["id"]: json.loads(l) for l in open(out / "parsed.jsonl", encoding="utf-8")}
    hyps = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted((out / "hyp").glob("*.json"))}
    kp = out / "translate" / "key_map.json"
    if args.append and kp.exists():
        # 이미 만든 key 는 그대로 두고, 새로 생긴 조건(예: 새 모델)의 텍스트만 key 를 이어서 배정한다
        meta = json.loads(kp.read_text(encoding="utf-8"))
        cond_key, key_text = meta["cond_key"], meta["key_text"]
        new = [(f"{i}|{tag}", hyps[tag][i].strip()) for tag in hyps for i in sorted(items) if f"{i}|{tag}" not in cond_key]
        random.Random(43).shuffle(new)
        n0 = len(key_text)
        for n, (c, t) in enumerate(new, n0 + 1):
            cond_key[c] = f"k{n:03d}"
            key_text[f"k{n:03d}"] = t
        tdir = out / "translate"
        b0 = len(list((tdir / "batches").glob("batch_*.json")))
        keys = sorted(k for k in key_text if int(k[1:]) > n0)
        for b, s in enumerate(range(0, len(keys), args.batch_size), b0 + 1):
            (tdir / "batches" / f"batch_{b:02d}.json").write_text(
                json.dumps([{"key": k, "text": key_text[k]} for k in keys[s:s + args.batch_size]], ensure_ascii=False, indent=1), encoding="utf-8")
        meta.update({"cond_key": cond_key, "key_text": key_text, "conds": ["gold"] + list(hyps)})
        kp.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"추가로 번역할 텍스트 {len(keys)}개 -> 배치 {b0 + 1}~ ({tdir})")
        return
    texts, cond_key = {}, {}
    for i, it in items.items():
        texts[f"{i}|gold"] = it["jeju"]
        for tag, h in hyps.items():
            texts[f"{i}|{tag}"] = h[i].strip()
    order = list(texts)
    random.Random(42).shuffle(order)
    key_text = {f"k{n:03d}": texts[c] for n, c in enumerate(order, 1)}
    for n, c in enumerate(order, 1):
        cond_key[c] = f"k{n:03d}"
    tdir = out / "translate"
    (tdir / "batches").mkdir(parents=True, exist_ok=True)
    (tdir / "results").mkdir(exist_ok=True)
    keys = sorted(key_text)
    for b, s in enumerate(range(0, len(keys), args.batch_size), 1):
        (tdir / "batches" / f"batch_{b:02d}.json").write_text(
            json.dumps([{"key": k, "text": key_text[k]} for k in keys[s:s + args.batch_size]], ensure_ascii=False, indent=1), encoding="utf-8")
    (tdir / "key_map.json").write_text(json.dumps({"cond_key": cond_key, "key_text": key_text, "ids": sorted(items), "conds": ["gold"] + list(hyps)}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"번역할 텍스트 {len(keys)}개 -> 배치 {-(-len(keys) // args.batch_size)}개 ({tdir})")


def cmd_translate_score(args):
    out = Path(args.out)
    items = {json.loads(l)["id"]: json.loads(l) for l in open(out / "parsed.jsonl", encoding="utf-8")}
    meta = json.loads((out / "translate" / "key_map.json").read_text(encoding="utf-8"))
    trans = {}
    for p in sorted((out / "translate" / args.results).glob("*.json")):
        for r in json.loads(p.read_text(encoding="utf-8")):
            trans[r["key"]] = r["standard"]
    ids, conds = meta["ids"], meta["conds"]
    missing = [k for k in meta["cond_key"].values() if k not in trans]
    print(f"번역 {len(trans)}개 / 필요 {len(meta['cond_key'])}개, 누락 {len(missing)}개")
    res = {c: {i: score_one(items[i]["standard"], trans.get(meta["cond_key"][f"{i}|{c}"], "")) for i in ids} for c in conds}
    rng = random.Random(0)
    draws = [[ids[rng.randrange(len(ids))] for _ in ids] for _ in range(1000)]
    print(f"{'입력':<34}{'표준어 CER %':>12}{'95% 구간':>14}")
    for c in conds:
        v = sorted(total([res[c][i] for i in d]) for d in draws)
        print(f"{c:<34}{total([res[c][i] for i in ids]):>12.2f}{f'{v[25]:.1f}-{v[974]:.1f}':>14}")
    for spec in args.pairs or []:
        name, rest = spec.split("=")
        a, b = [x.replace("\\", "/").strip("/").replace("/", "__") for x in rest.split(",")]
        diffs = sorted(total([res[a][i] for i in d]) - total([res[b][i] for i in d]) for d in draws)
        print(f"{name}: 튜닝 전 - 튜닝 후 = {total([res[a][i] for i in ids]) - total([res[b][i] for i in ids]):.2f} 포인트, 95% 구간 {diffs[25]:.2f} ~ {diffs[974]:.2f}")
    (out / "translate" / "scores.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


# ------------------------------------------------------------------ 결과 보기 (HTML)
def mark_skip(text, n):
    """출력 앞쪽 n 개의 한글(점수에서 제외된 제목 낭독 부분)을 흐리게 표시한 HTML."""
    import html as _h
    out, cnt, dim_open = [], 0, True
    out.append('<span class="skip">')
    for ch in text:
        if dim_open and cnt >= n:
            out.append("</span>")
            dim_open = False
        out.append(_h.escape(ch))
        if "가" <= ch <= "힣":
            cnt += 1
    if dim_open:
        out.append("</span>")
    return "".join(out)


def cmd_html(args):
    import html as _h
    out = Path(args.out)
    items = {json.loads(l)["id"]: json.loads(l) for l in open(out / "parsed.jsonl", encoding="utf-8")}
    ids = sorted(items)
    hyps = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted((out / "hyp").glob("*.json"))}
    order = sorted(hyps, key=lambda t: (("medium" in t), ("openai" not in t), t))
    trans, meta = {}, None
    kp = out / "translate" / "key_map.json"
    if kp.exists():
        meta = json.loads(kp.read_text(encoding="utf-8"))
        for p in sorted((out / "translate" / "results").glob("*.json")):
            for r in json.loads(p.read_text(encoding="utf-8")):
                trans[r["key"]] = r["standard"]
    names = {"openai__whisper-small": "small 튜닝 전", "runs__small_extra__final": "small 파인튜닝",
             "openai__whisper-medium": "medium 튜닝 전", "runs__medium_extra__final": "medium 파인튜닝"}
    data = []
    for i in ids:
        it = items[i]
        rows = []
        for tag in order:
            s = score_one(it["jeju"], hyps[tag][i])
            row = {"model": names.get(tag, tag), "cer": round(s["edits"] / max(s["ref_len"], 1) * 100, 1),
                   "html": mark_skip(hyps[tag][i], s["skipped_chars"]), "trans": None}
            if meta:
                k = meta["cond_key"].get(f"{i}|{tag}")
                if k in trans:
                    ts = score_one(it["standard"], trans[k])
                    row["trans"] = _h.escape(trans[k])
                    row["tcer"] = round(ts["edits"] / max(ts["ref_len"], 1) * 100, 1)
            rows.append(row)
        gold = None
        if meta and f"{i}|gold" in meta["cond_key"] and meta["cond_key"][f"{i}|gold"] in trans:
            gt = trans[meta["cond_key"][f"{i}|gold"]]
            gold = {"trans": _h.escape(gt), "tcer": round(score_one(it["standard"], gt)["edits"] / max(len(only_hangul(it["standard"])), 1) * 100, 1)}
        data.append({"id": i, "dur": it["duration"], "jeju": [_h.escape(x) for x in it["jeju_lines"]],
                     "std": [_h.escape(x) for x in it["standard_lines"]], "rows": rows, "gold": gold})
    page = EXT_PAGE.replace("__DATA__", json.dumps(data, ensure_ascii=False).replace("</", "<\\/"))
    dest = out / "compare.html"
    dest.write_text(page, encoding="utf-8")
    print(f"저장: {dest} (파일 {len(ids)}개, 모델 {len(order)}개)")


EXT_PAGE = """<!doctype html>
<html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>제주학연구센터 자료 결과</title>
<style>
:root{--bg:#fff;--fg:#1a1a1a;--mut:#666;--line:#ddd;--bad:#c0392b;--good:#1e8449;--blue:#4068E1}
@media (prefers-color-scheme:dark){:root{--bg:#161616;--fg:#e6e6e6;--mut:#999;--line:#333;--bad:#ff7b6b;--good:#5fd68a;--blue:#7d97f0}}
body{margin:0;padding:16px;background:var(--bg);color:var(--fg);font:15px/1.6 -apple-system,"Malgun Gothic",sans-serif}
h1{font-size:18px;margin:0 0 4px}.sub{color:var(--mut);margin-bottom:12px}select{padding:6px 8px;border:1px solid var(--line);border-radius:6px;background:var(--bg);color:var(--fg);font:inherit}
.ref{border-top:3px solid var(--fg);padding:10px 0;margin-top:14px}.ref b{color:var(--blue)}
.ln{margin:2px 0}.std{color:var(--mut);margin-left:1.4em}
.row{border-top:1px solid var(--line);padding:10px 0}.m{font-weight:700}.cer{font-size:12px;margin-left:8px}.hi{color:var(--bad)}.lo{color:var(--good)}
.skip{color:var(--mut);opacity:.55}.tr{color:var(--mut);margin-top:4px}.lab{font-size:12px;color:var(--mut)}
</style></head><body>
<h1>제주학연구센터 자료: 받아쓰기와 번역 결과</h1>
<div class="sub">정답은 제주어 대사 줄(공백 제거 CER). 흐린 글자는 앞쪽 제목 낭독 부분으로 점수에서 제외됩니다.</div>
<select id="f"></select>
<div id="v"></div>
<script>
const D=__DATA__;
const f=document.getElementById('f'),v=document.getElementById('v');
D.forEach((d,i)=>{const o=document.createElement('option');o.value=i;o.textContent=d.id+'번 ('+d.dur+'초)';f.appendChild(o)});
const cls=c=>c>=40?'hi':(c<=15?'lo':'');
function render(){
  const d=D[+f.value];
  let h='<div class="ref"><b>정답 (제주어 / 표준어)</b>'+d.jeju.map((j,i)=>'<div class="ln">'+j+'<div class="std">'+(d.std[i]||'')+'</div></div>').join('')+'</div>';
  if(d.gold)h+='<div class="row"><span class="m">사람이 적은 제주어를 번역</span><span class="cer '+cls(d.gold.tcer)+'">표준어 CER '+d.gold.tcer+'%</span><div class="tr">'+d.gold.trans+'</div></div>';
  h+=d.rows.map(r=>'<div class="row"><span class="m">'+r.model+'</span><span class="cer '+cls(r.cer)+'">CER '+r.cer+'%</span><div>'+r.html+'</div>'+(r.trans?'<div class="tr"><span class="lab">번역 (표준어 CER '+r.tcer+'%)</span><br>'+r.trans+'</div>':'')+'</div>').join('');
  v.innerHTML=h;
}
f.addEventListener('input',render);render();
</script></body></html>
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    hp = sub.add_parser("html"); hp.add_argument("--out", required=True)
    tp = sub.add_parser("translate-prep"); tp.add_argument("--out", required=True); tp.add_argument("--batch-size", type=int, default=8)
    tp.add_argument("--append", action="store_true", help="이미 번역한 key 는 유지하고 새 조건만 추가")
    ts = sub.add_parser("translate-score"); ts.add_argument("--out", required=True); ts.add_argument("--pairs", nargs="*")
    ts.add_argument("--results", default="results", help="번역 결과 폴더 이름 (GPT 번역은 results_gpt)")
    p = sub.add_parser("prepare"); p.add_argument("--src", required=True); p.add_argument("--out", required=True)
    t = sub.add_parser("transcribe"); t.add_argument("--out", required=True); t.add_argument("--models", nargs="+", required=True); t.add_argument("--force", action="store_true")
    s = sub.add_parser("score"); s.add_argument("--out", required=True); s.add_argument("--pairs", nargs="*", help="이름=튜닝전모델,튜닝후모델")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    {"prepare": cmd_prepare, "transcribe": cmd_transcribe, "score": cmd_score,
     "translate-prep": cmd_translate_prep, "translate-score": cmd_translate_score, "html": cmd_html}[args.cmd](args)


if __name__ == "__main__":
    main()
