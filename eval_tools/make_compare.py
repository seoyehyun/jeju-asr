"""정답 / 베이스 모델(튜닝 전 Whisper) / 내 파인튜닝 결과, 세 가지를 나란히 보는 HTML 을 만든다.

  python eval_tools/make_compare.py                    # large-v3 (튜닝 전) vs large_extra, test -> runs/compare_large_test.html
  python eval_tools/make_compare.py --size medium
  python eval_tools/make_compare.py --size small
  python eval_tools/make_compare.py --size large --ft runs/large_extra        # 파인튜닝 결과 폴더를 직접 지정
  python eval_tools/make_compare.py --split val
  python eval_tools/make_compare.py --all              # small/medium/large x test/test_extra 6개를 한 페이지에 (runs/compare_all.html)

만들어진 .html 을 더블클릭하면 브라우저에서 열린다 (카테고리 필터, 검색, 정렬 가능).
base/ft 폴더에는 preds_<split>.jsonl 이 있어야 한다.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))  # 프로젝트 루트 (train_whisper 등 핵심 모듈)
import argparse
import html
import json
import sys
from pathlib import Path

from eval_baseline import edit_distance, norm_for_cer

HERE = Path(__file__).resolve().parents[1]   # 프로젝트 루트

DEFAULTS = {  # size -> (베이스 폴더, 파인튜닝 폴더)
    "small": ("results/baseline/openai__whisper-small", "runs/small_extra"),
    "medium": ("results/baseline/openai__whisper-medium", "runs/medium_extra"),
    "large": ("results/baseline/openai__whisper-large-v3", "runs/large_extra"),
}

PAGE = """<!doctype html>
<html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>__TITLE__</title>
<style>
:root{--bg:#fff;--fg:#1a1a1a;--mut:#666;--line:#ddd;--bad:#c0392b;--good:#1e8449}
@media (prefers-color-scheme:dark){:root{--bg:#161616;--fg:#e6e6e6;--mut:#999;--line:#333;--bad:#ff7b6b;--good:#5fd68a}}
body{margin:0;padding:16px;background:var(--bg);color:var(--fg);font:15px/1.5 -apple-system,"Malgun Gothic",sans-serif}
h1{font-size:18px;margin:0 0 4px}.sub{color:var(--mut);margin-bottom:12px}
.bar{display:flex;gap:8px;flex-wrap:wrap;margin-bottom:12px}
input,select{padding:6px 8px;border:1px solid var(--line);border-radius:6px;background:var(--bg);color:var(--fg);font:inherit}
table{border-collapse:collapse;width:100%}th,td{border-bottom:1px solid var(--line);padding:8px;text-align:left;vertical-align:top}
th{position:sticky;top:0;background:var(--bg)}
.cer{font-size:12px;color:var(--mut);white-space:nowrap}.hi{color:var(--bad)}.lo{color:var(--good)}
.cat{font-size:12px;color:var(--mut)}
@media (max-width:700px){th:nth-child(1),td:nth-child(1){display:none}}
</style></head><body>
<h1>__TITLE__</h1>
<div class="sub">정답 / 베이스 모델 / 내 파인튜닝 결과 · 각 예측 아래 숫자는 그 발화의 CER(%, 공백 제거)</div>
<div class="bar">
<select id="cat"><option value="">전체 유형</option><option>read</option><option>answer</option><option>dialogue</option></select>
<select id="sort"><option value="idx">원래 순서</option><option value="ft_desc">내 모델 CER 높은 순</option><option value="gain_desc">베이스 대비 개선 큰 순</option><option value="gain_asc">베이스보다 나빠진 순</option><option value="rescue">복구된 발화만 (베이스 CER≥60% → 내 모델 ≤20%)</option></select>
<input id="q" placeholder="검색 (정답·예측)" size="24"><span id="n" class="sub"></span>
</div>
<table><thead><tr><th>#</th><th>정답</th><th>베이스 모델</th><th>내 파인튜닝</th></tr></thead><tbody id="tb"></tbody></table>
<script>
const D=__DATA__;
const tb=document.getElementById('tb');
const esc=s=>s.replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));
function cls(c){return c>=40?'hi':(c<=10?'lo':'')}
function render(){
  const cat=document.getElementById('cat').value,q=document.getElementById('q').value.trim(),sort=document.getElementById('sort').value;
  let r=D.map((d,i)=>({...d,i})).filter(d=>(!cat||d.cat===cat)&&(!q||(d.ref+d.base+d.ft).includes(q)));
  if(sort==='rescue'){r=r.filter(d=>d.cb>=60&&d.cf<=20);r.sort((a,b)=>(b.cb-b.cf)-(a.cb-a.cf));}
  if(sort==='ft_desc')r.sort((a,b)=>b.cf-a.cf);
  if(sort==='gain_desc')r.sort((a,b)=>(b.cb-b.cf)-(a.cb-a.cf));
  if(sort==='gain_asc')r.sort((a,b)=>(a.cb-a.cf)-(b.cb-b.cf));
  document.getElementById('n').textContent=r.length+'개';
  tb.innerHTML=r.slice(0,1500).map(d=>`<tr><td>${d.i+1}<div class="cat">${d.cat}</div></td><td>${esc(d.ref)}</td>
  <td>${esc(d.base)}<div class="cer ${cls(d.cb)}">CER ${d.cb}%</div></td><td>${esc(d.ft)}<div class="cer ${cls(d.cf)}">CER ${d.cf}%</div></td></tr>`).join('');
}
['cat','sort','q'].forEach(id=>document.getElementById(id).addEventListener('input',render));render();
</script></body></html>
"""


PAGE_ALL = """<!doctype html>
<html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>제주어 ASR 결과 비교</title>
<style>
:root{--bg:#fff;--fg:#1a1a1a;--mut:#666;--line:#ddd;--bad:#c0392b;--good:#1e8449}
@media (prefers-color-scheme:dark){:root{--bg:#161616;--fg:#e6e6e6;--mut:#999;--line:#333;--bad:#ff7b6b;--good:#5fd68a}}
body{margin:0;padding:16px;background:var(--bg);color:var(--fg);font:15px/1.5 -apple-system,"Malgun Gothic",sans-serif}
h1{font-size:18px;margin:0 0 4px}.sub{color:var(--mut);margin-bottom:12px}
.bar{display:flex;gap:8px;flex-wrap:wrap;margin-bottom:12px}
input,select{padding:6px 8px;border:1px solid var(--line);border-radius:6px;background:var(--bg);color:var(--fg);font:inherit}
table{border-collapse:collapse;width:100%}th,td{border-bottom:1px solid var(--line);padding:8px;text-align:left;vertical-align:top}
th{position:sticky;top:0;background:var(--bg)}
.cer{font-size:12px;color:var(--mut);white-space:nowrap}.hi{color:var(--bad)}.lo{color:var(--good)}
.cat{font-size:12px;color:var(--mut)}
.sum{padding:8px 10px;border:1px solid var(--line);border-radius:6px;margin-bottom:12px}
@media (max-width:700px){th:nth-child(1),td:nth-child(1){display:none}}
</style></head><body>
<h1>제주어 ASR 결과 비교</h1>
<div class="sub">정답 / 튜닝 전 Whisper / 내 파인튜닝(추가 데이터 사용) · 각 예측 아래 숫자는 그 발화의 CER(%, 공백 제거)</div>
<div class="bar">
<select id="set"></select>
<select id="cat"><option value="">전체 유형</option><option>read</option><option>answer</option><option>dialogue</option></select>
<select id="sort"><option value="idx">원래 순서</option><option value="ft_desc">내 모델 CER 높은 순</option><option value="gain_desc">튜닝 전 대비 개선 큰 순</option><option value="gain_asc">튜닝 전보다 나빠진 순</option><option value="rescue">복구된 발화만 (튜닝 전 CER≥60% → 내 모델 ≤20%)</option></select>
<input id="q" placeholder="검색 (정답·예측)" size="24"><span id="n" class="sub"></span>
</div>
<div class="sum" id="sum"></div>
<table><thead><tr><th>#</th><th>정답</th><th id="hb">튜닝 전</th><th id="hf">내 파인튜닝</th></tr></thead><tbody id="tb"></tbody></table>
<script>
const S=__DATA__;
const tb=document.getElementById('tb'),sel=document.getElementById('set');
S.forEach((s,i)=>{const o=document.createElement('option');o.value=i;o.textContent=s.label;sel.appendChild(o)});
const esc=s=>s.replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));
function cls(c){return c>=40?'hi':(c<=10?'lo':'')}
function render(){
  const s=S[+sel.value],D=s.items;
  const cat=document.getElementById('cat').value,q=document.getElementById('q').value.trim(),sort=document.getElementById('sort').value;
  document.getElementById('hb').textContent='튜닝 전 ('+s.base+')';
  document.getElementById('hf').textContent='내 파인튜닝 ('+s.ft+')';
  document.getElementById('sum').innerHTML='<b>'+esc(s.label)+'</b> · 전체 CER '+s.cer_b+'% → <b>'+s.cer_f+'%</b>'+(s.note?' · '+esc(s.note):'');
  let r=D.map((d,i)=>({...d,i})).filter(d=>(!cat||d.cat===cat)&&(!q||(d.ref+d.base+d.ft).includes(q)));
  if(sort==='rescue'){r=r.filter(d=>d.cb>=60&&d.cf<=20);r.sort((a,b)=>(b.cb-b.cf)-(a.cb-a.cf));}
  if(sort==='ft_desc')r.sort((a,b)=>b.cf-a.cf);
  if(sort==='gain_desc')r.sort((a,b)=>(b.cb-b.cf)-(a.cb-a.cf));
  if(sort==='gain_asc')r.sort((a,b)=>(a.cb-a.cf)-(b.cb-b.cf));
  document.getElementById('n').textContent=r.length+'개';
  tb.innerHTML=r.slice(0,1500).map(d=>`<tr><td>${d.i+1}<div class="cat">${d.cat}</div></td><td>${esc(d.ref)}</td>
  <td>${esc(d.base)}<div class="cer ${cls(d.cb)}">CER ${d.cb}%</div></td><td>${esc(d.ft)}<div class="cer ${cls(d.cf)}">CER ${d.cf}%</div></td></tr>`).join('');
}
['set','cat','sort','q'].forEach(id=>document.getElementById(id).addEventListener('input',render));render();
</script></body></html>
"""


def load_preds(path):
    return {json.loads(l)["id"]: json.loads(l) for l in open(path, encoding="utf-8")}


def build_items(base_dir, ft_dir, split):
    """(items, 전체 CER 튜닝 전, 전체 CER 파인튜닝). preds_<split>.jsonl 이 없으면 None."""
    bp, fp = base_dir / f"preds_{split}.jsonl", ft_dir / f"preds_{split}.jsonl"
    if not (bp.exists() and fp.exists()):
        return None
    base, ft = load_preds(bp), load_preds(fp)
    items, eb, ef, tl = [], 0, 0, 0
    for i, f in ft.items():
        if i not in base:
            continue
        r = norm_for_cer(f["ref"])
        db, df = edit_distance(r, norm_for_cer(base[i]["hyp"])), edit_distance(r, norm_for_cer(f["hyp"]))
        eb, ef, tl = eb + db, ef + df, tl + max(len(r), 1)
        items.append({"cat": f["category"], "ref": f["ref"], "base": base[i]["hyp"], "ft": f["hyp"],
                      "cb": round(db / max(len(r), 1) * 100, 1), "cf": round(df / max(len(r), 1) * 100, 1)})
    return items, round(eb / tl * 100, 2), round(ef / tl * 100, 2)


def build_all(out):
    names = {"small": "small", "medium": "medium", "large": "large-v3 (LoRA)"}
    sets = []
    for split, split_label in (("test", "test"), ("test_extra", "test_extra (새 화자 대화체)")):
        for size, (b, f) in DEFAULTS.items():
            res = build_items(HERE / b, HERE / f, split)
            if res is None:
                print(f"건너뜀: {size} {split} (preds 없음)")
                continue
            items, cb, cf = res
            sets.append({"label": f"{names[size]} · {split_label} · {len(items)}개", "base": Path(b).name,
                         "ft": Path(f).name, "items": items, "cer_b": cb, "cer_f": cf,
                         "note": "" if split == "test" else "추가 데이터 효과를 보려면 test_extra를 볼 것"})
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(sets, ensure_ascii=False).replace("</", "<\\/")
    out.write_text(PAGE_ALL.replace("__DATA__", payload), encoding="utf-8")
    print(f"저장: {out} ({len(sets)}개 세트)")
    for s in sets:
        print(f"  {s['label']}: {s['cer_b']} -> {s['cer_f']}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--size", choices=list(DEFAULTS), default="large")
    ap.add_argument("--split", default="test")
    ap.add_argument("--base", default=None, help="베이스 모델 preds 폴더 (기본: size 별 기본값)")
    ap.add_argument("--ft", default=None, help="파인튜닝 결과 preds 폴더 (기본: size 별 기본값)")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--all", action="store_true", help="small/medium/large x test/test_extra 를 한 페이지에 (runs/compare_all.html)")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    if args.all:
        build_all(args.out or HERE / "runs" / "compare_all.html")
        return

    base_dir = HERE / (args.base or DEFAULTS[args.size][0])
    ft_dir = HERE / (args.ft or DEFAULTS[args.size][1])
    bp, fp = base_dir / f"preds_{args.split}.jsonl", ft_dir / f"preds_{args.split}.jsonl"
    for p in (bp, fp):
        if not p.exists():
            sys.exit(f"{p} 가 없습니다. (--base / --ft / --split 확인)")
    base, ft = load_preds(bp), load_preds(fp)

    def cer(ref, hyp):
        r = norm_for_cer(ref)
        return round(edit_distance(r, norm_for_cer(hyp)) / max(len(r), 1) * 100, 1)

    data = []
    for i, f in ft.items():
        if i not in base:
            continue
        data.append({"cat": f["category"], "ref": f["ref"], "base": base[i]["hyp"], "ft": f["hyp"],
                     "cb": cer(f["ref"], base[i]["hyp"]), "cf": cer(f["ref"], f["hyp"])})

    title = f"{args.size}: {base_dir.name} vs {ft_dir.name} ({args.split}, {len(data)}개)"
    out = args.out or HERE / "runs" / f"compare_{args.size}_{args.split}.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    out.write_text(PAGE.replace("__TITLE__", html.escape(title)).replace("__DATA__", payload), encoding="utf-8")
    print(f"저장: {out}\n  베이스: {base_dir.name} / 파인튜닝: {ft_dir.name} / {len(data)}개")


if __name__ == "__main__":
    main()
