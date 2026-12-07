"""센터 자료 평가(eval_jst.py)의 실제 출력을 두 모델 나란히 보는 HTML 로 만든다.

  python eval_tools/jst_view.py --eval runs/small_v3/jst_eval --out runs/small_v3/jst_eval/compare.html

파일마다: 정답(제주어 대사) / 표준어 번역 / 모델별 받아쓰기. 받아쓰기 글자는 정답과 맞춰 틀린 글자를 빨강, 빠진 정답 글자를 파랑 [ ]로 표시하고,
음성 앞의 제목 낭독으로 건너뛴 부분(점수에서 제외된 부분)은 회색으로 둔다. 위쪽 버튼으로 두 모델의 차이가 큰 순/기존 평가 11개만 등을 고를 수 있다.
"""
import argparse
import difflib
import html
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
HERE = Path(__file__).resolve().parents[1]


def hangul(s):
    return re.sub(r"[^가-힣]", "", s)


def tag_of(m):
    return m.replace("\\", "/").strip("/").replace("/", "__")


def render(ref, hyp, skip):
    """hyp 를 글자별로 표시. skip: 앞에서 점수 제외된 한글 글자 수."""
    r = hangul(ref)
    h_idx = [i for i, c in enumerate(hyp) if "가" <= c <= "힣"]
    hs = "".join(hyp[i] for i in h_idx)
    body = hs[skip:]
    sm = difflib.SequenceMatcher(None, r, body, autojunk=False)
    state = {}                      # hyp 한글 순번 -> 'ok'/'bad'
    miss = {}                       # hyp 한글 순번 앞에 끼울 빠진 정답 글자
    for op, a0, a1, b0, b1 in sm.get_opcodes():
        if op == "equal":
            for k in range(b0, b1):
                state[skip + k] = "ok"
        elif op in ("replace", "insert"):
            for k in range(b0, b1):
                state[skip + k] = "bad"
            if op == "replace":
                miss[skip + b1] = miss.get(skip + b1, "") + r[a0:a1]
        elif op == "delete":
            miss[skip + b0] = miss.get(skip + b0, "") + r[a0:a1]
    out, k = [], 0
    for c in hyp:
        if "가" <= c <= "힣":
            if k in miss:
                out.append(f"<span class=miss>[{html.escape(miss.pop(k))}]</span>")
            cls = "skip" if k < skip else state.get(k, "bad")
            out.append(f"<span class={cls}>{html.escape(c)}</span>")
            k += 1
        else:
            out.append(html.escape(c))
    if k in miss:
        out.append(f"<span class=miss>[{html.escape(miss[k])}]</span>")
    return "".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval", type=Path, required=True, help="eval_jst.py 의 --out 폴더 (results.json, hyp/)")
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    res = json.loads((args.eval / "results.json").read_text(encoding="utf-8"))
    models = list(res["per_file"])
    names = [m.replace("\\", "/").rstrip("/").split("/")[-2] if m.endswith("final") else m.split("/")[-1] for m in models]
    hyps = [json.loads((args.eval / "hyp" / f"{tag_of(m)}.json").read_text(encoding="utf-8")) for m in models]
    items = json.loads((HERE / args.data / "jst_items.json").read_text(encoding="utf-8"))
    cards, rows = [], []
    for it in items:
        mid = it["mid"]
        if mid not in res["per_file"][models[0]]:
            continue
        ref = " ".join(re.sub(r"\s+", " ", re.sub(r"[^가-힣\s]", "", re.sub(r"\([^)]*\)", "", l))).strip() for l in it["jeju"])
        sc = [res["per_file"][m][mid] for m in models]
        cer = [s["edits"] / max(s["ref_len"], 1) * 100 for s in sc]
        rows.append((mid, cer, it, ref, sc))
    rows.sort(key=lambda x: x[1][0] - x[1][-1])          # 마지막 모델이 가장 좋아진 파일이 아래, 나빠진 파일이 위
    for mid, cer, it, ref, sc in rows:
        diff = cer[0] - cer[-1]
        kind = "better" if diff > 3 else "worse" if diff < -3 else "same"
        old = " old" if it.get("old_eval") else ""
        hy = "".join(f"<div class=m><b>{html.escape(n)}</b> <span class=c>CER {c:.1f}%</span><div class=t>{render(ref, h.get(mid, ''), s['skipped_chars'])}</div></div>"
                     for n, h, c, s in zip(names, hyps, cer, sc))
        std = " ".join(x for x in it["std"] if x)
        cards.append(f"<section class='card {kind}{old}' data-diff='{diff:.2f}'><h3>{html.escape(it['title'] or it['title_page'])} "
                     f"<small>{mid} · {it['dur']:.0f}초 · {html.escape(it['chapter'])}{' · 기존 평가 11개' if old else ''}</small></h3>"
                     f"<div class=ref><b>정답(제주어)</b><div class=t>{html.escape(ref)}</div></div>"
                     f"<div class=std><b>표준어 번역</b><div class=t>{html.escape(std)}</div></div>{hy}</section>")
    summ = res["summary"]
    srow = "".join(f"<tr><td>{html.escape(n)}</td>" + "".join(f"<td>{summ[m][g]['cer']:.2f}</td>" for g in ("전체", "기존 11개", "나머지")) + "</tr>"
                   for n, m in zip(names, models))
    page = f"""<!doctype html><meta charset=utf-8><title>센터 자료 출력 비교</title>
<style>body{{font:15px/1.6 'Malgun Gothic',sans-serif;max-width:1000px;margin:20px auto;padding:0 12px;color:#222}}
table{{border-collapse:collapse}}td,th{{border:1px solid #ccc;padding:4px 10px;text-align:right}}
.card{{border:1px solid #ddd;border-radius:8px;padding:10px 14px;margin:14px 0}} h3{{margin:0 0 6px}} small{{color:#777;font-weight:normal}}
.t{{white-space:pre-wrap;word-break:keep-all}} .ref .t{{color:#064}} .std .t{{color:#666}} .m{{margin-top:6px}} .c{{color:#a00;margin-left:6px}}
.bad{{color:#d00;background:#fee}} .skip{{color:#aaa}} .miss{{color:#06c;background:#eef;font-size:90%}}
button{{margin:2px;padding:4px 10px}} .better{{border-left:5px solid #2a2}} .worse{{border-left:5px solid #d33}}</style>
<h2>센터 자료 60개: 두 모델의 실제 출력</h2>
<p>CER %(공백 제거 한글, 작을수록 좋음)</p><table><tr><th></th><th>전체 60</th><th>기존 11</th><th>나머지 49</th></tr>{srow}</table>
<p><span class=bad>빨강</span>: 정답과 다른 글자 &nbsp; <span class=miss>[파랑]</span>: 출력에서 빠진 정답 글자 &nbsp; <span class=skip>회색</span>: 음성 앞 제목 낭독(점수 제외) &nbsp;
녹색 띠: {html.escape(names[-1])} 가 3포인트 넘게 좋아진 파일, 빨간 띠: 3포인트 넘게 나빠진 파일. 정렬은 나빠진 파일이 위.</p>
<div><button onclick="f('all')">전체</button><button onclick="f('better')">{html.escape(names[-1])} 좋아진 것</button>
<button onclick="f('worse')">{html.escape(names[-1])} 나빠진 것</button><button onclick="f('old')">기존 평가 11개</button></div>
{''.join(cards)}
<script>function f(k){{document.querySelectorAll('.card').forEach(c=>c.style.display=(k=='all'||c.classList.contains(k))?'':'none')}}</script>"""
    args.out.write_text(page, encoding="utf-8")
    print(f"저장: {args.out}  ({len(cards)}개 파일, 모델 {names})")


if __name__ == "__main__":
    main()
