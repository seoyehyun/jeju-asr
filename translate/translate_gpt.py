"""GPT API 로 번역을 돌리고(translate), 번역 품질을 LLM 으로 판정한다(judge). 키는 환경 변수 OPENAI_API_KEY.

  # 1) 번역: translate/translate_prep.py / eval_tools/eval_external.py translate-prep 가 만든 batches/ 의 텍스트를 한 줄씩 독립 호출로 번역
  python translate/translate_gpt.py translate --dir translate --model <모델 이름>                         # AI Hub test 151발화
  python translate/translate_gpt.py translate --dir external/jejuhak/translate --model <모델 이름>         # 센터 자료
  #    결과: <dir>/results_gpt/batch_XX.json  (번역 채점 스크립트와 같은 형식)
  python translate/translate_score.py --dir translate --results results_gpt                               # 글자 단위 CER
  python eval_tools/eval_external.py translate-score --out external/jejuhak --results results_gpt          # (센터 자료)

  # 2) 의미 판정: 번역문이 표준어 정답과 같은 뜻인지 0/1/2 점으로 매기게 한다 (조건은 가려서 정답과 번역문만 보여 줌)
  python translate/translate_gpt.py judge --dir translate --kind internal --results results_gpt --model <모델 이름>
  python translate/translate_gpt.py judge --dir external/jejuhak/translate --kind external --results results_gpt --model <모델 이름>

각 입력을 독립된 요청으로 보내므로 같은 문장의 다른 변형(gold/튜닝 전/후)이 서로의 번역에 영향을 주지 않는다.
--dry-run 이면 API 를 부르지 않고 요청 수와 첫 요청만 보여 준다. 자료를 외부 API 로 보내는 것이므로 자료 사용 조건을 먼저 확인할 것.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))  # 프로젝트 루트 (train_whisper 등 핵심 모듈)
import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]   # 프로젝트 루트

JUDGE_SYSTEM = (
    "너는 한국어 번역 평가자다. 기준 표준어 문장(reference)과 후보 문장(candidate)을 비교해 후보가 기준과 같은 뜻을 전하는지 점수를 매긴다.\n"
    "점수\n"
    "2 = 같은 뜻 (표현·어순·높임법·띄어쓰기 차이는 허용)\n"
    "1 = 일부만 같은 뜻 (핵심 내용 일부가 빠지거나 틀림)\n"
    "0 = 다른 뜻이거나 알아볼 수 없음\n"
    "후보 맨 앞에 기준에 없는 책 제목이나 장 제목 같은 낭독 부분이 붙어 있을 수 있다. 그 부분은 무시하고 나머지 내용만 비교한다.\n"
    '출력은 JSON 한 개만: {"score": 0 또는 1 또는 2}'
)


def client():
    import openai
    return openai.OpenAI()


def translate_one(cli, model, system, text):
    r = cli.chat.completions.create(model=model, messages=[{"role": "system", "content": system}, {"role": "user", "content": text}])
    return (r.choices[0].message.content or "").strip()


def judge_one(cli, model, ref, cand):
    r = cli.chat.completions.create(
        model=model, response_format={"type": "json_object"},
        messages=[{"role": "system", "content": JUDGE_SYSTEM},
                  {"role": "user", "content": f"reference: {ref}\ncandidate: {cand}"}])
    return parse_score(r.choices[0].message.content)


def parse_score(s):
    try:
        v = int(json.loads(s)["score"])
        return v if v in (0, 1, 2) else None
    except Exception:
        return None


def cmd_translate(args):
    sys.path.insert(0, str(HERE))
    import app  # SYSTEM_PROMPT (고정 few-shot 12개)
    d = Path(args.dir)
    batches = sorted((d / "batches").glob("batch_*.json"))
    items = [(b.name, r) for b in batches for r in json.loads(b.read_text(encoding="utf-8"))]
    print(f"번역할 텍스트 {len(items)}개, 모델 {args.model}")
    if args.dry_run:
        print("첫 요청:", items[0][1]["text"][:80], "...")
        return
    cli = client()
    out = d / args.results
    out.mkdir(exist_ok=True)
    done = {}
    with ThreadPoolExecutor(args.workers) as ex:
        futs = {r["key"]: ex.submit(translate_one, cli, args.model, app.SYSTEM_PROMPT, r["text"]) for _, r in items}
        for k, f in futs.items():
            done[k] = f.result()
    for b in batches:
        rows = json.loads(b.read_text(encoding="utf-8"))
        (out / b.name).write_text(json.dumps([{"key": r["key"], "standard": done[r["key"]]} for r in rows], ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"저장: {out}")


def load_pairs(d, kind, results):
    """(조건, 파일/발화 id, 기준 표준어, 후보 번역) 목록."""
    meta = json.loads((d / "key_map.json").read_text(encoding="utf-8"))
    trans = {}
    for p in sorted((d / results).glob("*.json")):
        for r in json.loads(p.read_text(encoding="utf-8")):
            trans[r["key"]] = r["standard"]
    if kind == "external":
        parsed = {json.loads(l)["id"]: json.loads(l) for l in open(d.parent / "parsed.jsonl", encoding="utf-8")}
        std = {i: parsed[i]["standard"] for i in meta["ids"]}
    else:
        std = meta["standard"]
    rows = []
    for ck, key in meta["cond_key"].items():
        i, cond = ck.split("|", 1)
        if key in trans:
            rows.append((cond, i, std[i], trans[key]))
    return rows


def cmd_judge(args):
    d = Path(args.dir)
    rows = load_pairs(d, args.kind, args.results)
    print(f"판정할 쌍 {len(rows)}개, 모델 {args.model}")
    if args.dry_run:
        print("첫 요청:", rows[0][2][:50], "|", rows[0][3][:50])
        return
    cli = client()
    with ThreadPoolExecutor(args.workers) as ex:
        scores = list(ex.map(lambda r: judge_one(cli, args.model, r[2], r[3]), rows))
    by = {}
    for (cond, i, _, _), s in zip(rows, scores):
        by.setdefault(cond, []).append(s)
    print(f"{'입력':<36}{'평균 점수(0~2)':>14}{'2점(같은 뜻) 비율':>20}{'0점 비율':>10}{'판정 실패':>10}")
    summary = {}
    for cond, v in by.items():
        ok = [x for x in v if x is not None]
        summary[cond] = {"mean": round(sum(ok) / max(len(ok), 1), 2), "same": round(sum(x == 2 for x in ok) / max(len(ok), 1) * 100, 1),
                         "zero": round(sum(x == 0 for x in ok) / max(len(ok), 1) * 100, 1), "failed": len(v) - len(ok), "n": len(v)}
        s = summary[cond]
        print(f"{cond:<36}{s['mean']:>14.2f}{s['same']:>19.1f}%{s['zero']:>9.1f}%{s['failed']:>10}")
    (d / "judge.json").write_text(json.dumps({"summary": summary, "rows": [[r[0], r[1], s] for r, s in zip(rows, scores)]}, ensure_ascii=False, indent=1), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("translate", "judge"):
        p = sub.add_parser(name)
        p.add_argument("--dir", required=True, help="batches/ 와 key_map.json 이 있는 폴더")
        p.add_argument("--model", default=os.environ.get("OPENAI_TRANSLATE_MODEL"), help="OpenAI 모델 이름 (환경 변수 OPENAI_TRANSLATE_MODEL 로도 지정)")
        p.add_argument("--results", default="results_gpt")
        p.add_argument("--workers", type=int, default=8)
        p.add_argument("--dry-run", action="store_true")
    sub.choices["judge"].add_argument("--kind", choices=["internal", "external"], required=True)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    if not args.dry_run and not args.model:
        sys.exit("--model 로 사용할 OpenAI 모델 이름을 지정하세요 (예: 계정에서 쓸 수 있는 모델).")
    {"translate": cmd_translate, "judge": cmd_judge}[args.cmd](args)


if __name__ == "__main__":
    main()
