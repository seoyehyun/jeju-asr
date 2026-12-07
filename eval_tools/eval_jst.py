"""제주학연구센터 자료 전체(60개 파일)로 받아쓰기 CER 을 재는 평가 (학습에는 쓰지 않은 자료).

  python eval_tools/eval_jst.py --models runs/small_extra/final /tmp/runs/small_v3/final --out /tmp/jst_eval

입력: data/jst_items.json (data_tools/prep_jst.py convert 결과), data/audio/jst_full/<mid>.wav
점수 방식은 eval_tools/eval_external.py 와 같다: 공백 제거 한글 CER, 음성 앞의 제목 낭독은 정답에 넣지 않고 출력 앞부분을 비용 없이 건너뛰게 정렬.
세 묶음으로 따로 보고한다: 전체 60개 / 처음 평가에 쓰던 11개(old_eval, 이전 수치 small_extra 19.67 과 비교용) / 나머지 49개.
모델을 둘 이상 주면 첫째(전) - 마지막(후) 차이와 파일 단위 부트스트랩 95% 구간도 낸다.
결과: <out>/hyp/<모델>.json (받아쓰기 원문; 있으면 건너뜀, --force 로 다시), <out>/results.json
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))  # 프로젝트 루트 (train_whisper 등 핵심 모듈)
import argparse
import json
import random
import re
import sys
import wave
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]   # 프로젝트 루트
sys.path.insert(0, str(HERE))
from eval_external import score_one, total  # noqa: E402


def hangul_only(s):
    return re.sub(r"\s+", " ", re.sub(r"[^가-힣\s]", "", s)).strip()


def load_items(data):
    items = json.loads((Path(data) / "jst_items.json").read_text(encoding="utf-8"))
    out = []
    for it in items:
        ref = " ".join(hangul_only(re.sub(r"\([^)]*\)", "", l)) for l in it["jeju"])
        wav = Path(data) / "audio" / "jst_full" / f"{it['mid']}.wav"
        if ref.strip() and wav.exists():
            out.append({"id": it["mid"], "ref": ref, "wav": wav, "old": bool(it.get("old_eval")), "dur": it["dur"]})
    return out


def read_wav(p):
    with wave.open(str(p)) as w:
        assert w.getframerate() == 16000 and w.getnchannels() == 1, f"{p}: 16kHz mono 가 아님"
        return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)


def tag_of(model):
    return model.replace("\\", "/").strip("/").replace("/", "__")


def transcribe(items, models, out, force):
    import app  # Transcriber: 28초 이하 조각으로 나눠 인식 (eval_tools/eval_external.py 와 같은 경로)
    (out / "hyp").mkdir(parents=True, exist_ok=True)
    for model in models:
        path = out / "hyp" / f"{tag_of(model)}.json"
        if path.exists() and not force:
            print(f"건너뜀(이미 있음): {path.name}")
            continue
        print(f"=== {model}", flush=True)
        tr = app.Transcriber(model)
        hyp = {}
        for it in items:
            hyp[it["id"]] = tr(app.to_16k_mono(16000, read_wav(it["wav"])))
            print(f"  {it['id']}: {hyp[it['id']][:50]}", flush=True)
        path.write_text(json.dumps(hyp, ensure_ascii=False, indent=1), encoding="utf-8")
        del tr


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", required=True, help="모델 폴더들 (첫째=전, 마지막=후로 차이를 계산)")
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="/tmp/jst_eval")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    out = Path(args.out)
    items = load_items(args.data)
    print(f"평가 파일 {len(items)}개, 총 {sum(i['dur'] for i in items)/60:.1f}분 (기존 평가 11개 중 {sum(i['old'] for i in items)}개 포함)")
    transcribe(items, args.models, out, args.force)

    res = {}
    for m in args.models:
        hyp = json.loads((out / "hyp" / f"{tag_of(m)}.json").read_text(encoding="utf-8"))
        res[m] = {i["id"]: score_one(i["ref"], hyp.get(i["id"], "")) for i in items}

    groups = {"전체": [i["id"] for i in items],
              "기존 11개": [i["id"] for i in items if i["old"]],
              "나머지": [i["id"] for i in items if not i["old"]]}
    rng = random.Random(0)

    def boot(ids, f):
        v = sorted(f([ids[rng.randrange(len(ids))] for _ in ids]) for _ in range(1000))
        return v[25], v[974]

    summary = {}
    print(f"\n{'모델':<44}" + "".join(f"{g + ' CER%':>20}" for g in groups))
    for m in args.models:
        row, summ = f"{m[-42:]:<44}", {}
        for g, ids in groups.items():
            if not ids:
                row += f"{'-':>20}"
                continue
            cer = total([res[m][i] for i in ids])
            lo, hi = boot(ids, lambda d: total([res[m][i] for i in d]))
            summ[g] = {"cer": round(cer, 2), "ci": [round(lo, 1), round(hi, 1)], "n": len(ids),
                       "jamo_cer": round(total([res[m][i] for i in ids], "jamo_edits", "jamo_len"), 2)}
            row += f"{f'{cer:.2f} ({lo:.1f}-{hi:.1f})':>20}"
        summary[m] = summ
        print(row)
    if len(args.models) > 1:
        a, b = args.models[0], args.models[-1]
        print(f"\n{a[-30:]} - {b[-30:]} (양수면 후가 좋아진 것)")
        for g, ids in groups.items():
            if not ids:
                continue
            d0 = total([res[a][i] for i in ids]) - total([res[b][i] for i in ids])
            lo, hi = boot(ids, lambda d: total([res[a][i] for i in d]) - total([res[b][i] for i in d]))
            print(f"  {g}: {d0:+.2f} 포인트, 95% 구간 {lo:+.2f} ~ {hi:+.2f}")
            summary.setdefault("diff", {})[g] = {"diff": round(d0, 2), "ci": [round(lo, 2), round(hi, 2)]}
    (out / "results.json").write_text(json.dumps({"summary": summary, "per_file": res}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n저장: {out/'results.json'}")


if __name__ == "__main__":
    main()
