"""train_jst 조각을 기존 모델로 다시 받아쓰기해 라벨과 CER 이 높은 조각(정렬이 어긋났거나 쉼에서 잘린 것)을 제외한다.
  python data_tools/filter_jst.py --max-cer 0.45     ->  data/manifests/train_jst.jsonl 을 덮어쓰고 원본은 train_jst_all.jsonl 로 보관"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))  # 프로젝트 루트 (train_whisper 등 핵심 모듈)
import argparse, json, re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval_baseline import edit_distance
from realtime_asr import FasterBackend, read_wav16k

oh = lambda s: re.sub(r"[^가-힣]", "", s)
ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data")
ap.add_argument("--model", default="runs/small_extra/final_ct2_int8")
ap.add_argument("--max-cer", type=float, default=0.45)
a = ap.parse_args()
sys.stdout.reconfigure(encoding="utf-8")
man = Path(a.data) / "manifests" / "train_jst.jsonl"
rows = [json.loads(l) for l in open(man, encoding="utf-8")]
b = FasterBackend(a.model, 8)
keep = []
for r in rows:
    h = b(read_wav16k(Path(a.data) / r["audio"]))
    c = edit_distance(oh(r["text"]), oh(h)) / max(len(oh(r["text"])), 1)
    r["model_cer"] = round(c, 3)
    if c <= a.max_cer:
        keep.append(r)
(Path(a.data) / "manifests" / "train_jst_all.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
man.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in keep) + "\n", encoding="utf-8")
print(f"{len(rows)}조각 -> {len(keep)}조각 ({sum(r['duration'] for r in keep)/60:.1f}분), CER>{a.max_cer} 제외")
