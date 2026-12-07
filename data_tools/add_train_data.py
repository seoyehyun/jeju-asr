"""AI Hub Training zip(2인발화 등)을 기존 val/test 를 건드리지 않고 train 에만 추가한다.

기존 data/ 의 split 은 그대로 둔다 (그래야 지금까지의 baseline·파인튜닝 결과와 비교 가능).
  - 기존 val/test 에 등장하는 화자가 한 명이라도 있는 파일은 통째로 제외 (화자 누수 방지)
  - 기존 manifest 에 이미 있는 원본 파일(source)은 건너뜀
  - zip 을 풀지 않고 스트리밍으로 읽어 청크 wav 만 저장 (preprocess.py 와 같은 청크/정제 규칙)

사용 예
  python data_tools/add_train_data.py \
      --src-zip "data/139-2.../Training/01.원천데이터/(비식별화완료)TS_03. 제주도_03. 2인발화.zip" \
      --lab-zip "data/139-2.../Training/02.라벨링데이터/(비식별화완료)TL_03. 제주도_03. 2인발화.zip" \
      --category dialogue
  python data_tools/add_train_data.py ... --limit 20      # 동작 확인용

출력: data/audio/train_extra/*.wav, data/manifests/train_extra.jsonl, data/extra_stats.json
학습에는 train_whisper.py --extra-train train_extra 로 합쳐 쓴다.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))  # 프로젝트 루트 (train_whisper 등 핵심 모듈)
import argparse
import io
import json
import re
import sys
import wave
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from preprocess import clean_text, make_chunks, parse_time

HERE = Path(__file__).resolve().parents[1]   # 프로젝트 루트


def read_manifest(path):
    return [json.loads(l) for l in open(path, encoding="utf-8")] if path.exists() else []


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src-zip", type=Path, required=True, help="원천데이터 zip (wav)")
    ap.add_argument("--lab-zip", type=Path, required=True, help="라벨링데이터 zip (json)")
    ap.add_argument("--category", choices=["read", "answer", "dialogue"], required=True)
    ap.add_argument("--data", type=Path, default=HERE / "data", help="기존 data 폴더 (val/test manifest 가 있는 곳)")
    ap.add_argument("--name", default="train_extra", help="출력 이름 (audio/<name>/, manifests/<name>.jsonl)")
    ap.add_argument("--max-len", type=float, default=28.0)
    ap.add_argument("--min-len", type=float, default=1.0)
    ap.add_argument("--max-gap", type=float, default=2.0)
    ap.add_argument("--pad", type=float, default=0.15)
    ap.add_argument("--limit", type=int, default=0, help="처리할 파일 수 제한 (0=전체)")
    ap.add_argument("--max-hours", type=float, default=0, help="이 시간만큼 모이면 중단 (0=제한 없음)")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    held = {sp: read_manifest(args.data / "manifests" / f"{sp}.jsonl") for sp in ("train", "val", "test")}
    held_speakers = {s for sp in ("val", "test") for r in held[sp] for s in r["speakers"]}
    known_sources = {r["source"] for sp in held for r in held[sp]}
    print(f"제외 대상: val/test 화자 {len(held_speakers)}명, 기존 원본 파일 {len(known_sources)}개")

    out_audio = args.data / "audio" / args.name
    out_audio.mkdir(parents=True, exist_ok=True)
    mpath = args.data / "manifests" / f"{args.name}.jsonl"

    stats = Counter()
    hours = 0.0
    zl, zs = zipfile.ZipFile(args.lab_zip), zipfile.ZipFile(args.src_zip)
    wav_index = {Path(n.replace("\\", "/")).stem: n for n in zs.namelist() if n.lower().endswith(".wav")}
    lab_names = sorted(n for n in zl.namelist() if n.lower().endswith(".json"))
    if args.limit:
        lab_names = lab_names[:args.limit]
    speakers_added = set()

    with open(mpath, "w", encoding="utf-8") as mf:
        for ln in lab_names:
            stem = Path(ln.replace("\\", "/")).stem
            stats["label_files"] += 1
            if stem in known_sources:
                stats["skip_already_in_existing_data"] += 1
                continue
            if stem not in wav_index:
                stats["skip_no_wav"] += 1
                continue
            j = json.loads(zl.read(ln).decode("utf-8"))
            speakers = [sp["speakerId"] for sp in j["speaker"]]
            if any(s in held_speakers for s in speakers):
                stats["skip_speaker_in_val_or_test"] += 1
                continue
            segs = j["transcription"]["segments"]
            for s in segs:
                s["_a"], s["_b"] = parse_time(s["startTime"]), parse_time(s["endTime"])
            segs = sorted((s for s in segs if s["_b"] > s["_a"]), key=lambda s: s["_a"])
            chunks = make_chunks(segs, args.max_len, args.max_gap, args.pad, args.min_len, stats)
            if not chunks:
                continue
            with wave.open(io.BytesIO(zs.read(wav_index[stem]))) as w:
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
                    cid = f"{stem}__{ci:02d}"
                    rel = f"audio/{args.name}/{cid}.wav"
                    with wave.open(str(args.data / rel), "wb") as o:
                        o.setnchannels(1)
                        o.setsampwidth(sw)
                        o.setframerate(sr)
                        o.writeframes(frames)
                    dur = len(frames) / (sw * sr)
                    rec = {"id": cid, "audio": rel, "text": text, "standard": standard,
                           "category": args.category, "speakers": speakers, "script_id": j["script"].get("scriptId"),
                           "duration": round(dur, 3), "source": stem, "start": round(ca, 3), "end": round(cb, 3)}
                    mf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    stats["chunks"] += 1
                    hours += dur / 3600
            speakers_added.update(speakers)
            stats["files_used"] += 1
            if args.max_hours and hours >= args.max_hours:
                print(f"--max-hours {args.max_hours} 도달, 중단")
                break
            if stats["files_used"] % 100 == 0:
                print(f"  파일 {stats['files_used']}개 / {hours:.1f}h", flush=True)

    out = {"args": {k: str(v) for k, v in vars(args).items()}, "stats": dict(stats),
           "hours": round(hours, 3), "speakers_added": len(speakers_added)}
    (args.data / "extra_stats.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n추가된 청크 {stats['chunks']}개 / {hours:.2f}h / 화자 {len(speakers_added)}명")
    for k, v in sorted(stats.items()):
        print(f"  {k}: {v}")
    print(f"저장: {out_audio}, {mpath}")


if __name__ == "__main__":
    main()
