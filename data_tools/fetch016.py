"""AI Hub 016(제주도 방언 발화, datasetkey 121) 오디오를 Vessl 에서 직접 받아 학습용 조각으로 자른다. (Claude 없이 돌아가는 고정 스크립트)

준비 (Vessl 터미널)
  export AIHUB_APIKEY=<AI Hub API 키>          # AI Hub 마이페이지에서 발급
  pip install imageio-ffmpeg soundfile          # ffmpeg 가 이미 있으면 imageio-ffmpeg 는 생략 가능
  디스크 여유 100GB 이상 권장 (zip 하나가 14~25GB, 받는 tar + 풀린 zip 이 동시에 있음)

단계
  1) python data_tools/fetch016.py plan  --work /tmp/aih016 --out plan016.jsonl        # 라벨 zip 받기 -> data_tools/select016.py 로 조각 계획 생성 (plan016.jsonl 을 이미 가지고 있으면 생략)
  2) python data_tools/fetch016.py list                                                  # 원천 zip 목록(번호, 크기, filekey)
  3) python data_tools/fetch016.py run   --plan plan016.jsonl --data data --work /tmp/aih016 --hours 80 --zips 30 42 5
       zip 을 하나씩: 받기 -> 계획에 있는 대화의 오디오만 꺼내 16kHz mono wav 로 자르기 -> zip 삭제. 목표 시간에 닿으면 멈춘다. 중단돼도 다시 실행하면 이어서 한다.
       결과: data/audio/train_016/*.wav, data/manifests/train_016.jsonl, <work>/report_<zip>.txt (점검 보고서)
  3.5) python data_tools/fetch016.py split --data data                                    # 대화 1/25 을 평가용 test_016 으로 분리 (학습/평가 섞임 방지)
  4) python data_tools/fetch016.py check --data data --model <체크포인트> --n 60 [--drop-above 0.8]
       만든 조각을 기존 모델로 받아쓰기해 라벨과 비교 -> 정렬이 어긋난 조각을 찾는다 (--drop-above 면 CER 이 그 이상인 조각을 manifest 에서 제외)
zip 이 어떤 대화를 담고 있는지는 받기 전에는 알 수 없으므로, 첫 zip 의 보고서(대화 일치율, 샘플레이트, 시간 길이)를 확인한 뒤 계속한다.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))  # 프로젝트 루트 (train_whisper 등 핵심 모듈)
import argparse
import collections
import json
import os
import random
import re
import shutil
import subprocess
import sys
import wave
import zipfile
from pathlib import Path

import numpy as np

DATASET = 121
LABEL_KEY = 572660                      # (비식별화완료)제주도_학습용데이터_1.zip  (Training 라벨)
# Training 원천 zip: 번호 -> (filekey, 대략 GB).  aihubshell -mode l -datasetkey 121 결과와 같다.
TRAIN_ZIPS = {1: (572661, 23), 10: (572662, 19), 11: (572663, 19), 12: (572664, 19), 13: (572665, 16), 14: (572666, 14),
              15: (572667, 15), 16: (572668, 15), 17: (572669, 15), 18: (572670, 15), 19: (572671, 14), 2: (572672, 23),
              20: (572673, 14), 21: (572674, 14), 22: (572675, 14), 23: (572676, 14), 24: (572677, 14), 25: (572678, 14),
              3: (572679, 22), 30: (572680, 8), 31: (572681, 25), 37: (572682, 19), 38: (572683, 14), 39: (572684, 23),
              4: (572685, 19), 40: (572686, 17), 41: (572687, 15), 42: (572688, 10), 5: (572689, 14), 6: (572690, 19),
              7: (572691, 18), 8: (572692, 18), 9: (572693, 18)}
SR = 16000
HERE = Path(__file__).resolve().parents[1]   # 프로젝트 루트


# ---------------------------------------------------------------- AI Hub 다운로드
DOWN_URL = "https://api.aihub.or.kr/down/0.6"


def merge_parts(root):
    """`<이름>.zip.part<바이트오프셋>` 조각들을 오프셋 순서로 이어 붙여 `<이름>.zip` 으로 만든다 (붙이는 즉시 조각을 지워 디스크를 아낀다).
    AI Hub 의 aihubshell 은 로케일이 UTF-8 이 아니면 한글 파일명에서 병합에 실패하고 조각까지 지워 버리므로 직접 한다."""
    groups = {}
    for p in root.rglob("*"):
        m = re.match(r"^(.*\.zip)\.part(\d+)$", p.name)
        if p.is_file() and m:
            groups.setdefault(p.with_name(m.group(1)), []).append((int(m.group(2)), p))
    for target, parts in groups.items():
        parts.sort()
        with open(target, "wb") as out:
            for _, part in parts:
                with open(part, "rb") as f:
                    shutil.copyfileobj(f, out, 16 * 1024 * 1024)
                part.unlink()
        print(f"병합: {target.name} {target.stat().st_size/1e9:.2f}GB ({len(parts)}조각)", flush=True)


def download(work, filekey):
    """AI Hub 에서 filekey 하나를 work/dl 에 받아 풀고 조각을 합친다. 받은 zip 경로 목록을 돌려준다.
    이미 받다 만 download.tar 가 있으면 이어 받는다 (curl -C -)."""
    key = os.environ.get("AIHUB_APIKEY")
    if not key:
        sys.exit("환경 변수 AIHUB_APIKEY 가 없습니다 (export AIHUB_APIKEY=...)")
    dl = work / "dl"
    shutil.rmtree(dl / "x", ignore_errors=True)
    dl.mkdir(parents=True, exist_ok=True)
    tar = dl / "download.tar"
    r = subprocess.run(["curl", "-L", "-C", "-", "-o", str(tar), "-H", f"apikey:{key}", "-w", "%{http_code}", f"{DOWN_URL}/{DATASET}.do?fileSn={filekey}"],
                       capture_output=False, stdout=subprocess.PIPE, text=True)
    code = r.stdout.strip()[-3:]
    if code not in ("200", "206", "416"):          # 416: 이미 다 받은 파일에 이어받기를 요청한 경우
        msg = tar.read_bytes()[:300] if tar.exists() else b""
        tar.unlink(missing_ok=True)
        sys.exit(f"다운로드 실패: HTTP {code}  {msg!r}\n(API 키/승인 상태/사용량을 확인하세요)")
    print(f"받음: {tar.stat().st_size/1e9:.2f}GB, 푸는 중 ...", flush=True)
    (dl / "x").mkdir()
    subprocess.run(["tar", "-xf", str(tar), "-C", str(dl / "x")], check=True)
    tar.unlink()
    merge_parts(dl / "x")
    files = [p for p in (dl / "x").rglob("*") if p.is_file()]
    print("받은 파일:", [(p.name[:40], f"{p.stat().st_size/1e9:.2f}GB") for p in files[:8]], flush=True)
    zips = sorted(p for p in files if p.suffix.lower() == ".zip")
    if not zips:
        sys.exit(f"받은 폴더에 zip 이 없습니다: {dl}/x")
    for p in zips:
        if not zipfile.is_zipfile(p):
            with open(p, "rb") as f:
                head = f.read(300)
            sys.exit(f"{p} 가 정상 zip 이 아닙니다 (크기 {p.stat().st_size} 바이트). 앞부분: {head[:200]!r}")
    return zips


def free_gb(path):
    return shutil.disk_usage(path).free / 1e9


# ---------------------------------------------------------------- 오디오
def ffmpeg_exe():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def decode16k(path):
    """어떤 형식이든 16kHz mono float32 로. 원본 정보(문자열)도 함께 돌려준다."""
    exe = ffmpeg_exe()
    p = subprocess.run([exe, "-v", "error", "-i", str(path), "-f", "s16le", "-ac", "1", "-ar", str(SR), "-"], capture_output=True, check=True)
    x = np.frombuffer(p.stdout, np.int16).astype(np.float32) / 32768.0
    info = subprocess.run([exe, "-i", str(path)], capture_output=True, text=True).stderr
    m = re.search(r"Audio: (\w+).*?(\d+) Hz, (\w+)", info)
    return x, (f"{m.group(1)} {m.group(2)}Hz {m.group(3)}" if m else "?")


def write_wav(path, x):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes())


# ---------------------------------------------------------------- 단계
def cmd_list(args):
    print("번호  filekey  GB")
    for n, (k, g) in sorted(TRAIN_ZIPS.items(), key=lambda kv: kv[1][1]):
        print(f"{n:>4}  {k}  {g}")


def cmd_plan(args):
    work = Path(args.work)
    zips = download(work, LABEL_KEY)
    sys.path.insert(0, str(HERE))
    subprocess.run([sys.executable, str(HERE / "data_tools/select016.py"), "--labels", str(zips[0]), "--out", args.out], check=True)


def load_plan(path):
    by_conv = collections.defaultdict(list)
    for ln in open(path, encoding="utf-8"):
        r = json.loads(ln)
        by_conv[r["conv"]].append(r)
    return by_conv


def process_zip(zpath, plan, data, hours_left, per_zip_cap, report):
    """zip 안에서 계획에 있는 대화를 찾아 조각으로 자른다. (manifest 행 목록, 처리한 시간) 반환."""
    out_dir = data / "audio" / "train_016"
    out_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zpath) as z:
        members = [n for n in z.namelist() if not n.endswith("/")]
        by_id = {}
        for n in members:
            for cid in re.findall(r"[A-Z]{4}\d{8}", Path(n).name):
                by_id.setdefault(cid, n)
        found = [c for c in by_id if c in plan]
        report.append(f"zip 안 파일 {len(members)}개 (예: {members[:2]}), 대화 id 로 인식된 것 {len(by_id)}개, 계획에 있는 대화 {len(found)}개")
        found.sort(key=lambda c: plan[c][0]["rank"])
        rows, hours, stats = [], 0.0, []
        tmp = zpath.parent / "_tmp_audio"
        for cid in found:
            if hours >= per_zip_cap or hours >= hours_left:
                break
            tmp.mkdir(exist_ok=True)
            member = by_id[cid]
            p = tmp / Path(member).name
            with z.open(member) as src, open(p, "wb") as dst:
                shutil.copyfileobj(src, dst)
            try:
                x, info = decode16k(p)
            except Exception as e:
                report.append(f"  {cid}: 디코드 실패 {e}")
                p.unlink(missing_ok=True)
                continue
            p.unlink(missing_ok=True)
            last_end = max(s["end"] for s in plan[cid])
            stats.append((cid, info, len(x) / SR, last_end))
            for s in plan[cid]:
                a, b = max(0, int((s["start"] - 0.05) * SR)), min(len(x), int((s["end"] + 0.05) * SR))
                if b - a < SR:
                    continue
                seg = x[a:b]
                rid = f"{cid}_{s['seg']:03d}"
                write_wav(out_dir / f"{rid}.wav", seg)
                rows.append({"id": rid, "audio": f"audio/train_016/{rid}.wav", "text": s["text"], "standard": s["standard"],
                             "category": "dialogue016", "duration": round(len(seg) / SR, 3), "speakers": [cid],
                             "ratio": s["ratio"], "age": s["age"]})
                hours += len(seg) / SR / 3600
        shutil.rmtree(tmp, ignore_errors=True)
    if stats:
        report.append("원본 형식 예: " + str(collections.Counter(s[1] for s in stats).most_common(3)))
        ratios = [s[2] / s[3] for s in stats if s[3] > 0]
        report.append(f"오디오 길이 / 라벨 마지막 시각: 평균 {np.mean(ratios):.3f} (1.0 근처면 시간이 맞음; 0.9 미만 또는 1.5 초과면 점검 필요)")
    return rows, hours


def cmd_run(args):
    work, data = Path(args.work), Path(args.data)
    plan = load_plan(args.plan)
    (data / "manifests").mkdir(parents=True, exist_ok=True)
    man = data / "manifests" / "train_016.jsonl"
    done_path = work / "done_zips.json"
    work.mkdir(parents=True, exist_ok=True)
    done = json.loads(done_path.read_text()) if done_path.exists() else {}
    have = [json.loads(l) for l in open(man, encoding="utf-8")] if man.exists() else []
    hours = sum(r["duration"] for r in have) / 3600
    print(f"계획: 대화 {len(plan)}개, 이미 처리한 조각 {len(have)}개 ({hours:.1f}h), 목표 {args.hours}h")
    order = args.zips or [n for n, _ in sorted(TRAIN_ZIPS.items(), key=lambda kv: kv[1][1])]
    for n in order:
        if hours >= args.hours:
            break
        if str(n) in done:
            print(f"zip {n}: 이미 처리함")
            continue
        key, gb = TRAIN_ZIPS[n]
        if free_gb(work) < gb * 2.3:
            sys.exit(f"디스크 여유 {free_gb(work):.0f}GB 로 zip {n}({gb}GB) 처리에 부족합니다 (필요 약 {gb*2.3:.0f}GB)")
        print(f"zip {n} 받는 중 ({gb}GB) ...", flush=True)
        report = [f"zip {n} (filekey {key})"]
        zips = download(work, key)
        for zp in zips:
            rows, h = process_zip(zp, plan, data, args.hours - hours, args.per_zip, report)
            have += rows
            hours += h
            report.append(f"  이 zip 에서 조각 {len(rows)}개, {h:.1f}h (누적 {hours:.1f}h)")
        shutil.rmtree(work / "dl", ignore_errors=True)
        with open(man, "w", encoding="utf-8") as f:
            for r in have:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        done[str(n)] = {"hours": round(hours, 2)}
        done_path.write_text(json.dumps(done))
        (work / f"report_{n}.txt").write_text("\n".join(report), encoding="utf-8")
        print("\n".join(report), flush=True)
    print(f"완료: 조각 {len(have)}개, {hours:.1f}시간 -> {man}")


def cmd_check(args):
    """만든 조각을 모델로 받아쓰기해 라벨과 비교 (정렬 어긋남 점검, 선택적으로 제외)."""
    sys.path.insert(0, str(HERE))
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor
    from eval_baseline import edit_distance, norm_for_cer
    from train_whisper import transcribe
    data = Path(args.data)
    man = data / "manifests" / "train_016.jsonl"
    rows = [json.loads(l) for l in open(man, encoding="utf-8")]
    sel = rows if args.n <= 0 else random.Random(0).sample(rows, min(args.n, len(rows)))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    proc = WhisperProcessor.from_pretrained(args.model, language="korean", task="transcribe")
    model = WhisperForConditionalGeneration.from_pretrained(args.model).to(device).eval()
    model.generation_config.forced_decoder_ids = None
    hyps = transcribe(model, proc, sel, data, device, 16, 12)
    cers = {}
    for r, h in zip(sel, hyps):
        ref = norm_for_cer(r["text"])
        cers[r["id"]] = edit_distance(ref, norm_for_cer(h)) / max(len(ref), 1)
    v = np.array(list(cers.values()))
    tot_e = sum(cers[r["id"]] * len(norm_for_cer(r["text"])) for r in sel)
    tot_n = sum(len(norm_for_cer(r["text"])) for r in sel)
    print(f"{len(sel)}개 조각, 전체 CER {tot_e/tot_n*100:.1f}%, 조각별 CER 분위수 10/50/90%: {np.percentile(v,[10,50,90]).round(2)}")
    print(f"CER >= 0.8 인 조각 {int((v>=0.8).sum())}개 ({(v>=0.8).mean()*100:.1f}%) -> 정렬이 어긋났거나 라벨이 틀렸을 가능성")
    worst = sorted(zip(sel, hyps), key=lambda p: -cers[p[0]["id"]])[:8]
    for r, h in worst:
        print(f"  [{cers[r['id']]:.2f}] {r['id']}\n     라벨: {r['text'][:60]}\n     모델: {h[:60]}")
    if args.drop_above and args.n <= 0:
        keep = [r for r in rows if cers.get(r["id"], 0) < args.drop_above]
        (data / "manifests" / "train_016_all.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
        man.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in keep) + "\n", encoding="utf-8")
        print(f"CER {args.drop_above} 이상 {len(rows)-len(keep)}개 제외 -> {len(keep)}개 ({sum(r['duration'] for r in keep)/3600:.1f}h), 원본은 train_016_all.jsonl")
    elif args.drop_above:
        print("--drop-above 는 --n 0 (전체 조각)일 때만 적용됩니다")


def cmd_split(args):
    """대화 단위로 일부(약 1/--mod)를 평가용 test_016 으로 뺀다 (같은 대화의 조각이 학습/평가에 섞이지 않게)."""
    import hashlib
    data = Path(args.data)
    man = data / "manifests" / "train_016.jsonl"
    rows = [json.loads(l) for l in open(man, encoding="utf-8")]
    is_test = lambda r: int(hashlib.md5(r["speakers"][0].encode()).hexdigest(), 16) % args.mod == 0
    te, tr = [r for r in rows if is_test(r)], [r for r in rows if not is_test(r)]
    w = lambda path, rs: Path(path).write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rs) + "\n", encoding="utf-8")
    w(data / "manifests" / "train_016_before_split.jsonl", rows)
    w(man, tr)
    w(data / "manifests" / "test_016.jsonl", te)
    print(f"학습 {len(tr)}개 ({sum(r['duration'] for r in tr)/3600:.1f}h), 평가 {len(te)}개 ({sum(r['duration'] for r in te)/3600:.1f}h, 대화 {len({r['speakers'][0] for r in te})}개)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    p = sub.add_parser("plan")
    p.add_argument("--work", default="/tmp/aih016")
    p.add_argument("--out", default="plan016.jsonl")
    p = sub.add_parser("run")
    p.add_argument("--plan", default="plan016.jsonl")
    p.add_argument("--data", default="data")
    p.add_argument("--work", default="/tmp/aih016")
    p.add_argument("--hours", type=float, default=80)
    p.add_argument("--per-zip", type=float, default=20, help="zip 하나에서 가져올 최대 시간")
    p.add_argument("--zips", type=int, nargs="*", help="처리할 zip 번호 순서 (기본: 작은 것부터)")
    p = sub.add_parser("check")
    p.add_argument("--data", default="data")
    p.add_argument("--model", required=True)
    p.add_argument("--n", type=int, default=60, help="0 이면 전부")
    p.add_argument("--drop-above", type=float, default=0.0)
    p = sub.add_parser("split")
    p.add_argument("--data", default="data")
    p.add_argument("--mod", type=int, default=25, help="대화의 1/mod 를 평가용으로")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    {"list": cmd_list, "plan": cmd_plan, "run": cmd_run, "check": cmd_check, "split": cmd_split}[args.cmd](args)


if __name__ == "__main__":
    main()
