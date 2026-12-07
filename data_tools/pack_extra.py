"""추가 train 데이터를 원격 업로드용으로 여러 개의 zip 으로 나누어 묶는다 (각 zip 은 지정 크기 이하).

  python data_tools/pack_extra.py --name train_extra --out ../upload_extra --part-mb 800

큰 파일 하나를 올리다 깨졌던 적이 있어서, 작은 조각으로 나누고 SHA256SUMS.txt 로 원격에서 검증한다.
각 zip 은 jeju_asr/ 에서 풀면 data/audio/<name>/*.wav 가 되도록 경로를 'data/...' 로 저장한다.
manifest(data/manifests/<name>.jsonl)는 part001 에 함께 들어간다.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))  # 프로젝트 루트 (train_whisper 등 핵심 모듈)
import argparse
import hashlib
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]   # 프로젝트 루트


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                return h.hexdigest()
            h.update(b)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=HERE / "data")
    ap.add_argument("--name", default="train_extra")
    ap.add_argument("--out", type=Path, default=HERE.parent / "upload_extra")
    ap.add_argument("--part-mb", type=int, default=800, help="zip 하나의 원본(압축 전) 크기 기준 상한")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    wavs = sorted((args.data / "audio" / args.name).glob("*.wav"))
    manifest = args.data / "manifests" / f"{args.name}.jsonl"
    if not wavs or not manifest.exists():
        sys.exit("추가 데이터가 없습니다. data_tools/add_train_data.py 를 먼저 실행하세요.")
    args.out.mkdir(parents=True, exist_ok=True)

    limit = args.part_mb * 1024 * 1024
    parts, cur, cur_size = [], [], 0
    for w in wavs:
        s = w.stat().st_size
        if cur and cur_size + s > limit:
            parts.append(cur)
            cur, cur_size = [], 0
        cur.append(w)
        cur_size += s
    if cur:
        parts.append(cur)

    sums = []
    for i, files in enumerate(parts, 1):
        zp = args.out / f"{args.name}_part{i:03d}.zip"
        with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as z:
            if i == 1:
                z.write(manifest, f"data/manifests/{args.name}.jsonl")
            for w in files:
                z.write(w, f"data/audio/{args.name}/{w.name}")
        sums.append(f"{sha256(zp)}  {zp.name}")
        print(f"{zp.name}: {len(files)}개, {zp.stat().st_size / 1e6:.0f}MB", flush=True)
    (args.out / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n", encoding="utf-8")
    print(f"완료: {len(parts)}개 zip + SHA256SUMS.txt -> {args.out}")


if __name__ == "__main__":
    main()
