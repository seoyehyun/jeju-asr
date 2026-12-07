"""train_extra 에서 화자 단위로 일부(기본 ~10% 길이)를 떼어 test_extra 로 만든다.

  python data_tools/split_extra_test.py                 # data/manifests/{train_extra,test_extra}.jsonl 생성
  python data_tools/split_extra_test.py --frac 0.1 --seed 42 --dry-run   # 결과만 확인

- 오디오 파일은 옮기지 않는다 (manifest 의 audio 경로는 그대로 audio/train_extra/...).
- 2인 대화는 화자가 여러 녹음에 걸쳐 짝을 바꿔 나오므로, 같은 화자로 이어진 발화를 한 묶음(연결 성분)으로 보고
  묶음 단위로 뽑는다. 따라서 test_extra 화자는 남은 train_extra 에 한 명도 없다.
- 기존 train / val / test 에 나오는 화자가 섞인 묶음은 test_extra 후보에서 제외한다 (기존 train 과의 화자 누수 방지).
- 원본은 data/manifests/train_extra_full.jsonl 로 한 번만 백업하고, 다시 실행해도 항상 그 백업에서 새로 나눈다.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))  # 프로젝트 루트 (train_whisper 등 핵심 모듈)
import argparse
import json
import random
import shutil
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]   # 프로젝트 루트


def read(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]


def write(p, rows):
    with open(p, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=HERE / "data")
    ap.add_argument("--name", default="train_extra")
    ap.add_argument("--test-name", default="test_extra")
    ap.add_argument("--frac", type=float, default=0.10, help="전체 길이(시간) 대비 test_extra 비율")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    man = args.data / "manifests"
    full = man / f"{args.name}_full.jsonl"
    src = man / f"{args.name}.jsonl"
    if not full.exists():
        if not src.exists():
            sys.exit(f"{src} 가 없습니다.")
        if not args.dry_run:
            shutil.copyfile(src, full)
            print(f"원본 백업: {full.name}")
    rows = read(full if full.exists() else src)

    # 화자 → 묶음 (union-find)
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for r in rows:
        sp = r["speakers"]
        for s in sp:
            find(s)
        for s in sp[1:]:
            parent[find(s)] = find(sp[0])

    groups = defaultdict(lambda: {"speakers": set(), "rows": [], "sec": 0.0})
    for r in rows:
        g = groups[find(r["speakers"][0])]
        g["speakers"].update(r["speakers"])
        g["rows"].append(r)
        g["sec"] += r["duration"]

    other = set()
    for n in ("train", "val", "test"):
        p = man / f"{n}.jsonl"
        if p.exists():
            other |= {s for r in read(p) for s in r["speakers"]}

    cand = [g for g in groups.values() if not (g["speakers"] & other)]
    excluded = len(groups) - len(cand)
    total = sum(r["duration"] for r in rows)
    target = total * args.frac
    print(f"전체 {len(rows)}개 {total/3600:.1f}h, 화자 묶음 {len(groups)}개 (기존 train/val/test 화자와 겹쳐 제외 {excluded}개)")

    # 전체 길이 대비 비율이 목표 근처가 되도록, 묶음을 섞은 뒤 목표를 넘지 않는 선까지 담는다
    rng = random.Random(args.seed)
    rng.shuffle(cand)
    picked, acc = [], 0.0
    for g in cand:
        if acc + g["sec"] <= target * 1.1:
            picked.append(g)
            acc += g["sec"]
        if acc >= target:
            break
    if not picked:
        sys.exit("후보 묶음이 없어 test_extra 를 만들 수 없습니다.")

    test_ids = {r["id"] for g in picked for r in g["rows"]}
    test_rows = [r for r in rows if r["id"] in test_ids]
    train_rows = [r for r in rows if r["id"] not in test_ids]
    ts = {s for g in picked for s in g["speakers"]}
    tr_sp = {s for r in train_rows for s in r["speakers"]}
    assert not (ts & tr_sp), "test_extra 와 train_extra 화자가 겹칩니다"
    print(f"{args.test_name}: {len(test_rows)}개 {sum(r['duration'] for r in test_rows)/3600:.2f}h, 화자 {len(ts)}명")
    print(f"{args.name}(남음): {len(train_rows)}개 {sum(r['duration'] for r in train_rows)/3600:.2f}h, 화자 {len(tr_sp)}명")
    print("화자 겹침: 0 (확인)")

    if args.dry_run:
        print("[dry-run] 파일은 쓰지 않았습니다.")
        return
    write(man / f"{args.test_name}.jsonl", test_rows)
    write(src, train_rows)
    print(f"저장: {args.test_name}.jsonl, {args.name}.jsonl (원본은 {full.name})")


if __name__ == "__main__":
    main()
