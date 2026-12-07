"""제주학 아카이브(jst.re.kr) 음성 자료 수집: 목록 -> 상세 페이지의 텍스트 + mp3.

  python data_tools/scrape_jst.py survey   --out external/jst --cids 210401 210403 210404 210406 210408   # 목록/본문/mp3 크기만 (다운로드 안 함)
  python data_tools/scrape_jst.py download --out external/jst --min-text 200                            # 텍스트가 있는 항목의 mp3 받기
자료는 센터가 이용을 허락했고 사이트 표기는 공공누리 출처표시다. 서버 부담을 줄이려고 요청 사이에 --delay 초 쉰다.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))  # 프로젝트 루트 (train_whisper 등 핵심 모듈)
import argparse
import html
import json
import re
import sys
import time
import urllib.request
from pathlib import Path

BASE = "http://www.jst.re.kr/"
UA = {"User-Agent": "Mozilla/5.0 (research; jeju-asr)"}


def fetch(url, binary=False, tries=3):
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                data = r.read()
                return data if binary else data.decode("utf-8", "replace")
        except Exception:
            if k == tries - 1:
                raise
            time.sleep(2 * (k + 1))


def head_size(url):
    req = urllib.request.Request(url, headers=UA, method="HEAD")
    with urllib.request.urlopen(req, timeout=30) as r:
        return int(r.headers.get("Content-Length", 0))


def list_mids(cid, delay):
    mids, page = [], 1
    while True:
        s = fetch(f"{BASE}digitalArchive.do?cid={cid}&curPage={page}")
        found = list(dict.fromkeys(re.findall(r"digitalArchiveDetail\.do\?cid=\d+&mid=(RC\d+)", s)))
        new = [m for m in found if m not in mids]
        if not new:
            return mids
        mids += new
        page += 1
        time.sleep(delay)


def _text(frag):
    t = re.sub(r"<script.*?</script>|<style.*?</style>|<!--.*?-->", "", frag, flags=re.S)
    t = re.sub(r"<br\s*/?>|</p>|</div>|</tr>|</li>", "\n", t)
    t = html.unescape(re.sub(r"<[^>]+>", "", t))
    lines = [re.sub(r"[ \t​　\xa0]+", " ", ln).strip() for ln in t.split("\n")]
    return "\n".join(ln for ln in lines if ln)


def parse_detail(s):
    """상세 페이지 -> 제목, 본문 텍스트, 사이드바 정보 (구조: div.board-header h3, div.editor_reset, div.board-sidebar dl)."""
    h = re.search(r"<h3>(.*?)</h3>", s, flags=re.S)
    if not h:
        return None
    body = re.search(r'<div class="editor_reset">(.*?)</div>\s*</div><!--//board-contents-->', s, flags=re.S)
    side = {_text(k): _text(v) for k, v in re.findall(r"<dt>(.*?)</dt>\s*<dd>(.*?)</dd>", s, flags=re.S)}
    return {"title": _text(h.group(1)), "body": _text(body.group(1)) if body else "", "category": side.get("매체별", ""),
            "field": side.get("학문별", ""), "year": side.get("생산연도", ""), "author": side.get("저자명", ""),
            "has_audio": "/upload/mp3/" in s}


def survey(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    idx_path = out / "index.json"
    idx = json.loads(idx_path.read_text(encoding="utf-8")) if idx_path.exists() else {}
    for cid in args.cids:
        mids = list_mids(cid, args.delay)
        print(f"cid {cid}: {len(mids)}개", flush=True)
        for n, mid in enumerate(mids, 1):
            if mid in idx:
                continue
            d = parse_detail(fetch(f"{BASE}digitalArchiveDetail.do?cid={cid}&mid={mid}"))
            if d is None:
                print("  파싱 실패", mid)
                continue
            try:
                d["mp3_bytes"] = head_size(f"{BASE}upload/mp3/{mid}.mp3")
            except Exception:
                d["mp3_bytes"] = 0
            d["cid"] = cid
            idx[mid] = d
            time.sleep(args.delay)
            if n % 20 == 0:
                idx_path.write_text(json.dumps(idx, ensure_ascii=False, indent=1), encoding="utf-8")
        idx_path.write_text(json.dumps(idx, ensure_ascii=False, indent=1), encoding="utf-8")
    print("저장:", idx_path)


def download(args):
    out = Path(args.out)
    idx = json.loads((out / "index.json").read_text(encoding="utf-8"))
    (out / "mp3").mkdir(exist_ok=True)
    cids = set(args.cids) if args.cids else None
    todo = [m for m, d in idx.items() if len(d["body"]) >= args.min_text and (cids is None or d["cid"] in cids)]
    print(f"받을 항목 {len(todo)}개")
    for n, mid in enumerate(todo, 1):
        p = out / "mp3" / f"{mid}.mp3"
        if p.exists() and p.stat().st_size == idx[mid]["mp3_bytes"]:
            continue
        p.write_bytes(fetch(f"{BASE}upload/mp3/{mid}.mp3", binary=True))
        time.sleep(args.delay)
        if n % 10 == 0:
            print(f"  {n}/{len(todo)}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["survey", "download"])
    ap.add_argument("--out", default="external/jst")
    ap.add_argument("--cids", nargs="*", default=["210401", "210403", "210404", "210406", "210408"])
    ap.add_argument("--delay", type=float, default=0.4)
    ap.add_argument("--min-text", type=int, default=200, help="본문이 이 글자 수 이상인 항목만 다운로드")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    {"survey": survey, "download": download}[args.cmd](args)


if __name__ == "__main__":
    main()
