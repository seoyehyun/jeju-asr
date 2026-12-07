"""센터 표기 후처리: 모델 출력의 글자를 제주학연구센터 표기로 바꾼다 (랜->렌, 햄->헴, 갔->갓 ...).

규칙은 lm/center_spelling_rules.json (data_tools/make_spelling_rules.py 가 센터 자료로 만든 것; 사람이 고쳐도 된다).
센터 표기 기준이므로 AI Hub(139-2, 016) 표기로 점수를 낼 때는 쓰지 않는다.
"""
import json
import re
from pathlib import Path

RULES_PATH = Path(__file__).resolve().parent / "lm" / "center_spelling_rules.json"
_cache = {}


def load_rules(path=RULES_PATH):
    path = Path(path)
    if path not in _cache:
        _cache[path] = json.loads(path.read_text(encoding="utf-8"))["rules"] if path.exists() else {}
    return _cache[path]


def apply(text, rules=None):
    rules = load_rules() if rules is None else rules
    if not rules or not text:
        return text
    return re.sub(r"[가-힣]", lambda m: rules.get(m.group(0), m.group(0)), text)
