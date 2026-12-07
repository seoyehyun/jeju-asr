"""자모 단위 CER (보조 지표): 글자를 초성/중성/종성으로 분해(초성 ㅇ 채움 제외)해 편집거리를 계산한다.

  python eval_tools/analyze_jamo.py

허/하처럼 모음 하나가 다른 철자 변이가 글자 단위보다 작게 반영된다. 철자 변이를 제거하는 지표는 아니다.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))  # 프로젝트 루트 (train_whisper 등 핵심 모듈)
import json, sys, unicodedata, os
sys.path.insert(0, '.')
from eval_baseline import edit_distance, norm_for_cer
sys.stdout.reconfigure(encoding='utf-8')

def jamo(s):
    s = norm_for_cer(s)
    d = unicodedata.normalize('NFD', s)
    return d.replace('\u110b', '')   # 초성 ㅇ(채움) 제거

models = [
 ('whisper-small 튜닝 전', 'results/baseline/openai__whisper-small'),
 ('whisper-medium 튜닝 전', 'results/baseline/openai__whisper-medium'),
 ('whisper-large-v3 튜닝 전', 'results/baseline/openai__whisper-large-v3'),
 ('jeju_stt_v2 (외부)', 'results/baseline/rlaorrn__jeju_stt_v2'),
 ('small 파인튜닝 (small_base)', 'runs/small_base'),
 ('small + 추가 데이터', 'runs/small_extra'),
 ('medium 파인튜닝', 'runs/old_medium'),
 ('large LoRA 파인튜닝', 'runs/large_base'),
]
print(f"{'모델':<22}{'글자 CER':>9}{'자모 CER':>9}{'자모/글자':>9}")
for name, d in models:
    p = f'{d}/preds_test.jsonl'
    if not os.path.exists(p):
        print(f'{name:<22} (preds 없음: {p})'); continue
    R = [json.loads(l) for l in open(p, encoding='utf-8')]
    ce = sum(edit_distance(norm_for_cer(r['ref']), norm_for_cer(r['hyp'])) for r in R)
    cl = sum(len(norm_for_cer(r['ref'])) for r in R)
    je = sum(edit_distance(jamo(r['ref']), jamo(r['hyp'])) for r in R)
    jl = sum(len(jamo(r['ref'])) for r in R)
    print(f"{name:<22}{ce/cl*100:>9.2f}{je/jl*100:>9.2f}{(je/jl)/(ce/cl):>9.2f}")
