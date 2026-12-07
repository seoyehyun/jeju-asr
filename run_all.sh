#!/bin/bash
# 추가 데이터 실험을 순서대로 한 번에 돌린다 (한 단계가 실패해도 다음 단계는 계속 진행).
#
#   cd ~/jeju_asr
#   nohup bash run_all.sh > run_all.log 2>&1 &
#   tail -f run_all.log
#
# 사전 준비:
#   pip install "peft==0.13.2"                      # large LoRA 학습/평가에 필요
#   python3 data_tools/split_extra_test.py                     # test_extra 가 아직 없다면 (이미 했으면 생략)
#   예전 large LoRA 어댑터를 ~/models/large_lora_old/final 에 올려 둘 것 (222MB, 3단계에서 사용)
#
# 단계 (예상 시간은 small 이 추가 데이터로 1.86배 늘었던 것을 적용한 추정치):
#   1) large-v3 LoRA + 추가 데이터   ~4.3h   -> /root/runs/large_extra
#   2) large-v3 LoRA (추가 데이터 없음) test_extra 평가만   ~10분   -> /root/runs/large_base_eval
#   3) medium + 추가 데이터          ~3.4h   -> /root/runs/medium_extra
#   4) medium (추가 데이터 없음)     ~1.8h   -> /root/runs/medium_base
# 학습 옵션은 예전에 돌린 것과 같게 맞췄다 (추가 데이터 유무만 다름).
# 각 단계 로그: /root/runs/logs/<이름>.log, 끝나면 summary_*.json / preds_*.jsonl 이 각 out 폴더에 저장된다.

cd "$(dirname "$0")"
export HF_HOME=${HF_HOME:-/root/hf_cache}
mkdir -p /root/runs/logs

step() {  # step <이름> <명령...>
    local name=$1; shift
    echo "[$(date '+%F %T')] 시작: $name"
    "$@" > "/root/runs/logs/$name.log" 2>&1
    local rc=$?
    echo "[$(date '+%F %T')] 종료: $name (exit $rc)"
}

# 1) large-v3 LoRA + 추가 데이터
step large_extra python3 train_whisper.py --model openai/whisper-large-v3 --lora --grad-ckpt \
    --batch-size 4 --grad-accum 4 --lr 2e-4 --epochs 4 --warmup-steps 100 --spec-augment \
    --extra-train train_extra --extra-test test_extra --out /root/runs/large_extra

# 2) 예전 large LoRA(추가 데이터 없이 학습)를 test_extra 로 평가
if [ -f "$HOME/models/large_lora_old/final/adapter_model.safetensors" ]; then
    step large_base_eval python3 eval_tools/eval_model.py --model "$HOME/models/large_lora_old/final" \
        --splits test_extra --out /root/runs/large_base_eval
else
    echo "건너뜀: ~/models/large_lora_old/final 에 어댑터가 없음 (2단계)"
fi

# 3) medium + 추가 데이터
step medium_extra python3 train_whisper.py --model openai/whisper-medium --spec-augment \
    --batch-size 8 --grad-accum 2 --grad-ckpt \
    --extra-train train_extra --extra-test test_extra --out /root/runs/medium_extra

# 4) medium 비교군 (추가 데이터 없음, test_extra 만 추가 평가)
step medium_base python3 train_whisper.py --model openai/whisper-medium --spec-augment \
    --batch-size 8 --grad-accum 2 --grad-ckpt \
    --extra-test test_extra --out /root/runs/medium_base

echo "[$(date '+%F %T')] 전체 완료"
