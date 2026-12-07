# 실험 기록

실험을 돌릴 때마다 아래에 날짜순으로 추가한다. 서버(Vessl Workspace) 결과는 Terminate 전에 로컬 `jeju_asr/runs/`, `jeju_asr/results/`로 백업한다.

> 2026-12-07: 스크립트를 역할별 폴더로 옮겼다. 아래 기록의 명령은 당시 경로이며, 지금은 데이터 준비 `data_tools/`(add_train_data, pack_extra, split_extra_test, prep_jst, select016, fetch016 등), 평가/분석 `eval_tools/`(eval_model, eval_external, eval_noisy, eval_jst, analyze_*, make_compare), 번역 `translate/`(translate_prep, translate_gpt, translate_score)에 있다. 핵심(train_whisper, preprocess, eval_baseline 등)은 루트에 그대로다.

## 환경 (Vessl Workspace)

- Cluster `yonsei-ai-gpu`, 리소스 `gpu-1`, 이미지 PyTorch 2.3.1 (CUDA 12.1)
- GPU: NVIDIA GeForce RTX 3090, VRAM 24GB / Python 3.10.12 / 디스크 100GB
- transformers 최신 버전은 torch>=2.6을 요구해 torch 2.3.1에서 모델이 비활성화됨 → `transformers==4.46.3`, `numpy<2`로 고정 (`requirements.txt`)

## 2026-12-01 test 전체 baseline (파인튜닝 없음)

test 1,021개 (read 712 / answer 215 / dialogue 94), fp16, greedy, `language="ko"`. CER(%)는 공백 제거.
small, medium은 한 번에 실행, large-v3는 디스크 문제로 따로 실행(아래 메모).

| 모델 | read | answer | dialogue | all |
|---|---|---|---|---|
| openai/whisper-small | 85.16 | 32.53 | 57.37 | 56.31 |
| openai/whisper-medium | 48.93 | 33.87 | 39.39 | 40.30 |
| openai/whisper-large-v3 | 40.82 | 23.30 | 28.36 | 30.45 |
| rlaorrn/jeju_stt_v2 (외부, whisper-base 파인튜닝) | 41.63 | 33.94 | 37.18 | 37.32 |

jeju_stt_v2: 모델 카드의 보고 CER은 약 11.9%이나 우리 test에서는 37.3%. 평가 데이터·정규화·학습 데이터가 우리와 다를 것으로 보이나 확인하지 못했다. 반복 환각(overlong) 0건. 상세는 2026-12-03 섹션. 결과 파일: `jeju_asr/results/baseline/rlaorrn__jeju_stt_v2/`.

### 반복 환각 영향 (저장된 예측으로 재계산)

overlong = 예측(정제 후, 공백 제거) 길이가 정답의 3배를 넘는 발화. CER_wo = overlong 발화를 뺀 CER.

| 모델 | overlong / 전체 | CER (원래) | CER_wo | read | answer | dialogue (CER_wo) |
|---|---|---|---|---|---|---|
| small | 8 / 1021 | 56.31 | 40.99 | 52.41 | 32.53 | 39.80 |
| medium | 1 / 1021 | 40.30 | 39.09 | 48.93 | 31.00 | 39.39 |
| large-v3 | 0 / 1021 | 30.45 | 30.45 | 40.82 | 23.30 | 28.36 |

- small의 read 85%는 `잘게 잘게 잘게 ...`, `이제는 이제는 ...` 같은 한글 반복 환각 6건(read 712개 중)이 만든 것이다. 이 6건을 빼면 52.4%.
- 숫자만 반복하는 환각(`2. 2. 2. ...`)은 정제 과정에서 한글만 남으므로 빈 문자열이 되어 삭제 오류로만 집계된다(overlong 집계에서 빠짐). 별도 규칙으로 센 수동 확인(첫 3배 기준, 정제 전)에서는 read 8건이었다.
- 환각이 없는 부분만 보면 small(40.99)과 medium(39.09)의 차이는 작고, large-v3(30.45)가 뚜렷하게 낮다.
- medium의 answer가 small보다 나빴던 것도 1건의 환각 때문이다(제외 시 31.00 < 32.53).
- 보고할 때는 원래 CER과 환각 제외 CER(또는 반복 억제 옵션을 켠 재측정)을 같이 제시한다. `eval_baseline.py`에 `--tokens-per-sec`, `--no-repeat-ngram-size` 옵션과 overlong/cer_wo_overlong 집계를 추가했다. 기본값은 끔이라 위 숫자와 같은 조건이다.

결과 파일 위치: `jeju_asr/results/baseline/` (small, medium, large-v3, 외부 모델).

## 환경 메모: Vessl 디스크 (2026-12-01)

- 이전 워크스페이스에서 `/root`에 `No space left on device`가 발생해(원인 미확인) 모델 캐시와 결과를 `/tmp`로 옮겨 우회했다.
- 새 워크스페이스(2026-12-02~)에서는 `/root`를 그대로 사용했다 (디스크 여유 68GB).

## 2026-12-02 파인튜닝: whisper-small, whisper-medium (전체 파인튜닝)

설정: train 5,667개, 8에폭, lr 1e-5, 유효 배치 16, bf16, SpecAugment(`mask_time_prob=0.05`), 에폭마다 val 300개로 평가해 best 체크포인트 선택, test는 마지막에 한 번 평가. seed 42, 1회 실행.
- small: 배치 16. 학습 1,772초(약 30분).
- medium: 배치 8 x grad-accum 2, gradient checkpointing. 학습 6,506초(약 108분).
명령 예: `python train_whisper.py --model openai/whisper-small --out /root/runs/small --spec-augment`

test CER(%), 공백 제거. overlong(정답의 3배 넘는 예측)은 모두 0건.

| 모델 | read | answer | dialogue | all |
|---|---|---|---|---|
| small 파인튜닝 전 | 85.16 | 32.53 | 57.37 | 56.31 (환각 제외 40.99) |
| **small 파인튜닝** | 32.64 | 12.24 | 18.34 | **20.61** |
| medium 파인튜닝 전 | 48.93 | 33.87 | 39.39 | 40.30 |
| **medium 파인튜닝** | 26.75 | 10.57 | 16.84 | **17.56** |
| large-v3 파인튜닝 전 | 40.82 | 23.30 | 28.36 | 30.45 |
| jeju_stt_v2 (외부) | 41.63 | 33.94 | 37.18 | 37.32 |

val CER(%): small all 23.66 (read 25.94 / answer 22.68 / dialogue 22.01), medium all 19.75 (read 23.86 / answer 15.84 / dialogue 20.36).

주의할 점
- 파인튜닝한 small과 medium 모두 파인튜닝 전 large-v3(30.45)와 jeju_stt_v2(37.32)보다 낮다.
- small과 medium의 차이(약 3점)는 seed 1회 실행이라 노이즈 범위인지 모른다.
- val과 test의 카테고리별 값이 크게 다르다(예: small answer val 22.68 / test 12.24). test answer 215개, dialogue 94개로 작고 화자 수가 적어 split별 난이도 편차가 있을 수 있다. 절대값보다 같은 test에서의 비교로 해석한다.
- 하이퍼파라미터는 조정하지 않았다.
- 결과 파일: 로컬 `jeju_asr/runs/old_small/`, `runs/old_medium/` (`summary_*.json`, `preds_*.jsonl`, `log_history.json`). 가중치는 다운로드 중 손상되어 삭제했고 `small_base`, `medium_base`로 재학습했다.

## 2026-12-02 파인튜닝: whisper-large-v3 + LoRA

설정: LoRA r=32, alpha=64, dropout 0.05, 대상 q/k/v/out_proj/fc1/fc2 (임베딩 제외), lr 2e-4, 4에폭, 유효 배치 16(4x4), warmup 100, bf16, SpecAugment, gradient checkpointing(`use_reentrant=False`). 학습 파라미터 57.7M / 전체 1,601M (3.6%). 학습 8,418초(약 2.3시간).
- 첫 실행에서 `requires_grad` 경고가 나 `use_reentrant=False`로 고쳐 다시 시작했다 (수정 전후 비교는 하지 않음).
- val CER(300개) 에폭별: 20.31 / 17.87 / 17.99 / 17.77 (2에폭 이후 정체).

test CER(%), 환각(overlong) 0건.

| 모델 | read | answer | dialogue | all |
|---|---|---|---|---|
| large-v3 파인튜닝 전 | 40.82 | 23.30 | 28.36 | 30.45 |
| **large-v3 LoRA** | 25.23 | 10.64 | 15.62 | **16.78** |

val CER: read 21.16 / answer 15.09 / dialogue 19.33 / all 18.25.
medium 전체 파인튜닝(17.56)과 0.8점 차이는 seed 1회라 노이즈 범위일 수 있다.
결과 파일: 로컬 `jeju_asr/runs/large_base/` (이 실행은 이후 추가 데이터 실험의 비교군이라 `large_base`로 이름을 바꿨다. `final/` 어댑터 230,831,688바이트 확인).

## 2026-12-02 추가 학습 데이터 준비 (2인발화 Training)

- `add_train_data.py`로 AI Hub 139-2 Training의 제주도 2인발화를 train에만 추가. 기존 val/test는 변경 없음.
- 추가: 청크 6,261개 / 31.05h / 화자 202명 (val/test 화자가 섞인 8개 파일 제외).
- 누수 검증: 추가 데이터와 val/test의 화자 겹침 0, 원본 파일 겹침 0, test 정답과 같은 문장 0.
- test 단어 중 train에 없는 비율: 26.6% -> 19.5%.
- 업로드용 zip: `upload_extra/` (part001~005, SHA256SUMS.txt). 학습 시 `train_whisper.py --extra-train train_extra`.
- 학습 데이터가 dialogue 위주로 편중되므로 read/answer 결과가 다르게 움직일 수 있다 (미확인).

## 2026-12-02 추가 데이터에서 화자 단위 test_extra 분리

- 목적: 기존 test는 dialogue가 94개뿐이라 대화체 추가 데이터의 효과를 보기 어렵다. `train_extra`에서 새 화자만 떼어 별도 test를 만든다.
- `split_extra_test.py` (seed 42, 목표 전체 길이의 10%): 같은 화자로 이어진 발화를 묶음(연결 성분)으로 보고 묶음 단위로 선택. 화자 묶음 101개 중 기존 train/val/test 화자와 겹치는 1개는 후보에서 제외.
- 결과: `test_extra` 702개 / 3.23h / 화자 30명. `train_extra`는 5,559개 / 27.82h / 화자 172명으로 줄었다 (원본은 `train_extra_full.jsonl`로 백업). 화자 겹침 0 (스크립트 assert로 검증).
- `train_whisper.py`에 `--extra-test` 추가 (지정한 manifest를 최종 평가에 추가, 기존 test 평가는 그대로).

## 2026-12-02 small: 추가 데이터 유무 비교 (small_base vs small_extra)

설정(둘 다 동일): whisper-small 전체 파인튜닝, 8에폭, lr 1e-5, 유효 배치 16, bf16, `--spec-augment`, seed 42, 1회 실행. 추가 데이터 유무만 다름.
- `small_base`: train 5,667개(11.8h). 명령: `python3 train_whisper.py --model openai/whisper-small --spec-augment --extra-test test_extra --out /root/runs/small_base`. 학습 1,799초.
- `small_extra`: + `train_extra` 5,559개(27.8h). 명령: `... --extra-train train_extra --extra-test test_extra --out /root/runs/small_extra`. 학습 3,290초(1.86배).
- 재현 확인: `small_base` test all 20.58 vs 예전 small 20.61.

test CER(%), 공백 제거, overlong 0건 (small_extra는 val answer 1건):

| 평가 세트 | small_base | small_extra | 비고 |
|---|---|---|---|
| **test_extra** (702개, 새 화자 대화체) | 20.33 (CI 19.4-21.3) | **14.81** (CI 13.8-15.9) | 차이 5.5, 짝지은 부트스트랩 95% 5.0-6.0 |
| test all (1,021개) | 20.58 | 19.91 | 차이 0.67, 95% 0.05-1.28 (경계선) |
| test read | 33.18 | 30.09 | |
| test answer | 11.87 | 12.71 | |
| test dialogue (94개) | 18.09 | 18.18 | 표본 작음 |
| val all | 24.51 | 22.02 | |

- 해석: 대화체 추가 데이터는 새 화자의 대화체(test_extra)에서 크게 개선하고, 기존 test에서는 거의 차이가 없다. 추가한 데이터가 대화체뿐이라는 점과 맞다.
- 한계: small 한 모델, seed 1회. 발화 단위 부트스트랩은 같은 화자 발화의 상관을 무시해 구간을 좁게 잡는다. test_extra는 화자 30명.
- 결과 파일: 로컬 `jeju_asr/runs/small_base/`, `runs/small_extra/` (`summary_*.json`, `preds_*.jsonl`, `log_history.json`, `final/`).

## 2026-12-02 사고: 모델 가중치 파일이 잘려서 다운로드됨

- 예전 small/medium의 `final`/`ckpt`가 로컬에 불완전하게 받아져 있었다 (small 62%, medium 20%; safetensors 헤더가 요구하는 크기 = 8 + 헤더 길이 + 마지막 텐서 끝 오프셋과 실제 크기를 비교해 확인). 서버 업로드는 정상이었고, 텍스트 결과 파일은 영향이 없다.
- 조치: small은 같은 설정으로 `small_base`, medium은 `medium_base`로 재학습하고 깨진 가중치는 삭제했다. 2026-12-03에 `runs/*/final`의 모든 가중치가 헤더 크기 검사를 통과함을 확인했다.
- 교훈: 대용량 파일은 받은 뒤 크기·해시를 확인하고, 이어받기가 되는 `rsync -avP --partial`을 쓴다.

## 2026-12-02 추가 데이터 실험 구성 (`run_all.sh`, 서버 실행)

서버 시각 2026-12-02 14:21 시작 (RTX 3090 24GB). 4단계 순차 실행, 한 단계가 실패해도 다음 단계 진행. 결과는 아래 2026-12-03 섹션.

| 단계 | 내용 | 옵션 | 서버 결과 폴더 |
|---|---|---|---|
| 1 | large-v3 LoRA + `train_extra` | `--lora --grad-ckpt --batch-size 4 --grad-accum 4 --lr 2e-4 --epochs 4 --warmup-steps 100 --spec-augment` | `/root/runs/large_extra` |
| 2 | 예전 large LoRA 어댑터를 `test_extra`로 평가 (재학습 없음) | `eval_model.py` | `/root/runs/large_base_eval` |
| 3 | medium + `train_extra` | `--spec-augment --batch-size 8 --grad-accum 2 --grad-ckpt` | `/root/runs/medium_extra` |
| 4 | medium 비교군 (추가 데이터 없음) | 3과 같고 `--extra-train`만 제외 | `/root/runs/medium_base` |

- 새 파일: `eval_model.py`(저장된 모델/LoRA 어댑터를 지정한 manifest에서 평가), `run_all.sh`.

## 2026-12-03 추가 데이터 실험 결과 (small / medium / large)

`run_all.sh` 4단계 모두 완료 (로그 `jeju_asr/runs/logs/`). 결과를 로컬 `jeju_asr/runs/`로 내려받았고 가중치 크기 검사를 통과했다. 비교는 모두 같은 설정에서 추가 데이터 유무만 다른 쌍이다 (분석 스크립트 `jeju_asr/analyze_extra.py`).

학습 시간: small 1,799 s → 3,290 s, medium 6,396 s → 12,158 s (3.4h), large LoRA 8,417 s → 16,106 s (4.5h).

짝지은 부트스트랩 (발화 단위, 1000회, 95% 구간). 개선 = 추가 데이터 없음 − 있음 (포인트).

| 모델 | 평가 세트 | 추가 데이터 없음 | 추가 데이터 있음 | 개선 | 95% 구간 |
|---|---|---|---|---|---|
| small | test_extra (702) | 20.33 | 14.81 | 5.52 | 5.02 ~ 5.99 |
| small | test (1,021) | 20.58 | 19.91 | 0.67 | 0.09 ~ 1.31 |
| medium | test_extra (702) | 17.72 | 12.61 | 5.11 | 4.63 ~ 5.60 |
| medium | test (1,021) | 18.47 | 16.58 | 1.88 | 1.31 ~ 2.42 |
| large (LoRA) | test_extra (702) | 16.01 | 12.46 | 3.55 | 3.17 ~ 3.97 |
| large (LoRA) | test (1,021) | 16.78 | 16.24 | 0.54 | 0.09 ~ 0.98 |

기존 test 유형별 CER(%):

| 모델 | read | answer | dialogue (94) | all |
|---|---|---|---|---|
| small 추가 데이터 없음 / 있음 | 33.18 / 30.09 | 11.87 / 12.71 | 18.09 / 18.18 | 20.58 / 19.91 |
| medium 없음 / 있음 | 27.09 / 24.39 | 12.37 / 10.73 | 17.00 / 15.85 | 18.47 / 16.58 |
| large 없음 / 있음 | 25.23 / 24.15 | 10.64 / 10.65 | 15.62 / 14.87 | 16.78 / 16.24 |

- `test_extra`(새 화자 대화체)에서 세 모델 모두 3.6~5.5포인트 개선되었고 구간이 0을 크게 벗어난다. 개선폭은 모델이 클수록 작다 (5.5 → 5.1 → 3.6).
- 기존 test 전체에서는 small 0.7, medium 1.9, large 0.5포인트로 작다. 아래 재현성 변동(약 1포인트)과 비슷한 크기라 모델별 차이를 구분하기 어렵다.
- 추가 데이터를 쓴 large(`large_extra`, 16.24)와 medium(`medium_extra`, 16.58)의 차이는 0.3포인트로 구분할 수 없다. `test_extra`에서도 12.46 vs 12.61.
- 추가 데이터의 효과가 대화체라서인지 데이터 양·화자 수가 늘어서인지는 분리하지 못했다 (같은 분량의 다른 유형 데이터 비교 실험 없음).
- `test_extra`에 대한 튜닝 전 Whisper(zero-shot) 결과는 만들지 않았다.

재현성: `medium_base`(18.47)가 예전 medium(17.56)과 다르다.
- test set은 수정되지 않았다 (manifest 수정 시각 11-28, 두 실행의 예측 파일 모두 현재 test와 발화 ID·정답이 동일).
- 같은 seed·설정인데도 학습 초반 grad_norm이 25스텝에서 이미 다르다 (29.7099 vs 29.7139). GPU 연산 비결정성이 학습 과정에서 누적된 것으로 보인다 (추정).
- best 체크포인트가 다르게 선택되었다: val 300개 CER 기준 예전 medium은 5에폭(19.21), `medium_base`는 2에폭(19.13). 에폭별 val CER이 ±1포인트씩 흔들려서 선택이 바뀐다.
- 예측이 완전히 같은 발화 수: medium 172/1,021, small(예전 vs `small_base`) 518/1,021. small은 CER이 20.61 vs 20.58로 우연히 가깝다.
- 결론: 같은 설정으로 다시 학습해도 test CER이 약 1포인트 달라질 수 있다. medium vs large처럼 1포인트 안팎의 차이는 구분하지 않는다. 추가 데이터 비교의 기준은 같은 조건으로 다시 학습한 `medium_base`다.
- 에폭별 val CER 예: `small_extra`는 3에폭 20.91이 최저이고 7~8에폭은 23.3으로 올라, best 체크포인트 선택이 중요하다 (마지막 에폭 사용 시 test가 달랐을 것; 확인하지 않음).

결과 폴더 정리 (2026-12-03): `tmp/`를 없애고 모두 `jeju_asr/runs/`, `results/`로 합쳤다.
- `runs/small_base`, `small_extra`, `medium_base`, `medium_extra`, `large_base`(= 예전 large LoRA, `test_extra` 평가 포함), `large_extra`: 각 `final/`에 가중치(`medium_*`도 `final/` 안으로 이동).
- `runs/old_small`, `runs/old_medium`: 처음 실행의 텍스트 결과만 (가중치 없음). 20.61 / 17.56은 이 실행에서 나온 값이다.
- `results/baseline/`: openai whisper small/medium/large-v3, 외부 모델 `rlaorrn__jeju_stt_v2`.
- 삭제: smoke 산출물(`smoke`, `smoke_lora`), `tmp`의 large-v3 baseline 중복본(바이트 동일 확인).
- git: `FinalProject` 폴더에만 저장소를 만들었다 (`.gitignore`로 음성 데이터, zip, pdf, 가중치 제외).

## 2026-12-03 외부 모델(jeju_stt_v2) 점검과 자모 단위 CER

외부 모델 `rlaorrn/jeju_stt_v2` test 결과(로컬 `jeju_asr/results/baseline/rlaorrn__jeju_stt_v2/`에 `summary_test.json`, `preds_test.jsonl`): read 41.63 / answer 33.94 / dialogue 37.18 / all 37.32, 반복 환각(overlong) 0건.
- 예측을 열어 보면 제주어 표기로 적는다(정답을 표준어 `standard`로 바꿔 채점하면 CER 54.7%). 제주어 어휘는 상당수 맞추고, 오류는 철자 변이(허/하, 마씸/마스)와 실제 오인식(웨가칩 → 여가칩)이 섞여 있다.
- 우리 데이터에서도 같은 문장 안에서 `하는`/`허는`처럼 철자가 섞여 있어, 철자 변이는 우리 모델의 CER에도 들어 있는 노이즈다.

자모 단위 CER (보조 지표): 글자를 초성/중성/종성으로 분해(초성 ㅇ 채움 제외)해 편집거리를 계산. 허/하처럼 모음 하나가 다른 오류가 글자 단위보다 작게 반영된다. test 전체 1,021개.

| 모델 | 글자 CER | 자모 CER | 자모/글자 |
|---|---|---|---|
| whisper-small 튜닝 전 | 56.31 | 43.40 | 0.77 |
| whisper-medium 튜닝 전 | 40.30 | 28.02 | 0.70 |
| whisper-large-v3 튜닝 전 | 30.45 | 18.81 | 0.62 |
| jeju_stt_v2 (외부) | 37.32 | 22.55 | 0.60 |
| small 파인튜닝 (`small_base`) | 20.58 | 11.70 | 0.57 |
| small + 추가 데이터 | 19.91 | 11.19 | 0.56 |
| medium 파인튜닝 (`old_medium`) | 17.56 | 9.83 | 0.56 |
| large-v3 LoRA (`large_base`) | 16.78 | 9.36 | 0.56 |

- 외부 모델의 자모/글자 비율(0.60)은 우리 파인튜닝 모델(0.56)과 비슷하다. 외부 모델의 오류가 모음 하나 차이 같은 작은 철자 변이에 특별히 몰려 있지는 않다.
- 자모 기준에서도 외부 모델(22.55)과 우리 모델(9.36~11.70)의 격차가 남는다. 모델 카드 CER(약 11.9%)과 우리 측정값(37.3%)의 격차를 철자 차이로 설명하려던 추측은 이 지표로는 뒷받침되지 않았다. 원인(평가 데이터, 학습 데이터 겹침 여부, base 크기)은 확인하지 못했다.
- 자모 CER은 철자 변이를 제거한 지표가 아니고 분석용 보조 지표다. 슬라이드에서는 글자 CER을 주 지표로 쓴다.
- 스크립트: `jeju_asr/analyze_jamo.py`.

평가 분할 점검 (학습 데이터와의 겹침, `data/manifests` 기준):

| 평가 | 발화 | 학습 화자와 겹침 | 학습 문장과 같음 |
|---|---|---|---|
| test read | 712 | 100% | 0% |
| test answer | 215 | 0% | 31% |
| test dialogue | 94 | 0% | 0% |
| val read | 795 | 100% | 0% |
| val answer / dialogue | 211 / 101 | 0% / 0% | 9% / 1% |

- read는 평가 화자가 전부 학습에도 나오므로 새 화자에 대한 점수보다 낙관적일 수 있다. answer/dialogue/`test_extra`는 화자가 분리돼 있다.
- test answer의 31%는 학습과 같은 문장이다(짧은 응답일 가능성, 미확인).
- 평가는 학습과 같은 코퍼스(AI Hub 139-2)의 held-out이다. 다른 코퍼스·표기 규칙으로의 일반화는 평가하지 못했다.

어휘 통계 (학습 데이터, 어절 2만 개 무작위 표본 5회 평균):

| 그룹 | 발화 | 시간 | 고유 어절 | 어휘 다양성(TTR) | 중복 발화 | 표기-표준어 CER |
|---|---|---|---|---|---|---|
| read | 3,482 | 3.9h | 1,671 | 0.077 | 63% | 58.0 |
| answer | 1,571 | 5.2h | 8,367 | 0.341 | 30% | 27.9 |
| dialogue (기존) | 614 | 2.7h | 6,591 | 0.348 | 3% | 22.7 |
| dialogue (추가) | 5,559 | 27.8h | 31,437 | 0.373 | 17% | 14.9 |

- read는 대본 77개를 여러 화자가 반복해 읽는 구조라 어휘가 좁다. 대화는 어휘가 훨씬 다양하다.
- 표기-표준어 CER(제주어 표기와 표준어 번역의 차이)은 read가 가장 크다. 낭독문이 사투리 어휘를 집중시킨 문장이기 때문이며, 대화가 "더 제주어답다"는 근거는 아니다. "대화가 더 자연스럽다"는 것은 직접 들은 관찰이고 텍스트 통계로 측정한 것이 아니다.

## 2026-12-03 번역 시험: 받아쓴 제주어를 표준어로 번역했을 때 (large-v3 기준)

목적: 튜닝 전 Whisper가 제주어를 뜻을 알 수 없게 받아쓴 경우를 파인튜닝이 읽을 수 있는 출력으로 복구했는지, 같은 번역기를 거쳐 표준어 정답(`standard`)과 비교해 확인한다. 준비: `translate_prep.py`, 채점: `translate_score.py`, 번역 결과: `jeju_asr/translate/results/`.

설정: test에서 유형별 비율을 유지해 151발화(read 105 / answer 32 / dialogue 14), 세 조건의 텍스트 359개(중복 제거)를 섞어 불투명한 key로만 번역.
- gold: 사람이 적은 제주어 정답(번역기 상한), base: 튜닝 전 large-v3, ft: `large_extra`.
- 번역기: 이 작업 세션의 Claude(Sonnet 5.5)가 `translate/PROMPT.md` 지시문과 고정 few-shot 12개로 12개 배치를 번역. 각 입력은 그 텍스트만 근거로 번역하도록 했다.

| 입력 | 표준어 CER (%) | 95% 구간 |
|---|---|---|
| gold (상한) | 20.00 | 16.9~23.8 |
| base (튜닝 전 large-v3) | 34.64 | 31.1~38.8 |
| ft (`large_extra`) | 24.94 | 21.4~29.1 |

- base − ft = 9.70포인트, 짝지은 부트스트랩 95% 구간 7.72~11.66 (0 미포함). 파인튜닝 출력이 번역 후에도 상한(gold)에 훨씬 가깝다.
- 유형별(gold / base / ft): answer 11.0 / 23.1 / 14.4, dialogue 15.0 / 31.9 / 20.7, read 33.9 / 50.2 / 40.2. read는 번역 상한 자체가 낮다(짧고 사투리 어휘가 집중된 문장).
- 뜻이 사라진 경우의 복구: base의 표준어 CER이 60% 이상인 발화 37개 중 ft에서 20% 이하로 복구된 것은 4개, 40% 이하는 10개. 복구 기준(60%, 20%, 40%)은 내가 정한 값이다. 즉 개선의 대부분은 "완전 복구"보다 전반적인 오류 감소에서 온다.
- ft가 base보다 20포인트 이상 나빠진 발화 4개.

한계
- 번역기와 평가자가 같은 세션이며, 조건은 key로 가렸지만 같은 문장의 변형(gold/base/ft)이 여러 배치에 흩어져 있어 한 변형을 보고 다른 변형을 해석하는 누설이 있을 수 있다(노이즈가 큰 입력에 유리하므로 base−ft 차이는 과소평가 쪽). 번역 전에 `standard` 예시 몇 개를 본 적이 있다.
- 표준어 CER은 의미가 같은 다른 표현도 틀린 것으로 센다. `standard` 라벨 자체도 사람이 단 것이라 노이즈가 있다(예: 올린 야이도 → 올해는 얘도).
- 151발화, 번역기 1회 실행. 앱(`app.py`)은 API의 `claude-opus-5-5`를 기본으로 쓰므로 시험과 번역 모델이 다르다.

## 2026-12-03 웹 데모 `app.py`

- 파이프라인: 음성 → 파인튜닝 Whisper(제주어 받아쓰기) → Claude(표준어 번역). Gradio UI, 28초 초과 음성은 무음 지점에서 나눠 인식, 받아쓰기 결과는 고쳐서 다시 번역 가능. LoRA 어댑터(`large_extra/final`)도 `--model`로 지정하면 기반 모델에 합쳐서 사용.
- 확인한 것: CPU에서 `small_extra`로 test 음성 1개를 받아쓰기 성공, Gradio UI 구동(HTTP 200), 리샘플·청크 분할 동작. 확인하지 못한 것: 실제 Claude API 호출(이 환경에 API 키 없음, 키 없을 때는 안내 문구가 나오는 것만 확인).
- 로컬 환경에 `transformers==4.46.3`, `peft==0.13.2`, `gradio`, `anthropic`을 설치했다.

## 2026-12-03 test_extra: 튜닝 전 Whisper 포함 비교

서버에서 `eval_baseline.py --split test_extra`로 튜닝 전 Whisper 3종을 평가 (결과 `jeju_asr/results/baseline/*/preds_test_extra.jsonl`). `test_extra`(702개, 새 화자 대화체) CER(%), 공백 제거. 개선과 구간은 발화 단위 짝지은 부트스트랩(1000회).

| 모델 | 튜닝 전 | 추가 데이터 없이 파인튜닝 | 추가 데이터로 파인튜닝 | 튜닝 전 대비 개선 (95% 구간) | 튜닝 전 overlong |
|---|---|---|---|---|---|
| small | 40.57 | 20.33 | 14.81 | 25.76 (19.86~32.31) | 8건 (제외 시 32.45) |
| medium | 38.70 | 17.72 | 12.61 | 26.09 (21.61~31.45) | 7건 (제외 시 32.42) |
| large-v3 (LoRA) | 24.26 | 16.01 | 12.46 | 11.80 (11.06~12.61) | 0건 |

- 파인튜닝 전→후(추가 데이터 없음) 감소는 small 20.2, medium 21.0, large 8.3포인트이고, 추가 데이터로 더 줄어든 폭은 5.5, 5.1, 3.6포인트다. 대화체 평가에서도 파인튜닝 자체의 효과가 가장 크고 추가 데이터의 효과가 그 위에 더해진다.
- small과 medium의 튜닝 전 값에는 반복 환각이 8건, 7건 들어 있어 구간이 넓고, 환각을 제외하면 32%대(제외 시 값은 환각 발화만 뺀 CER)다. 환각 제외 후에도 파인튜닝 결과와의 차이는 크다.
- large-v3 행의 "추가 데이터 없이"는 예전 LoRA 실행(`large_base`)이다. 튜닝 전과 파인튜닝 모델은 같은 `test_extra`로 평가했고 화자가 train과 겹치지 않는다.

## 2026-12-04 외부 코퍼스 검증: 제주학연구센터 구술 자료 (small, medium)

자료: 「제주 사난 제줏사름」 구술 자료 제6장, mp3 11개(총 361초) + 같은 이름의 txt. 센터가 전부 사용해도 된다고 함. 자료는 저장소에 넣지 않는다 (`jeju_asr/external/`, `jejuhak archive/`는 .gitignore). 평가만 하고 학습에는 쓰지 않았다.
- txt: 위에 제목 3줄, 이어서 `○`/`●`/`◎` 제주어 대사 줄 + 들여쓴 표준어 줄. 제주어 줄의 괄호(`몰(ㅁㆍㄹ)린`)는 아래아 낱자모 표기라 괄호째 지웠다. 음성 맨 앞에는 제목을 표준어로 읽는 부분이 있다.
- 채점: 정답 = 제주어 대사 줄만(65줄, 854자, 공백 제거). 모델 출력의 **앞부분은 비용 없이 건너뛸 수 있게** 정렬(표준어 제목 낭독 제외, 건너뛴 길이 평균 약 25자). 정답 전체는 다 맞춰야 하고 출력 뒤쪽 군더더기는 오류로 센다. 구간은 파일 단위 부트스트랩(파일 11개라 넓다). 스크립트 `eval_external.py`, 결과 보기 `external/jejuhak/compare.html`.
- 같은 28초 조각 인식·반복 억제 설정(초당 8토큰 상한)을 모든 모델에 적용, CPU fp32.

| 모델 | 받아쓰기 CER % (95% 구간) | 자모 CER % |
|---|---|---|
| whisper-small 튜닝 전 | 43.09 (38.6~49.4) | 22.58 |
| whisper-small 파인튜닝 | 19.67 (16.9~22.4) | 9.34 |
| whisper-medium 튜닝 전 | 38.41 (34.1~43.4) | 21.41 |
| whisper-medium 파인튜닝 | 16.51 (14.6~18.6) | 7.10 |

튜닝 전 − 후: small 23.42포인트 (95% 구간 19.40~27.86), medium 21.90포인트 (16.53~27.82). 11개 파일 모두 두 모델에서 개선. small과 medium 파인튜닝은 구간이 겹친다.
쌍자음·ㅐ/ㅔ를 같게 봐도 (small 파인튜닝 기준) 19.67 → 17.56으로 크게 달라지지 않는다 (AI Hub test도 19.91 → 18.90).

번역 시험 (같은 입력 조건을 가린 채 세션의 Claude가 번역, 표준어 줄과 글자 비교, 같은 앞부분 제외 정렬, 55개 텍스트):

| 입력 | 표준어 CER % (95% 구간) |
|---|---|
| 사람이 적은 제주어 (gold, 상한) | 19.05 (13.7~24.7) |
| small 튜닝 전 | 43.40 (37.6~49.6) |
| small 파인튜닝 | 26.27 (21.8~30.6) |
| medium 튜닝 전 | 41.04 (36.9~45.4) |
| medium 파인튜닝 | 26.04 (20.1~31.9) |

번역 기준 튜닝 전 − 후: small 17.14포인트 (11.76~23.50), medium 14.99포인트 (11.12~20.48).
한계: 파일 11개(대사 65줄), 짧은 낭독형 대본 음성(자연스러운 대화가 아님), 센터와 AI Hub의 표기 규칙 차이, 번역 때 파일 01의 표준어 라벨을 이전에 본 적이 있음(편향 가능성), 번역 평가는 의미가 아니라 글자 비교. 모델 크기 효과(small vs medium)는 구간이 겹쳐 구분하지 않는다.
운영 메모: C: 디스크 여유가 부족하면 medium 로딩 중 segfault가 난다 (여유 3GB 이상 필요). Hugging Face 다운로드가 중간에 멈춰 이어받기가 필요했다.


## 2026-12-07 3차 업데이트(v3): 잡음 증강 + AI Hub 016 추가 학습 (small)
요약만 적는다. 데이터 구성, 설정, 전체 결과, 한계는 `docs/v3_training_results.md`.

- 시작 모델 `small_extra`, 추가 데이터 AI Hub 016 선별본 39.8h(10,005조각) + 기존 train/train_extra, 3에폭, lr 5e-6, 잡음 증강(`--aug`), RTX 3090 에서 약 37.7분.
- test 전체 19.91 → 18.22, test_extra 14.81 → 14.08. 잡음 4조건(백색 SNR20/10, 핑크 SNR10, 브라운 SNR5)은 모두 개선(−1.9 ~ −5.2 포인트), 백색 SNR10 은 38.47 → 33.31.
- 학습에 쓰지 않은 센터 자료 60개: 22.44 → 23.28 (전체 −0.84, 95% 구간 −1.83 ~ +0.11, 유의한 차이 없음).
- 원인으로 유력한 것: 데이터셋 간 표기 규칙 차이 (016 `햄/갔/랜`, 센터 `헴/갓/렌`). 센터 표기에 맞추는 글자 단위 후처리를 센터 60개로 만들어 교차검증하면 23.28 → 20.97. 이 후처리는 제출 수치에 적용하지 않았고 실시간 UI 의 선택 기능으로만 넣었다.
- 한계: 한 번의 일괄 학습이라 데이터/추가 에폭/잡음 증강의 효과를 분리하지 못했고, test_016 은 77조각뿐이라 이전 모델과 비교하지 못했다. 잡음 평가는 합성 잡음 기준이다.
