# 제주어 ASR (Whisper fine-tuning)

AI Hub `139-2 중·노년층 한국어 방언 데이터(제주도)` 로 Whisper를 fine-tuning하는 프로젝트.

## 폴더 구조

루트에는 핵심 스크립트만 두고, 나머지는 역할별 폴더에 있다. 모든 스크립트는 프로젝트 루트(이 폴더)에서 `python 폴더/이름.py` 로 실행한다.

| 위치 | 내용 |
|---|---|
| 루트 | `preprocess.py`(전처리), `train_whisper.py`(학습), `eval_baseline.py`(튜닝 전 평가/공용 함수), `augment.py`(잡음 증강), `transcribe.py`, `app.py`, `realtime_asr.py`(실시간 UI) |
| `data_tools/` | 데이터 준비: `add_train_data`, `pack_extra`, `split_extra_test`, `prep_jit_text`, 센터 자료(`scrape_jst`, `prep_jst`, `filter_jst`), 016(`select016`, `fetch016`) |
| `eval_tools/` | 평가/분석: `eval_model`, `eval_noisy`(잡음 조건), `eval_external`/`eval_jst`(센터 자료), `analyze_extra`, `analyze_jamo`, `make_compare` |
| `translate/` | 번역 시험: `translate_prep`, `translate_gpt`, `translate_score` (입출력 데이터도 같은 폴더) |

## 전처리

```bash
python preprocess.py                  # 전체 (기본 경로 사용)
python preprocess.py --limit 40       # 동작 확인용 소량
python preprocess.py --data-root <AI Hub 데이터 폴더> --out <출력 폴더>
```

- 표준 라이브러리만 사용. `--data-root` 아래에서 `01.원천데이터`/`02.라벨링데이터`를 가진 폴더(Validation, Training 등)를 자동 탐색해 합친다.
- 출력(`data/`): `audio/{train,val,test}/*.wav`, `manifests/{train,val,test}.jsonl`, `stats.json`
- 재실행 전에 `data/`를 지울 것 (split이 바뀌면 옛 파일이 남는다).

### manifest 필드

| 필드 | 설명 |
|---|---|
| `audio` | `data/` 기준 상대 경로 (16kHz 모노 wav, 30초 이내) |
| `text` | 제주어 표기 (한글과 공백만) — **ASR 정답** |
| `standard` | 표준어 번역 (제주어·표준어가 같은 단어는 원문 유지) — 번역/후처리용 |
| `category` | `read`(따라말하기) / `answer`(질문에 답하기) / `dialogue`(2인발화) |
| `speakers`, `script_id`, `source`, `start`, `end`, `duration` | 메타데이터 |

### 처리 규칙

- 단어 타임스탬프로 최대 28초 청크로 분할 (무음 2초 이상이면 끊음, 1초 미만 청크 제거)
- `#이름#` 등 비식별화 구간은 **오디오째 제외** (청크 경계로 사용)
- 한글·공백 외 문자 제거, 영문/숫자가 섞인 청크는 제외
- split (seed 42, 약 80/10/10, 카테고리별 시간 비율 유지)
  - `read`: **문장(script) 단위** 분리 — 모든 화자가 같은 문장을 읽으므로 화자 분리 불가
  - `answer`/`dialogue`: **화자 단위** 분리 (겹침 없음)

### 평가 시 주의

- CER은 **공백을 제거하고** 계산할 것 (띄어쓰기 표기가 불안정).
- `read`의 test 화자는 train에도 등장한다 (문장만 겹치지 않음). 화자 일반화 성능은 `answer`/`dialogue`로 본다.
- 서로 다른 script_id인데 텍스트가 같은 짧은 문장이 train/test에 3개 겹친다 (무시 가능한 수준).

## Baseline 평가 (GPU에서 실행)

로컬은 문법·소량 확인용으로만 쓰고, 모델 추론과 학습은 Vessl GPU에서 한다.

```bash
pip install -r requirements.txt                 # torch는 재설치하지 말 것
# 1) smoke test (몇 분): 파이프라인이 도는지만 확인
python eval_baseline.py --models openai/whisper-small --split val --limit 64
# 2) 본 측정: fine-tuning 없는 Whisper의 test CER
python eval_baseline.py --models openai/whisper-small openai/whisper-medium openai/whisper-large-v3
```

- 결과: `results/baseline/<모델>/preds_test.jsonl`(발화별 정답/예측), `summary_test.json`(카테고리별 CER)
- `read` / `answer` / `dialogue` 별 CER과 전체 CER이 표로 출력된다.
- OOM이 나면 `--batch-size 8` 등으로 줄인다.

### Vessl에 데이터 올리기

1. Workspace 생성: Cluster `yonsei-ai-gpu`, GPU 1장, PyTorch 이미지 (VPN 필수)
2. 이 폴더에서 `data/`를 zip으로 묶어(약 1.7GB) VSCode SSH 연결로 Workspace에 업로드하고 압축 해제
   (대안: 원본 AI Hub 데이터를 올리고 Workspace 안에서 `preprocess.py` 실행)
3. 코드(`*.py`, `requirements.txt`)도 같은 방식으로 업로드
4. **결과(`results/`)와 체크포인트는 Terminate 전에 반드시 로컬로 백업** (삭제 시 복구 불가)

## 현재 데이터 (Validation 분할만)

| split | read | answer | dialogue | 합계 |
|---|---|---|---|---|
| train | 3,482 / 3.94h | 1,571 / 5.17h | 614 / 2.73h | 5,667 / 11.84h |
| val | 795 / 0.50h | 211 / 0.64h | 101 / 0.34h | 1,107 / 1.49h |
| test | 712 / 0.49h | 215 / 0.65h | 94 / 0.34h | 1,021 / 1.49h |

(청크 수 / 시간)

## 파인튜닝 (`train_whisper.py`)

Whisper 전체를 제주어 데이터로 이어서 학습한다 (사전학습 가중치에서 시작, 모든 파라미터 갱신).

```bash
export HF_HOME=/tmp/hf_cache                      # Vessl: /root 는 쓰기가 막힌 적이 있어 /tmp 사용
python train_whisper.py --smoke --out /tmp/runs/smoke          # 코드 동작 확인
python train_whisper.py --model openai/whisper-small  --out /tmp/runs/small  --spec-augment
python train_whisper.py --model openai/whisper-medium --out /tmp/runs/medium --spec-augment \
       --batch-size 8 --grad-accum 2 --grad-ckpt               # 24GB GPU 용
```

- 입력: train manifest 5,667개 (약 11.8h), 로그멜 스펙트로그램
- 정답: `text`(제주어 표기) 앞에 Whisper 특수 토큰(`<시작><ko><transcribe><타임스탬프없음>`)을 붙인 토큰열. `standard`(표준어)는 사용하지 않음
- 손실: 토큰 단위 cross-entropy (teacher forcing)
- 설정: 8에폭, lr 1e-5 (200스텝 워밍업 후 선형 감소), 유효 배치 16, bf16, weight decay 0.01, SpecAugment(`mask_time_prob=0.05`)
- 모델 선택: 매 에폭 val 300개 CER로 best 체크포인트 선택. test 는 학습 중 사용하지 않고, 학습 후 한 번만 평가
- 출력(`--out`): `final/`(모델+processor), `preds_{val,test}.jsonl`, `summary_{val,test}.json`(카테고리별 CER, overlong 수), `log_history.json`
- 하지 않은 것: 하이퍼파라미터 탐색, 다중 seed, 속도 증강. 잡음 증강은 3차 업데이트(아래)에서 `--aug` 로 추가했다. `--lora`(large-v3용)는 `run_all.sh` 에서 사용

### 3차 업데이트(v3): 잡음 증강 + AI Hub 016 추가 데이터

기존 최고 모델(`small_extra`) 위에서 이어서 학습했다. 자세한 데이터, 설정, 결과, 한계는 [docs/v3_training_results.md](docs/v3_training_results.md).

```bash
python data_tools/select016.py ...      # 016 라벨로 조각 계획 만들기 (오디오 없이)
python data_tools/fetch016.py run ...   # 계획에 있는 조각만 오디오에서 잘라 내기 (AIHUB_APIKEY 환경 변수 필요)
python train_whisper.py --model runs/small_extra/final --spec-augment --aug --eval-noisy \
    --extra-train train_extra train_016 --extra-test test_extra test_016 \
    --epochs 3 --lr 5e-6 --warmup-steps 100 --tokens-per-sec 12 --out /tmp/runs/small_v3
python eval_tools/eval_noisy.py --model <모델> --n 0       # 깨끗한 음성 + 잡음 4조건
python eval_tools/eval_jst.py --models <전> <후>            # 학습에 쓰지 않은 센터 자료 60개
```

| | 이전 (small_extra) | v3 |
|---|---|---|
| test 전체 CER % | 19.91 | **18.22** |
| test_extra CER % | 14.81 | **14.08** |
| 잡음 4조건 CER % (백색 SNR20 / 백색 SNR10 / 핑크 SNR10 / 브라운 SNR5) | 25.30 / 38.47 / 31.40 / 20.05 | 22.20 / 33.31 / 27.03 / 18.12 |
| 센터 자료 60개 CER % (학습에 쓰지 않음) | 22.44 | 23.28 (유의한 차이 없음) |

센터 자료에서 개선이 없는 것은 데이터셋마다 표기 규칙이 달라서(016 은 `햄/갔/랜`, 센터는 `헴/갓/렌`)로 보인다. 센터 표기에 맞추는 선택 후처리(`spelling.py`, 규칙 `lm/center_spelling_rules.json`)를 실시간 UI 에 토글로 넣었고, 위 제출 수치에는 적용하지 않았다.

## 학습한 모델로 전사하기 (`transcribe.py`)

```bash
python transcribe.py --model <final 폴더 경로> 음성1.wav 음성2.wav
```

- `final/` 폴더는 Hugging Face 형식이라 `WhisperForConditionalGeneration.from_pretrained(경로)`로 읽힌다.
- wav 가 16kHz 모노가 아니면 `ffmpeg` 로 변환한다 (ffmpeg 필요).
- GPU 가 없으면 CPU 로 돌며 느리다 (small 은 짧은 음성 한두 개는 가능).

## 실시간 받아쓰기 (선택)

```bash
python realtime_asr.py --prepare runs/small_extra/final   # 한 번만: faster-whisper(int8) 형식으로 변환
python realtime_asr.py --ui                               # 브라우저 마이크 (http://127.0.0.1:7861)
python realtime_asr.py --file demo_audio/xxx.wav          # wav 를 실시간 속도로 흘려 중간/확정 결과 확인
```

화면 위쪽의 "센터 표기로 고치기" 체크박스(기본 꺼짐, `--postprocess` 로 처음부터 켬)는 출력 글자를 제주학연구센터 표기로 바꾸는 후처리다.

에너지 VAD 로 발화를 끊고, 말하는 동안 주기적으로 지금까지의 발화를 다시 인식해 중간 결과를, 무음 0.7초 뒤 확정 결과를 낸다.
Agora 와는 서버 SDK 오디오 콜백에서 사용자별 PCM 을 `StreamingASR.feed()` 에 넣어 연결한다.
