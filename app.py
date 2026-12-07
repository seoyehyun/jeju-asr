"""제주어 음성 -> 제주어 받아쓰기 -> 표준어 번역 웹 데모 (Gradio).

  pip install gradio anthropic            # requirements.txt 의 나머지(transformers, peft 등)는 이미 설치되어 있다고 가정
  export ANTHROPIC_API_KEY=...            # 표준어 번역에 필요 (없으면 받아쓰기만 동작)
  python app.py                           # 기본 모델: runs/medium_extra/final
  python app.py --model runs/small_extra/final          # CPU 에서 빠르게
  python app.py --model runs/large_extra/final          # LoRA 어댑터 (기반 large-v3 를 받아 합쳐서 사용, GPU 권장)
  python app.py --cli 음성.wav                           # 웹 없이 한 파일만 처리

파이프라인
  1) 파인튜닝한 Whisper 가 음성을 제주어 표기로 받아적는다. 학습한 조각이 28초 이하라 긴 음성은 28초 이하로 나눠 인식한다.
  2) LLM 이 받아쓴 제주어를 표준어로 번역한다 (고정 few-shot 12개, translate_prep.py 의 지시문과 같은 규칙).
     기본은 Claude (환경 변수 TRANSLATE_MODEL, 기본 claude-opus-5-5).
     GPT 를 쓰려면: pip install openai; export TRANSLATE_PROVIDER=openai OPENAI_API_KEY=... [OPENAI_TRANSLATE_MODEL=...]
받아쓴 텍스트는 사람이 고친 뒤 다시 번역할 수 있다.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SR = 16000
MAX_CHUNK_S = 28.0          # 학습한 조각의 최대 길이
SEARCH_S = 8.0              # 28초 근처에서 무음(에너지 최소) 지점을 찾는 범위
TOKENS_PER_SEC = 8          # 반복 환각 억제용 생성 길이 제한 (초당 토큰 수 상한)

FEWSHOT = [
    ("군벗으로 횟국 하영 헹 먹어 젯도 헹 먹고", "군부로 횟국 많이 해서 먹어 젓갈도 해서 먹고"),
    ("우리 똘은 아직 분시 몰른 아기우다", "우리 딸은 아직 세상 물정 모르는 아이입니다"),
    ("골레기 둘리가 매날 정 부텅 뎅기멍 고치 놀곡 싸웁곡 헙니다", "쌍둥이 둘이 맨날 저렇게 붙어 다니면서 같이 놀고 싸우고 합니다"),
    ("그 아방에 그 아덜 그 어멍에 그 똘인게게", "그 아버지에 그 아들 그 어머니에 그 딸이네"),
    ("삼춘 우리 집읫 일 소도리 헹 다니지 맙서", "삼촌 우리 집의 일 소문 하고 다니지 마십시오"),
    ("나록그루에 도난 나록은", "벼 그루터기에 돋아난 벼는"),
    ("낫으난 거씬 목욕 헤 불라", "나으니 얼른 목욕 해 버려라"),
    ("우리 아덜은 거짓갈을 몰른", "우리 아들은 거짓말을 모르는"),
    ("집 앞이 솟 메는 건 집의 아픈 사름이나 굿을 허나 다 이유가 싯주게", "집 앞에 새끼를 매는 건 집에 아픈 사람이나 굿을 하나 다 이유가 있지"),
    ("느네 어멍 용심나지 안헤샤 네가 어멍 달래 드리라", "너희 어머니 화나지 않았니 네가 어머니 달래 드려라"),
    ("저디 콕박세기에 물 호꼼 거령 오라", "저기 쪽박에 물 조금 떠 와라"),
    ("경헌디 무사 영 추우냐 얼엉 죽으켜", "그런데 왜 이렇게 춥냐 얼어 죽겠다"),
]

SYSTEM_PROMPT = (
    "입력은 제주어 발화를 음성인식으로 한글로 받아 적은 텍스트다. 표기가 일정하지 않고 오인식이 섞여 있을 수 있다.\n"
    "이를 자연스러운 표준 한국어 구어체로 번역해라.\n\n"
    "규칙\n"
    "- 제주어 어휘와 어미를 표준어로 바꾼다 (예: 겅허난 -> 그러니까, -헨 -> -해서, 하영 -> 많이).\n"
    "- 의미를 추가하거나 설명을 덧붙이지 않는다. 입력에 없는 내용은 만들지 않는다.\n"
    "- 입력이 깨져 있어도 입력에 있는 글자만 근거로 가장 그럴듯한 표준어로 옮기되, 억지로 문장을 꾸며내지 않는다.\n"
    "- 구두점은 쓰지 않아도 된다. 출력은 번역문만 쓴다.\n\n"
    "예시\n" + "\n".join(f"- {j}  ->  {s}" for j, s in FEWSHOT)
)


# ---------------------------------------------------------------- 오디오
def to_16k_mono(sr, data):
    """gradio 의 (샘플레이트, 배열) 을 16kHz 모노 float32 로 바꾼다. scipy 없이 저역통과 후 보간."""
    x = np.asarray(data)
    if x.dtype.kind in "iu":
        x = x.astype(np.float32) / float(np.iinfo(x.dtype).max + 1)
    else:
        x = x.astype(np.float32)
    if x.ndim == 2:
        x = x.mean(axis=1)
    if sr != SR:
        if sr > SR:  # 앨리어싱 방지용 FIR 저역통과 (Kaiser 윈도 sinc)
            fc = 0.45 * SR / sr
            n = np.arange(-60, 61)
            h = np.sinc(2 * fc * n) * 2 * fc * np.kaiser(len(n), 8.0)
            x = np.convolve(x, h / h.sum(), mode="same")
        t_new = np.arange(0, len(x) / sr, 1.0 / SR)
        x = np.interp(t_new, np.arange(len(x)) / sr, x).astype(np.float32)
    return x


def split_chunks(x):
    """28초를 넘는 음성을 28초 이하 조각으로 나눈다. 가능하면 조각 끝 근처의 가장 조용한 지점에서 자른다."""
    max_n, search_n, frame = int(MAX_CHUNK_S * SR), int(SEARCH_S * SR), int(0.05 * SR)
    chunks, start = [], 0
    while len(x) - start > max_n:
        lo, hi = start + max_n - search_n, start + max_n
        seg = np.abs(x[lo:hi])
        energies = [seg[i:i + frame].mean() for i in range(0, len(seg) - frame, frame // 2)]
        cut = lo + int(np.argmin(energies)) * (frame // 2) + frame // 2
        chunks.append(x[start:cut])
        start = cut
    chunks.append(x[start:])
    return [c for c in chunks if len(c) > int(0.3 * SR)]


# ---------------------------------------------------------------- 받아쓰기
class Transcriber:
    def __init__(self, model_dir):
        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        # 폴더가 있으면 로컬 경로, 아니면 Hugging Face 모델 이름(openai/whisper-small 등)으로 그대로 쓴다
        model_dir = Path(model_dir) if Path(str(model_dir)).exists() else str(model_dir)
        self.processor = WhisperProcessor.from_pretrained(model_dir, language="korean", task="transcribe")
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        adapter_cfg = Path(model_dir) / "adapter_config.json" if isinstance(model_dir, Path) else None
        if adapter_cfg is not None and adapter_cfg.exists():  # LoRA 어댑터: 기반 모델 + 어댑터를 합쳐 추론 속도를 높인다
            from peft import PeftModel
            base = json.load(open(adapter_cfg, encoding="utf-8"))["base_model_name_or_path"]
            print(f"LoRA 어댑터: 기반 모델 {base} + {model_dir}", flush=True)
            model = WhisperForConditionalGeneration.from_pretrained(base, torch_dtype=dtype)
            model = PeftModel.from_pretrained(model, str(model_dir)).merge_and_unload()
        else:
            model = WhisperForConditionalGeneration.from_pretrained(model_dir, torch_dtype=dtype)
        model.generation_config.forced_decoder_ids = None
        model.config.forced_decoder_ids = None
        self.model = model.to(self.device).eval()
        print(f"받아쓰기 모델: {model_dir} ({self.device})", flush=True)

    def __call__(self, audio16k):
        """16kHz 모노 float32 -> 제주어 텍스트 (긴 음성은 조각별로 인식해 이어 붙임)."""
        chunks = split_chunks(audio16k)
        if not chunks:
            return ""
        # 조각을 한 번에 하나씩 처리한다 (여러 조각을 한 배치로 묶으면 CPU 메모리 사용량이 커져 메모리가 모자라면 오류가 난다)
        texts = []
        for c in chunks:
            feats = self.processor.feature_extractor(c, sampling_rate=SR, return_tensors="pt").input_features
            feats = feats.to(self.device, dtype=self.model.dtype)
            max_new = min(440, int(len(c) / SR * TOKENS_PER_SEC) + 20)
            with self.torch.inference_mode():
                ids = self.model.generate(input_features=feats, language="ko", task="transcribe", max_new_tokens=max_new)
            texts.append(self.processor.batch_decode(ids, skip_special_tokens=True)[0].strip())
        return " ".join(t for t in texts if t).strip()


# ---------------------------------------------------------------- 번역
def translate(text):
    """제주어 텍스트 -> 표준어. 환경 변수 TRANSLATE_PROVIDER 가 openai 면 GPT, 아니면 Claude. 실패하면 사유를 문자열로 돌려준다."""
    text = (text or "").strip()
    if not text:
        return ""
    if os.environ.get("NO_TRANSLATE"):
        return "(번역 꺼짐: NO_TRANSLATE)"
    if os.environ.get("TRANSLATE_PROVIDER", "anthropic").lower() == "openai":
        return _translate_openai(text)
    return _translate_claude(text)


def _translate_openai(text):
    """OpenAI Chat Completions 로 번역. OPENAI_API_KEY 필요, 모델은 OPENAI_TRANSLATE_MODEL (기본 gpt-4o-mini)."""
    import openai

    model = os.environ.get("OPENAI_TRANSLATE_MODEL", "gpt-4o-mini")
    try:
        r = openai.OpenAI().chat.completions.create(
            model=model,
            messages=[{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": text}],
        )
    except openai.AuthenticationError:
        return "(번역 불가: OPENAI_API_KEY 가 없거나 올바르지 않습니다. 받아쓰기 결과만 표시합니다.)"
    except openai.APIConnectionError:
        return "(번역 불가: 네트워크 연결 오류)"
    except openai.APIStatusError as e:
        return f"(번역 오류 {e.status_code}: {e.message})"
    except openai.OpenAIError as e:  # 키가 아예 없을 때 등
        return f"(번역 불가: {e})"
    return (r.choices[0].message.content or "").strip()


def _translate_claude(text):
    import anthropic

    client = anthropic.Anthropic()
    model = os.environ.get("TRANSLATE_MODEL", "claude-opus-5-5")
    try:
        r = client.beta.messages.create(
            model=model,
            max_tokens=2048,
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",          # 안전 분류기가 거절하면 서버가 대체 모델로 다시 시도
            output_config={"effort": "low"},   # 짧은 번역이라 추론을 얕게
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": text}],
        )
    except (anthropic.AuthenticationError, TypeError):  # TypeError: 인증 정보가 아예 없을 때 SDK 가 내는 오류
        return "(번역 불가: ANTHROPIC_API_KEY 가 없거나 올바르지 않습니다. 받아쓰기 결과만 표시합니다.)"
    except anthropic.APIConnectionError:
        return "(번역 불가: 네트워크 연결 오류)"
    except anthropic.APIStatusError as e:
        return f"(번역 오류 {e.status_code}: {e.message})"
    if r.stop_reason == "refusal":
        return "(번역 거절됨)"
    return "".join(b.text for b in r.content if b.type == "text").strip()


# ---------------------------------------------------------------- 실행
def translation_enabled():
    """번역은 API 키가 있고 NO_TRANSLATE 가 꺼져 있을 때만 쓴다 (키가 없으면 받아쓰기만 보여 주는 화면)."""
    if os.environ.get("NO_TRANSLATE"):
        return False
    return bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN") or os.environ.get("OPENAI_API_KEY"))


def build_ui(transcriber, examples):
    import gradio as gr

    use_tr = translation_enabled()

    def run_asr(audio):
        if audio is None:
            return ("", "") if use_tr else ""
        sr, data = audio
        try:
            jeju = transcriber(to_16k_mono(sr, data))
        except Exception as e:  # 화면의 'Error' 대신 원인을 보여 준다 (자세한 내용은 터미널에도 출력)
            import traceback
            traceback.print_exc()
            msg = f"(받아쓰기 오류: {type(e).__name__}: {e})"
            return ("", "") if use_tr else msg
        return (jeju, translate(jeju)) if use_tr else jeju

    with gr.Blocks(title="제주어 음성 인식") as demo:
        if use_tr:
            gr.Markdown("## 제주어 음성 → 제주어 받아쓰기 → 표준어 번역\n"
                        "마이크로 녹음하거나 파일을 올리세요. 받아쓰기는 파인튜닝한 Whisper, 번역은 LLM 입니다. "
                        "받아쓰기 결과는 직접 고친 뒤 다시 번역할 수 있습니다.")
        else:
            gr.Markdown("## 제주어 음성 → 제주어 받아쓰기\n"
                        "마이크로 녹음하거나 파일을 올리세요. 파인튜닝한 Whisper 가 제주어 표기로 받아씁니다.")
        audio = gr.Audio(sources=["microphone", "upload"], type="numpy", label="제주어 음성")
        btn = gr.Button("받아쓰기 + 번역" if use_tr else "받아쓰기", variant="primary")
        jeju_box = gr.Textbox(label="제주어 받아쓰기", lines=3, interactive=use_tr)
        if use_tr:
            std_box = gr.Textbox(label="표준어 번역", lines=3)
            btn2 = gr.Button("받아쓴 텍스트로 다시 번역")
            btn.click(run_asr, audio, [jeju_box, std_box])
            btn2.click(translate, jeju_box, std_box)
        else:
            btn.click(run_asr, audio, jeju_box)
        if examples:
            gr.Examples(examples=[[str(p)] for p in examples], inputs=audio, label="예시 음성 (test 세트)")
    return demo


def pick_examples(n=4):
    for d in (HERE / "demo_audio", HERE / "data" / "audio" / "test"):
        if d.exists() and list(d.glob("*.wav")):
            return sorted(d.glob("*.wav"))[:n]
    return []


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=str(HERE / "runs" / "medium_extra" / "final"))
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--share", action="store_true", help="임시 공개 링크 생성")
    ap.add_argument("--cli", type=Path, default=None, help="웹 없이 이 wav 한 파일만 처리")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    transcriber = Transcriber(args.model)
    if args.cli:
        import wave
        with wave.open(str(args.cli)) as w:
            sr = w.getframerate()
            data = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
            if w.getnchannels() > 1:
                data = data.reshape(-1, w.getnchannels())
        jeju = transcriber(to_16k_mono(sr, data))
        print("제주어:", jeju)
        if translation_enabled():
            print("표준어:", translate(jeju))
        return
    build_ui(transcriber, pick_examples()).launch(server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
