"""파인튜닝한 Whisper 로 제주어 실시간 받아쓰기 (마이크 / 파일 흉내 / 웹 UI).

  python realtime_asr.py --prepare runs/small_extra/final      # 한 번만: faster-whisper(CTranslate2 int8) 형식으로 변환 -> final_ct2_int8
  python realtime_asr.py --ui                                  # 브라우저 마이크로 실시간 받아쓰기 (Gradio)
  python realtime_asr.py --file demo_audio/xxx.wav             # wav 를 실시간 속도로 흘려 보내며 중간/확정 결과 출력
  python realtime_asr.py --file xxx.wav --fast                 # 같은 일을 기다리지 않고 빠르게 (지연 측정용)
  python realtime_asr.py --mic                                 # 서버 PC 마이크 (pip install sounddevice)

동작 (Whisper 는 스트리밍 모델이 아니므로 청킹으로 흉내 낸다)
  1) 들어오는 16kHz 음성을 100ms 단위로 받아 에너지 기반 VAD 로 말/무음을 구분한다.
  2) 말하는 동안 --interval 초(기본 1.0)마다 지금까지의 발화 전체를 다시 인식해 '중간 결과'를 낸다.
  3) 무음이 --silence 초(기본 0.7) 이어지거나 발화가 --max-utt 초(기본 25)에 닿으면 '확정'하고 버퍼를 비운다.
Agora 와 붙이려면 Agora Server Gateway SDK 의 오디오 콜백(on_playback_audio_frame_before_mixing)에서
사용자별 PCM 을 StreamingASR.feed() 에 넣으면 된다 (feed 는 16kHz mono float32 를 기대하며, 사용자마다 인스턴스를 따로 둔다).
"""
import argparse
import queue
import sys
import threading
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SR = 16000
DEFAULT_CT2 = HERE / "runs" / "small_extra" / "final_ct2_int8"
FRAME = 1600  # 100ms


# ---------------------------------------------------------------- 모델 변환 / 인식 백엔드
def prepare(model_dir, out=None):
    """HF 체크포인트(풀 파인튜닝) -> faster-whisper 형식. CPU 에서 HF 보다 몇 배 빠르다."""
    import shutil
    from transformers import WhisperForConditionalGeneration as W, WhisperTokenizerFast
    orig = W.from_pretrained.__func__

    def fp(cls, *a, **k):  # 설치된 ctranslate2 변환기가 넘기는 dtype 인자를 transformers 4.46 이 모름
        if "dtype" in k:
            k["torch_dtype"] = k.pop("dtype")
        return orig(cls, *a, **k)
    W.from_pretrained = classmethod(fp)
    import ctranslate2.converters as c
    model_dir = Path(model_dir)
    out = Path(out) if out else model_dir.parent / (model_dir.name + "_ct2_int8")
    c.TransformersConverter(str(model_dir)).convert(str(out), quantization="int8", force=True)
    WhisperTokenizerFast.from_pretrained(str(model_dir)).backend_tokenizer.save(str(out / "tokenizer.json"))
    shutil.copy(model_dir / "preprocessor_config.json", out / "preprocessor_config.json")
    print("변환 완료:", out)
    return out


class FasterBackend:
    def __init__(self, path, threads=8):
        from faster_whisper import WhisperModel
        import ctranslate2
        gpu = ctranslate2.get_cuda_device_count() > 0   # GPU 가 있으면 자동으로 사용 (Colab 등)
        self.m = WhisperModel(str(path), device="cuda" if gpu else "cpu", compute_type="float16" if gpu else "int8", cpu_threads=threads)
        self.name = f"faster-whisper {'GPU float16' if gpu else 'CPU int8'} ({Path(path).parent.name})"

    def __call__(self, audio):
        segs, _ = self.m.transcribe(
            audio, language="ko", task="transcribe", beam_size=1, temperature=0.0, without_timestamps=True,
            condition_on_previous_text=False, vad_filter=False, no_speech_threshold=None,
            max_new_tokens=min(440, int(len(audio) / SR * 12) + 30))
        # 한글 한 글자가 바이트 토큰 여러 개일 수 있어, 생성이 글자 중간에서 끊기면 깨진 글자(U+FFFD)가 남는다 -> 제거
        return " ".join(s.text.strip() for s in segs).replace("�", "").strip()


class HFBackend:
    """app.py 의 Transcriber (LoRA large 등 변환이 안 되는 모델용, GPU 권장)."""
    def __init__(self, model_dir):
        sys.path.insert(0, str(HERE))
        from app import Transcriber
        self.t = Transcriber(model_dir)
        self.name = f"transformers ({model_dir})"

    def __call__(self, audio):
        return self.t(audio)


def load_backend(model, threads=8):
    p = Path(model) if model else DEFAULT_CT2
    if (p / "model.bin").exists():
        return FasterBackend(p, threads)
    return HFBackend(p)


# ---------------------------------------------------------------- 스트리밍 엔진
class StreamingASR:
    """feed(float32 16kHz mono) -> [(종류, 텍스트, 정보)] 목록. 종류는 'partial' 또는 'final'.

    인식은 별도 스레드에서 돌아 feed() 는 막히지 않는다 (CPU 에서 추론이 1~3초 걸려도 오디오 수신이 밀리지 않음).
    추론이 아직 끝나지 않았으면 '중간 결과' 요청은 버리고, '확정' 요청은 순서대로 대기시킨다. 결과는 이후 feed()/poll() 로 나온다.
    sync=True 면 스레드 없이 그 자리에서 인식한다 (테스트용).
    """

    def __init__(self, backend, interval=1.0, silence=0.7, max_utt=25.0, min_speech=0.3, thresh=None, sync=False):
        self.sync, self.jobs, self.results, self.busy = sync, queue.Queue(), queue.Queue(), False
        if not sync:
            threading.Thread(target=self._worker, daemon=True).start()
        self.b, self.interval, self.silence, self.max_utt, self.min_speech = backend, interval, silence, max_utt, min_speech
        self.fixed_thresh = thresh
        self.noise = 0.003            # 배경 소음 RMS 추정 (무음 구간에서 천천히 갱신)
        self.pending = np.zeros(0, np.float32)
        self.reset()

    def reset(self):
        self.utt = []                 # 현재 발화의 프레임들 (앞쪽 약간의 무음 포함)
        self.preroll = []             # 발화 시작 직전 프레임 (첫 음절 잘림 방지)
        self.in_speech = False
        self.sil_run = 0.0
        self.speech_len = 0.0
        self.since_partial = 0.0

    def _is_speech(self, fr):
        rms = float(np.sqrt(np.mean(fr * fr)) + 1e-9)
        th = self.fixed_thresh if self.fixed_thresh else max(self.noise * 3.0, 0.008)
        speech = rms > th
        if not speech:
            self.noise = 0.95 * self.noise + 0.05 * rms
        return speech

    def _worker(self):
        while True:
            kind, audio, dur = self.jobs.get()
            self.busy = True
            t0 = time.time()
            try:
                text = self.b(audio)
            except Exception as e:  # 한 번 실패해도 스트림은 계속
                text = f"(인식 오류: {e})"
            self.results.put((kind, text, {"sec": dur, "lat": time.time() - t0}))
            self.busy = False

    def _submit(self, kind, audio, dur):
        if self.sync:
            t0 = time.time()
            return [(kind, self.b(audio), {"sec": dur, "lat": time.time() - t0})]
        if kind == "partial" and (self.busy or not self.jobs.empty()):
            return []
        self.jobs.put((kind, audio, dur))
        return []

    def poll(self):
        out = []
        while not self.results.empty():
            out.append(self.results.get())
        return out

    def drain(self, timeout=30.0):
        """남은 확정 결과가 모두 나올 때까지 기다린다."""
        out, t0 = [], time.time()
        while time.time() - t0 < timeout and (self.busy or not self.jobs.empty() or not self.results.empty()):
            out += self.poll()
            time.sleep(0.05)
        return out + self.poll()

    def feed(self, x):
        out = self.poll()
        self.pending = np.concatenate([self.pending, np.asarray(x, np.float32)])
        while len(self.pending) >= FRAME:
            fr, self.pending = self.pending[:FRAME], self.pending[FRAME:]
            out += self._frame(fr)
        return out

    def _frame(self, fr):
        dt, out = FRAME / SR, []
        sp = self._is_speech(fr)
        if not self.in_speech:
            self.preroll = (self.preroll + [fr])[-5:]
            if sp:
                self.in_speech, self.utt = True, list(self.preroll)
                self.sil_run, self.speech_len, self.since_partial = 0.0, dt, 0.0
            return out
        self.utt.append(fr)
        if sp:
            self.sil_run, self.speech_len = 0.0, self.speech_len + dt
        else:
            self.sil_run += dt
        self.since_partial += dt
        dur = len(self.utt) * dt
        if self.sil_run >= self.silence or dur >= self.max_utt:
            out += self._finalize()
        elif self.since_partial >= self.interval and self.speech_len >= self.min_speech:
            self.since_partial = 0.0
            out += self._submit("partial", np.concatenate(self.utt), dur)
        return out

    def _finalize(self):
        out, dur = [], len(self.utt) * FRAME / SR
        if self.speech_len >= self.min_speech:
            out += self._submit("final", np.concatenate(self.utt), dur)
        self.reset()
        return out

    def flush(self):
        return self._finalize() if self.in_speech else []


# ---------------------------------------------------------------- 입출력
class StreamResampler:
    """청크 단위로 들어오는 임의 샘플레이트(브라우저 마이크는 보통 48kHz) 음성을 16kHz mono 로 바꾼다.
    청크마다 따로 리샘플하면 경계에서 끊김/위상 어긋남이 생기므로, 필터 꼬리와 보간 위치를 청크 사이에 이어서 쓴다."""
    HALF = 60

    def __init__(self, sr):
        self.sr, self.step = sr, sr / SR
        self.buf, self.pos, self.h = np.zeros(self.HALF, np.float32), float(self.HALF), None
        if sr > SR:  # 앨리어싱 방지 저역통과 (Kaiser 윈도 sinc)
            fc = 0.45 * SR / sr
            n = np.arange(-self.HALF, self.HALF + 1)
            h = np.sinc(2 * fc * n) * 2 * fc * np.kaiser(len(n), 8.0)
            self.h = (h / h.sum()).astype(np.float32)

    def __call__(self, data):
        x = np.asarray(data)
        if x.dtype.kind in "iu":
            x = x.astype(np.float32) / float(np.iinfo(x.dtype).max + 1)
        x = x.astype(np.float32)
        if x.ndim == 2:
            x = x.mean(axis=1)
        if self.sr == SR:
            return x
        self.buf = np.concatenate([self.buf, x])
        filt = np.convolve(self.buf, self.h, mode="valid") if self.h is not None else self.buf[self.HALF:-self.HALF]
        if len(filt) < 2:
            return np.zeros(0, np.float32)
        last = len(filt) - 2
        n = int((last - (self.pos - self.HALF)) // self.step) + 1
        if n <= 0:
            return np.zeros(0, np.float32)
        ps = self.pos + np.arange(n) * self.step
        out = np.interp(ps - self.HALF, np.arange(len(filt)), filt).astype(np.float32)
        newpos = self.pos + n * self.step
        drop = max(0, int(newpos) - self.HALF)
        self.buf, self.pos = self.buf[drop:], newpos - drop
        return out


def read_wav16k(path):
    import wave
    sys.path.insert(0, str(HERE))
    from app import to_16k_mono
    with wave.open(str(path), "rb") as w:
        sr, ch, sw = w.getframerate(), w.getnchannels(), w.getsampwidth()
        raw = w.readframes(w.getnframes())
    x = np.frombuffer(raw, {1: np.uint8, 2: np.int16, 4: np.int32}[sw])
    if ch > 1:
        x = x.reshape(-1, ch)
    return to_16k_mono(sr, x)


def run_file(args, backend):
    x = read_wav16k(args.file)
    asr = StreamingASR(backend, args.interval, args.silence, args.max_utt)
    print(f"[{backend.name}] {args.file} ({len(x)/SR:.1f}초) {'빠르게' if args.fast else '실시간 속도로'} 흘려 보냄\n")
    t_start, lats, last = time.time(), [], ""
    for i in range(0, len(x), FRAME * 2):
        if not args.fast:
            time.sleep(max(0, (i + FRAME * 2) / SR - (time.time() - t_start)))
        for kind, text, info in asr.feed(x[i:i + FRAME * 2]):
            lats.append(info["lat"])
            tag = "확정" if kind == "final" else "중간"
            print(f"  [{i/SR:5.1f}s {tag}] {text}   (추론 {info['lat']:.2f}초 / 발화 {info['sec']:.1f}초)")
            last = text if kind == "final" else last
    tail = asr.feed(np.zeros(int(args.silence * SR) + FRAME, np.float32)) + asr.flush()
    for kind, text, info in tail + asr.drain():
        lats.append(info["lat"])
        print(f"  [끝 {'확정' if kind == 'final' else '중간'}] {text}   (추론 {info['lat']:.2f}초 / 발화 {info['sec']:.1f}초)")
    if lats:
        print(f"\n추론 호출 {len(lats)}번, 평균 {np.mean(lats):.2f}초, 최대 {max(lats):.2f}초 (음성 100ms 마다 처리, 총 {time.time()-t_start:.1f}초)")


def run_mic(args, backend):
    import sounddevice as sd
    asr = StreamingASR(backend, args.interval, args.silence, args.max_utt)
    print(f"[{backend.name}] 마이크 받아쓰기 시작 (Ctrl+C 로 종료)")
    done = []

    def cb(indata, frames, t, status):
        for kind, text, info in asr.feed(indata[:, 0].copy()):
            print(("\r" if kind == "partial" else "\r") + f"{'확정' if kind=='final' else '중간'}: {text}".ljust(80), end="\n" if kind == "final" else "", flush=True)
    with sd.InputStream(samplerate=SR, channels=1, dtype="float32", blocksize=FRAME, callback=cb):
        try:
            while True:
                time.sleep(0.2)
        except KeyboardInterrupt:
            pass


def run_ui(args, backend):
    import gradio as gr
    sys.path.insert(0, str(HERE))
    from app import to_16k_mono
    import wave

    def save_debug(rec):
        """엔진이 실제로 받은 16kHz 음성을 mic_debug.wav 로 저장한다 (소리가 어떻게 들어갔는지 직접 들어 보기 위함)."""
        if rec:
            with wave.open(str(HERE / "mic_debug.wav"), "wb") as w:
                w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
                w.writeframes((np.clip(np.concatenate(rec), -1, 1) * 32767).astype(np.int16).tobytes())

    import spelling

    def pp(text, on):
        """센터 표기 후처리 (화면에 보이는 글자만 바꾼다; 엔진 내부 결과는 그대로)."""
        return spelling.apply(text) if on else text

    def on_chunk(chunk, state, post=True):
        if chunk is None:
            return state.get("text", ""), "", state
        if state.get("asr") is None:
            state["asr"] = StreamingASR(backend, args.interval, args.silence, args.max_utt)
            state["done"], state["partial"], state["text"], state["lat"], state["rec"] = [], "", "", "", []
        sr, data = chunk
        if state.get("rs") is None or state["rs"].sr != sr:
            state["rs"] = StreamResampler(sr)
        pcm = state["rs"](data)
        state["rec"].append(pcm)
        for kind, text, info in state["asr"].feed(pcm):
            state["lat"] = f"마지막 추론 {info['lat']:.2f}초 (발화 {info['sec']:.1f}초)"
            if kind == "final":
                if text:
                    state["done"].append(text)
                state["partial"] = ""
                save_debug(state["rec"])
            else:
                state["partial"] = text
        shown = state["done"] + ([f"… {state['partial']}"] if state["partial"] else [])
        state["text"] = pp("\n".join(shown), post)
        return state["text"], state["lat"], state

    import json as _json
    pdir = HERE / "demo_audio" / "presets"
    presets = _json.load(open(pdir / "presets.json", encoding="utf-8")) if (pdir / "presets.json").exists() else []
    labels = [f"{i+1}. [{'대화' if m['category']=='answer' else '낭독'} {m['duration']:.0f}초] {m['text'][:20]}…" for i, m in enumerate(presets)]

    def play_preset(label, realtime, post=True):
        """프리셋 wav 를 마이크처럼 0.2초씩 흘려 보내며 중간/확정 결과를 계속 갱신한다."""
        if not label:
            yield "", "", "", None
            return
        m = presets[labels.index(label)]
        x = read_wav16k(pdir / m["file"])
        asr = StreamingASR(backend, args.interval, args.silence, args.max_utt)
        done, partial, lat, t0 = [], "", "", time.time()
        gold = f"정답(제주어): {m['text']}" + "\n" + f"표준어: {m['standard']}"
        step = FRAME * 2

        def show():
            return pp("\n".join(done + ([f"… {partial}"] if partial else [])), post), lat, gold, str(pdir / m["file"])

        def apply(evs):
            nonlocal partial, lat
            for kind, text, info in evs:
                lat = f"마지막 추론 {info['lat']:.2f}초 (발화 {info['sec']:.1f}초)"
                if kind == "final":
                    done.append(text)
                    partial = ""
                else:
                    partial = text
        for i in range(0, len(x), step):
            if realtime:
                time.sleep(max(0, (i + step) / SR - (time.time() - t0)))
            apply(asr.feed(x[i:i + step]))
            yield show()
        apply(asr.feed(np.zeros(int(args.silence * SR) + FRAME, np.float32)) + asr.flush() + asr.drain())
        yield show()

    with gr.Blocks(title="제주어 실시간 받아쓰기") as demo:
        gr.Markdown(f"## 제주어 실시간 받아쓰기\n\n모델: `{backend.name}`. 말하는 동안 중간 결과가, 말을 멈추면 확정 결과가 나옵니다.")
        post = gr.Checkbox(args.postprocess, label="센터 표기로 고치기 (후처리: 랜→렌, 햄→헴, 갔→갓 …; 제주학연구센터 표기 기준. 꺼 두면 모델 출력 그대로)")
        with gr.Tab("마이크"):
            mic = gr.Audio(sources=["microphone"], streaming=True, type="numpy", label="마이크")
            out = gr.Textbox(label="받아쓴 제주어", lines=10)
            lat = gr.Textbox(label="지연", interactive=False)
            state = gr.State({})
            mic.stream(on_chunk, [mic, state, post], [out, lat, state], stream_every=0.5, time_limit=600)
            mic.start_recording(lambda: {}, None, state)
        with gr.Tab("녹음 후 인식"):
            gr.Markdown("마이크로 녹음한 뒤 한 번에 인식합니다 (스트리밍 없음). 실시간 탭과 결과를 비교해 보세요.")
            rec_in = gr.Audio(sources=["microphone", "upload"], type="numpy", label="녹음 또는 파일")
            rec_out = gr.Textbox(label="받아쓴 제주어", lines=4)

            def once(a, post=True):
                if a is None:
                    return ""
                x = StreamResampler(a[0])(a[1])
                return pp(" ".join(backend(c) for c in __import__("app").split_chunks(x)), post)
            rec_in.change(once, [rec_in, post], rec_out)
        with gr.Tab("프리셋 음성"):
            gr.Markdown("학습에 쓰지 않은 test 세트의 음성입니다. 마이크처럼 흘려 보내며 받아씁니다.")
            dd = gr.Dropdown(labels, label="음성 선택", value=labels[0] if labels else None)
            rt = gr.Checkbox(True, label="실시간 속도로 재생 (끄면 최대한 빠르게)")
            go = gr.Button("받아쓰기 시작", variant="primary")
            o2 = gr.Textbox(label="받아쓴 제주어", lines=6)
            l2 = gr.Textbox(label="지연", interactive=False)
            g2 = gr.Textbox(label="정답 (사람이 적은 표기)", lines=3)
            au = gr.Audio(label="원본 음성", type="filepath", interactive=False)
            go.click(play_preset, [dd, rt, post], [o2, l2, g2, au])
    demo.launch(server_port=args.port, share=args.share)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prepare", metavar="HF_MODEL_DIR", help="HF 체크포인트를 faster-whisper 형식으로 변환하고 종료")
    ap.add_argument("--model", default=None, help="변환된 폴더(model.bin 포함) 또는 HF 체크포인트. 기본 runs/small_extra/final_ct2_int8")
    ap.add_argument("--file", type=Path)
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--mic", action="store_true")
    ap.add_argument("--ui", action="store_true")
    ap.add_argument("--port", type=int, default=7861)
    ap.add_argument("--share", action="store_true")
    ap.add_argument("--postprocess", action="store_true", help="UI 에서 센터 표기 후처리를 처음부터 켜 둔다 (기본은 꺼짐; 화면의 체크박스로 켜고 끌 수 있음)")
    ap.add_argument("--interval", type=float, default=1.0)
    ap.add_argument("--silence", type=float, default=0.7)
    ap.add_argument("--max-utt", type=float, default=25.0)
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if args.prepare:
        prepare(args.prepare)
        return
    if not (args.file or args.mic or args.ui):
        ap.error("--file / --mic / --ui 중 하나를 지정하세요")
    backend = load_backend(args.model, args.threads)
    (run_file if args.file else run_mic if args.mic else run_ui)(args, backend)


if __name__ == "__main__":
    main()
