"""학습/평가용 음성 증강: 마이크 환경(배경 잡음, 음량 변화, 방 울림, 대역 제한, 약한 찌그러짐)을 흉내 낸다.

  augment(x, rng)            학습용 무작위 증강 (x: 16kHz mono float32)
  noisy_version(x, key, k)   평가용 고정 증강 (같은 key 면 항상 같은 결과, k 번째 조건)
  NOISY_CONDITIONS           평가용 조건 이름과 (잡음 종류, SNR dB)

외부 잡음 녹음이 있으면 --noise-dir 로 폴더를 주면 합성 잡음과 섞어서 쓴다 (예: 실제 마이크로 녹음한 방 소리).
"""
import hashlib
from pathlib import Path

import numpy as np

SR = 16000


# ---------------------------------------------------------------- 합성 잡음
def white(n, rng):
    return rng.standard_normal(n).astype(np.float32)


def colored(n, rng, power):
    """파워가 1/f^power 인 잡음 (power=1 핑크, 2 브라운에 가까움: 에어컨/팬/저주파 웅웅 소리)."""
    spec = np.fft.rfft(rng.standard_normal(n))
    f = np.maximum(np.arange(len(spec)), 1).astype(np.float64)
    out = np.fft.irfft(spec / f ** (power / 2), n)
    out = out - out.mean()
    return (out / (np.std(out) + 1e-9)).astype(np.float32)


def hum(n, rng):
    """전원 험(60Hz 와 배음) + 약한 백색 잡음."""
    t = np.arange(n) / SR
    f0 = rng.choice([50.0, 60.0])
    x = sum(rng.uniform(0.2, 1.0) / k * np.sin(2 * np.pi * f0 * k * t + rng.uniform(0, 6.28)) for k in range(1, 5))
    x = x + 0.3 * white(n, rng)
    return (x / (np.std(x) + 1e-9)).astype(np.float32)


KINDS = {"white": white, "pink": lambda n, r: colored(n, r, 1.0), "brown": lambda n, r: colored(n, r, 2.0), "hum": hum}


def load_noise_files(noise_dir):
    from eval_baseline import load_wav
    return [load_wav(p) for p in sorted(Path(noise_dir).glob("*.wav"))] if noise_dir else []


def crop_noise(clips, n, rng):
    c = clips[int(rng.integers(len(clips)))]
    if len(c) < n:
        c = np.tile(c, n // len(c) + 1)
    s = int(rng.integers(0, len(c) - n + 1))
    return (c[s:s + n] / (np.std(c[s:s + n]) + 1e-9)).astype(np.float32)


# ---------------------------------------------------------------- 변형 조각
def add_noise(x, noise, snr_db):
    """x 의 (말 구간) RMS 기준으로 SNR 이 snr_db 가 되게 noise 를 더한다."""
    p = np.sqrt(np.mean(x * x)) + 1e-9
    return x + noise * (p / (10 ** (snr_db / 20)))


def reverb(x, rng):
    """지수적으로 감쇠하는 잡음 임펄스 응답으로 방 울림을 흉내 낸다 (잔향 0.1~0.5초)."""
    rt = rng.uniform(0.1, 0.5)
    n = int(rt * SR)
    ir = rng.standard_normal(n) * np.exp(-6.9 * np.arange(n) / n)
    ir[0] = 1.0
    ir = ir / np.sqrt(np.sum(ir ** 2))
    wet = np.fft.irfft(np.fft.rfft(x, len(x) + n) * np.fft.rfft(ir, len(x) + n))[:len(x)]
    mix = rng.uniform(0.3, 1.0)
    out = (1 - mix) * x + mix * wet.astype(np.float32)
    return (out * (np.sqrt(np.mean(x * x)) / (np.sqrt(np.mean(out * out)) + 1e-9))).astype(np.float32)


def _lowpass(x, fc):
    a = 1 - np.exp(-2 * np.pi * fc / SR)
    try:
        from scipy.signal import lfilter
        return lfilter([a], [1, a - 1], x).astype(np.float32)
    except ImportError:                 # scipy 가 없으면 느린 반복문
        y, s = np.empty_like(x), 0.0
        for i, v in enumerate(x):
            s += a * (v - s)
            y[i] = s
        return y


def band_limit(x, rng):
    """저가 마이크/통화처럼 저음과 고음을 깎는다 (1차 필터)."""
    hp, lp = rng.uniform(80, 300), rng.uniform(3500, 7000)
    y = _lowpass(x, lp)
    return (y - _lowpass(y, hp)).astype(np.float32)   # 저역 성분을 빼면 고역통과


def augment(x, rng, p_noise=0.8, noise_clips=None, snr=(5.0, 30.0)):
    """학습용. x: float32 16kHz mono. 항상 음량을 바꾸고, 나머지는 확률적으로 적용한다."""
    x = x.astype(np.float32)
    n = len(x)
    if rng.random() < 0.3:
        x = reverb(x, rng)
    if rng.random() < 0.15:
        x = band_limit(x, rng)
    if rng.random() < p_noise:
        if noise_clips and rng.random() < 0.5:
            noise = crop_noise(noise_clips, n, rng)
        else:
            noise = KINDS[rng.choice(list(KINDS))](n, rng)
        x = add_noise(x, noise, rng.uniform(*snr))
    x = x * 10 ** (rng.uniform(-20, 6) / 20)                    # 음량 -20~+6dB
    if rng.random() < 0.1:
        x = np.clip(x * rng.uniform(2.0, 6.0), -1, 1) / 2       # 입력이 너무 커서 찌그러진 소리
    return np.clip(x, -1.0, 1.0).astype(np.float32)


# ---------------------------------------------------------------- 평가용 고정 증강
NOISY_CONDITIONS = [("약한 백색잡음 SNR20", "white", 20.0), ("백색잡음 SNR10", "white", 10.0), ("저주파(핑크) SNR10", "pink", 10.0),
                    ("저주파(브라운) SNR5", "brown", 5.0)]


def noisy_version(x, key, k):
    """key(발화 id) 와 조건 번호 k 로 항상 같은 잡음 버전을 만든다. 모델 전/후를 같은 소리로 비교하기 위함."""
    seed = int(hashlib.md5(f"{key}|{k}".encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)
    _, kind, snr = NOISY_CONDITIONS[k]
    return np.clip(add_noise(x.astype(np.float32), KINDS[kind](len(x), rng), snr), -1, 1).astype(np.float32)
