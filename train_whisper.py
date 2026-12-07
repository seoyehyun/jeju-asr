"""Whisper를 제주어 데이터로 파인튜닝 (GPU 환경에서 실행).

  # smoke test (몇 분): 코드가 끝까지 도는지만 확인
  python train_whisper.py --smoke
  # small 전체 파인튜닝
  python train_whisper.py --model openai/whisper-small --out /tmp/runs/small
  # large-v3 LoRA (peft 필요, 아직 한 번도 돌려보지 않음)
  python train_whisper.py --model openai/whisper-large-v3 --lora --out /tmp/runs/large_lora

주의 (Vessl Workspace): /root 는 쓰기가 막힌 적이 있으므로 --out 과 HF_HOME 은 /tmp 아래에 둘 것.
  export HF_HOME=/tmp/hf_cache
학습이 끝나면 val 로 고른 best 체크포인트를 test 에서 한 번 평가해 results 를 <out>/ 에 저장한다.
CER 은 공백 제거 문자 단위 (eval_baseline.py 와 동일한 정의).
"""
import argparse
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from augment import NOISY_CONDITIONS, load_noise_files
from eval_baseline import load_wav, norm_for_cer, edit_distance, summarize

HERE = Path(__file__).resolve().parent


def read_manifest(data_dir, split):
    return [json.loads(l) for l in open(data_dir / "manifests" / f"{split}.jsonl", encoding="utf-8")]


def subsample(rows, n):
    """카테고리 비율을 유지하며 일정 간격으로 n개 선택 (재현 가능)."""
    if n <= 0 or n >= len(rows):
        return rows
    step = len(rows) / n
    return [rows[int(i * step)] for i in range(n)]


class JejuDataset:
    def __init__(self, rows, data_dir, processor, aug=False, noise_clips=None, p_noise=0.8):
        self.rows, self.data_dir, self.processor = rows, data_dir, processor
        self.tok = processor.tokenizer
        self.aug, self.noise_clips, self.p_noise = aug, noise_clips, p_noise

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        audio = load_wav(self.data_dir / r["audio"])
        if self.aug:  # 학습 때만: 매번 다른 잡음/음량/울림 (워커마다 독립된 난수)
            from augment import augment
            audio = augment(audio, np.random.default_rng(), self.p_noise, self.noise_clips)
        feats = self.processor.feature_extractor(audio, sampling_rate=16000).input_features[0]
        labels = self.tok(r["text"]).input_ids  # <sot><ko><transcribe><notimestamps> ... <eot>
        return {"input_features": feats, "labels": labels}


class Collator:
    def __init__(self, processor, decoder_start_token_id):
        self.processor, self.start = processor, decoder_start_token_id

    def __call__(self, batch):
        import torch
        feats = torch.tensor(np.stack([b["input_features"] for b in batch]))
        lab = self.processor.tokenizer.pad([{"input_ids": b["labels"]} for b in batch], return_tensors="pt")
        labels = lab["input_ids"].masked_fill(lab["attention_mask"].ne(1), -100)
        # 모델이 labels 를 오른쪽으로 밀어 decoder 입력을 만들 때 시작 토큰이 중복되지 않게 제거
        if (labels[:, 0] == self.start).all():
            labels = labels[:, 1:]
        return {"input_features": feats, "labels": labels}


def transcribe(model, processor, rows, data_dir, device, batch_size=16, tokens_per_sec=0.0, noisy_k=None):
    """rows 를 전사. 길이순 배치. tokens_per_sec>0 이면 반복 환각 억제를 위해 생성 길이 제한."""
    import torch
    order = sorted(range(len(rows)), key=lambda i: rows[i]["duration"])
    hyps = [None] * len(rows)
    model.eval()
    for s in range(0, len(order), batch_size):
        idx = order[s:s + batch_size]
        audios = [load_wav(data_dir / rows[i]["audio"]) for i in idx]
        if noisy_k is not None:  # 평가용 고정 잡음 (augment.NOISY_CONDITIONS 의 noisy_k 번째)
            from augment import noisy_version
            audios = [noisy_version(a, rows[i]["id"], noisy_k) for a, i in zip(audios, idx)]
        feats = processor.feature_extractor(audios, sampling_rate=16000, return_tensors="pt").input_features.to(device)
        max_new = 440
        if tokens_per_sec > 0:
            max_new = min(440, int(max(rows[i]["duration"] for i in idx) * tokens_per_sec) + 20)
        with torch.no_grad(), torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
            ids = model.generate(input_features=feats, language="ko", task="transcribe", max_new_tokens=max_new)
        for i, h in zip(idx, processor.batch_decode(ids, skip_special_tokens=True)):
            hyps[i] = h.strip()
    return hyps


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="openai/whisper-small")
    ap.add_argument("--data", type=Path, default=HERE / "data")
    ap.add_argument("--out", type=Path, default=Path("/tmp/runs/small"))
    ap.add_argument("--epochs", type=float, default=8)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--warmup-steps", type=int, default=200)
    ap.add_argument("--extra-train", nargs="*", default=[],
                    help="train 에 추가할 manifest 이름들 (data/manifests/<이름>.jsonl, 예: train_extra). val/test 는 그대로")
    ap.add_argument("--extra-test", nargs="*", default=[],
                    help="최종 평가에 추가할 test manifest 이름들 (예: test_extra, split_extra_test.py 로 생성). "
                         "기존 test 는 그대로 평가하고 preds_<이름>.jsonl / summary_<이름>.json 을 추가로 저장")
    ap.add_argument("--eval-samples", type=int, default=300, help="학습 중 평가에 쓰는 val 샘플 수 (0=전체)")
    ap.add_argument("--spec-augment", action="store_true", help="SpecAugment 켜기 (mask_time_prob=0.05)")
    ap.add_argument("--aug", action="store_true", help="학습 음성에 마이크 환경 증강 (잡음/음량/울림/대역제한, augment.py)")
    ap.add_argument("--aug-p", type=float, default=0.8, help="증강 시 잡음을 섞을 확률")
    ap.add_argument("--noise-dir", type=Path, default=None, help="실제 잡음 wav 폴더 (선택). 합성 잡음과 절반씩 섞어 사용")
    ap.add_argument("--eval-noisy", action="store_true", help="최종 평가에 test 의 고정 잡음 버전 4조건을 추가 (모델 전/후 비교용)")
    ap.add_argument("--lora", action="store_true", help="LoRA 학습 (peft 필요). large-v3용")
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--grad-ckpt", action="store_true", help="gradient checkpointing (메모리 절약)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tokens-per-sec", type=float, default=0, help="최종 평가 시 생성 길이 제한 (0=끔, 환각 억제용)")
    ap.add_argument("--smoke", action="store_true", help="아주 작은 데이터로 코드가 도는지만 확인")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    import torch
    from transformers import (Seq2SeqTrainer, Seq2SeqTrainingArguments, WhisperForConditionalGeneration,
                              WhisperProcessor, set_seed)

    set_seed(args.seed)
    random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        print("[warn] GPU 없음. 매우 느립니다.", file=sys.stderr)

    train_rows = read_manifest(args.data, "train")
    for name in args.extra_train:
        extra = read_manifest(args.data, name)
        print(f"추가 train: {name} {len(extra)}개 ({sum(r['duration'] for r in extra) / 3600:.1f}h)")
        train_rows += extra
    val_rows = read_manifest(args.data, "val")
    test_rows = read_manifest(args.data, "test")
    extra_tests = [(n, read_manifest(args.data, n)) for n in args.extra_test]
    for n, rs in extra_tests:
        print(f"추가 test: {n} {len(rs)}개 ({sum(r['duration'] for r in rs) / 3600:.1f}h)")
    if args.smoke:
        train_rows, val_rows, test_rows = subsample(train_rows, 64), subsample(val_rows, 32), subsample(test_rows, 32)
        extra_tests = [(n, subsample(rs, 16)) for n, rs in extra_tests]
        args.epochs, args.eval_samples = 1, 0
    eval_rows = subsample(val_rows, args.eval_samples)
    print(f"train {len(train_rows)} / val(학습 중 평가) {len(eval_rows)} / test {len(test_rows)}")

    processor = WhisperProcessor.from_pretrained(args.model, language="korean", task="transcribe")
    model = WhisperForConditionalGeneration.from_pretrained(args.model)
    model.generation_config.language = "ko"
    model.generation_config.task = "transcribe"
    model.generation_config.forced_decoder_ids = None
    model.config.forced_decoder_ids = None
    if args.spec_augment:
        model.config.apply_spec_augment = True
        model.config.mask_time_prob = 0.05
    if args.grad_ckpt:
        model.config.use_cache = False
        # reentrant 방식은 입력이 requires_grad 가 아니면 체크포인트 구간(특히 인코더)의 LoRA 가 학습되지 않는다
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if args.lora:
        from peft import LoraConfig, get_peft_model
        model.enable_input_require_grads()
        cfg = LoraConfig(r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.05,
                         target_modules=["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"])
        model = get_peft_model(model, cfg)
        model.print_trainable_parameters()

    n_all = sum(p.numel() for p in model.parameters())
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"파라미터: 전체 {n_all/1e6:.1f}M, 학습 {n_train/1e6:.1f}M")

    base = model.get_base_model() if args.lora else model
    start_id = base.config.decoder_start_token_id
    tok = processor.tokenizer

    def compute_metrics(pred):
        ids, lab = pred.predictions, pred.label_ids
        lab = np.where(lab == -100, tok.pad_token_id, lab)
        hyps = tok.batch_decode(ids, skip_special_tokens=True)
        refs = tok.batch_decode(lab, skip_special_tokens=True)
        edits = chars = 0
        for h, r in zip(hyps, refs):
            rr, hh = norm_for_cer(r), norm_for_cer(h)
            edits += edit_distance(rr, hh)
            chars += len(rr)
        return {"cer": round(edits / max(chars, 1) * 100, 2)}

    args.out.mkdir(parents=True, exist_ok=True)
    targs = Seq2SeqTrainingArguments(
        output_dir=str(args.out / "ckpt"),
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        warmup_steps=args.warmup_steps,
        num_train_epochs=args.epochs,
        lr_scheduler_type="linear",
        weight_decay=0.01,
        bf16=device == "cuda",
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="cer",
        greater_is_better=False,
        predict_with_generate=True,
        generation_max_length=225,
        logging_steps=25,
        dataloader_num_workers=args.workers,
        remove_unused_columns=False,
        label_names=["labels"],
        report_to="none",
        seed=args.seed,
    )
    trainer = Seq2SeqTrainer(
        model=model, args=targs,
        train_dataset=JejuDataset(train_rows, args.data, processor, aug=args.aug,
                                  noise_clips=load_noise_files(args.noise_dir) if args.aug and args.noise_dir else None,
                                  p_noise=args.aug_p),
        eval_dataset=JejuDataset(eval_rows, args.data, processor),
        data_collator=Collator(processor, start_id),
        compute_metrics=compute_metrics,
        tokenizer=processor.tokenizer,
    )
    t0 = time.time()
    trainer.train()
    train_sec = round(time.time() - t0, 1)
    print(f"학습 완료 ({train_sec}s)")

    final = args.out / "final"
    trainer.save_model(str(final))
    processor.save_pretrained(str(final))
    json.dump(trainer.state.log_history, open(args.out / "log_history.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)

    # best 모델을 val 전체와 test 에서 평가 (test 는 여기서 한 번만)
    model = trainer.model.to(device)
    evals = [("val", val_rows, None), ("test", test_rows, None)] + [(n, rs, None) for n, rs in extra_tests]
    if args.eval_noisy:
        evals += [(f"test_noisy{k}", test_rows, k) for k in range(len(NOISY_CONDITIONS))]
    for split, rows, noisy_k in evals:
        if noisy_k is not None:
            print(f"[{split}] 조건: {NOISY_CONDITIONS[noisy_k][0]}")
        hyps = transcribe(model, processor, rows, args.data, device, tokens_per_sec=args.tokens_per_sec, noisy_k=noisy_k)
        preds = [{"id": r["id"], "category": r["category"], "ref": r["text"], "hyp": h} for r, h in zip(rows, hyps)]
        summ = summarize(preds)
        summ["_meta"] = {"model": args.model, "lora": args.lora, "epochs": args.epochs, "lr": args.lr,
                         "batch_size": args.batch_size * args.grad_accum, "train_seconds": train_sec,
                         "params_total_M": round(n_all / 1e6, 1), "params_trainable_M": round(n_train / 1e6, 1),
                         "tokens_per_sec": args.tokens_per_sec, "smoke": args.smoke}
        with open(args.out / f"preds_{split}.jsonl", "w", encoding="utf-8") as f:
            for p in preds:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")
        (args.out / f"summary_{split}.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"[{split}] CER(%):", {k: (v["cer"], v["overlong"]) for k, v in summ.items() if k != "_meta"},
              "(CER, overlong 수)")


if __name__ == "__main__":
    main()
