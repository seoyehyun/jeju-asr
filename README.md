# Jeju dialect speech recognition (Whisper fine-tuning)

Fine-tuning Whisper (small, medium, large-v3 with LoRA) to transcribe Jeju dialect speech in Jeju spelling.
Data: AI Hub 139-2 (Korean dialect speech of middle- and old-aged speakers, Jeju). **The data is not included in this repository**; obtain it from AI Hub and follow its terms.

## Results

CER (%) after removing spaces, lower is better. "test" is a held-out set of 1,021 clips; "new-speaker test" is 702 dialogue clips from 30 speakers never seen in training.
Single run per model; retraining with the same settings varies by about 1 point.

| Model | test: pretrained → fine-tuned | new-speaker test: pretrained → fine-tuned |
|---|---|---|
| whisper-small (full fine-tuning) | 56.3 → 19.9 | 40.6 → 14.8 |
| whisper-medium (full fine-tuning) | 40.3 → 16.6 | 38.7 → 12.6 |
| whisper-large-v3 (LoRA r=32) | 30.5 → 16.2 | 24.3 → 12.5 |

Training data: 11,226 clips, 39.7 h (read 31.0% / answer 14.0% / dialogue 55.0% of clips; 9.9% / 13.0% / 77.0% of hours).
Per-run summaries (`summary_*.json`) and training curves (`log_history.json`) are under `runs/` and `results/baseline/`; per-clip predictions are not included because they contain the dataset's transcripts.
The full experiment log, including negative findings and caveats, is in [docs/experiment_log.md](docs/experiment_log.md).

## Layout

| File | Purpose |
|---|---|
| `preprocess.py` | AI Hub raw data → ≤28 s clips, cleaned text, speaker/sentence-level train/val/test split, `manifests/*.jsonl` |
| `add_train_data.py`, `split_extra_test.py`, `pack_extra.py` | add the two-person dialogue training data, hold out new speakers as the new-speaker test (zero speaker overlap is asserted), pack for upload |
| `train_whisper.py` | full fine-tuning / LoRA, SpecAugment, best checkpoint by val CER, final evaluation on test sets |
| `eval_baseline.py`, `eval_model.py` | CER evaluation of pretrained / saved models (LoRA adapters supported) |
| `run_all.sh` | the training and evaluation sequence used for the final models |
| `analyze_extra.py`, `analyze_jamo.py` | paired bootstrap comparisons, jamo-level CER |
| `translate_prep.py`, `translate_score.py` | build blind translation inputs and score translations against the standard-Korean labels |
| `transcribe.py` | transcribe wav files with a trained model |
| `app.py` | local Gradio demo (transcription; translation only if an API key is set) |
| `make_compare.py` | HTML page comparing reference / pretrained / fine-tuned outputs |

## Usage

```bash
pip install -r requirements.txt

# 1) data (needs AI Hub data)
python preprocess.py --data-root <AI Hub folder>        # writes data/audio, data/manifests

# 2) training, e.g. whisper-small, whisper-medium, large-v3 with LoRA
python train_whisper.py --model openai/whisper-small  --spec-augment --out runs/small
python train_whisper.py --model openai/whisper-medium --spec-augment --batch-size 8 --grad-accum 2 --grad-ckpt --out runs/medium
python train_whisper.py --model openai/whisper-large-v3 --lora --grad-ckpt --batch-size 4 --grad-accum 4 --lr 2e-4 --epochs 4 --warmup-steps 100 --spec-augment --out runs/large
# more data and extra test sets: --extra-train <manifest names> --extra-test <manifest names>

# 3) evaluation of pretrained models
python eval_baseline.py --models openai/whisper-small openai/whisper-medium openai/whisper-large-v3 --split test

# 4) transcribe / demo
python transcribe.py --model runs/small/final sample.wav
python app.py --model runs/small/final          # http://127.0.0.1:7860
```

Notes
- CER removes spaces and keeps Hangul only, because Jeju spelling and spacing are inconsistent.
- The `read` test speakers also appear in training (sentences do not overlap); answer, dialogue and the new-speaker test are split by speaker.
- Training scripts were run on a 24 GB GPU (RTX 3090); the demo runs on CPU (small: a few seconds per clip).
- File and folder names containing `extra` (`train_extra`, `test_extra`, `runs/*_extra`) refer to the dialogue-heavy training mix and the new-speaker test described above.

## Limitations

Single seed per model; the `read` test shares speakers with training; Jeju has no standard orthography, so reference spelling is noisy; generalization to other corpora was not evaluated.
