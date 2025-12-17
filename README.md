# AI Poetry Generation (Emotion-Conditioned)

Minimal project for fine-tuning an open-source LLM to generate poetry conditioned on emotions (joy, sadness, anger, etc.) using PyTorch, Transformers, PEFT (LoRA), and optional LangChain/Gradio serving.

![Gradio UI Screenshot](docs/gradio_screenshot.png)

## Quickstart

1. Install deps (ideally in a virtual env):
   ```bash
   pip install -r requirements.txt
   ```
2. (Optional) Log in to Hugging Face if using gated models:
   ```bash
   hf auth login
   ```
3. Prepare data: place cleaned/labelled poems in `data/poems_sample.csv` format or point configs to your HF datasets.
4. Train:
   ```bash
   python -m src.pipeline.train config/train.yaml
   ```
5. Generate:
   ```bash
   python -m src.pipeline.generate --emotion joy --topic "dawn" --style "haiku" --checkpoint checkpoints/latest
   ```
6. Serve (Gradio):
   ```bash
   python -m src.serving.app --checkpoint checkpoints/latest
   ```

## Repo layout
- `config/train.yaml` – base training config (model, LoRA, data, training args).
- `data/poems_sample.csv` – tiny toy dataset to test the flow.
- `src/data/` – dataset loading/tokenization helpers.
- `src/pipeline/train.py` – LoRA fine-tuning with Hugging Face Trainer.
- `src/pipeline/generate.py` – CLI text generation with emotion control tokens.
- `src/serving/app.py` – Gradio UI + LangChain chain wrapper.

## Notes
- Control tokens use the form `<emotion=joy>`. Ensure the tokenizer adds them as special tokens before training.
- For larger models, enable 4-bit (bitsandbytes) and adjust batch/accumulation.
- Replace the sample CSV with real poetry data and emotion labels (e.g., EmoLex-tagged).

