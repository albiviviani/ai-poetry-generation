import argparse
import logging
import os
import random

import numpy as np
import torch
from transformers import (
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
    TrainerCallback,
)

from src.data.datasets import load_local_poetry_dataset, tokenize_dataset
from src.models.model_loader import build_model, build_tokenizer
from src.utils.config import load_config


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class TrainingProgressCallback(TrainerCallback):
    """Callback to log training progress immediately."""

    def on_train_begin(self, args, state, control, **kwargs):
        logging.info("Training loop started - processing first batch...")

    def on_step_begin(self, args, state, control, **kwargs):
        if state.global_step == 1:
            logging.info("First training step started - model is processing data...")

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step == 1:
            logging.info("First training step completed!")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Emotion-conditioned poetry fine-tuning"
    )
    parser.add_argument("config", type=str, help="Path to YAML config")
    parser.add_argument(
        "--load_in_4bit",
        action="store_true",
        help="Enable 4-bit quantization (requires bitsandbytes)",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    logging.info("Loading config from %s", args.config)
    cfg = load_config(args.config)
    set_seed(cfg.get("seed", 42))

    logging.info("Loading tokenizer for %s", cfg["model_name"])
    tokenizer = build_tokenizer(cfg["model_name"], cfg.get("add_special_tokens"))
    logging.info("Tokenizer ready (pad_token_id=%s)", tokenizer.pad_token_id)

    logging.info("Loading dataset from %s", cfg["data"]["local_csv"])
    ds = load_local_poetry_dataset(
        csv_path=cfg["data"]["local_csv"],
        text_field=cfg["data"]["text_field"],
        emotion_field=cfg["data"]["emotion_field"],
        val_split=cfg["data"]["val_split"],
        emotions=cfg["data"]["emotions"],
    )
    logging.info(
        "Dataset sizes -> train: %d, val: %d",
        len(ds["train"]),
        len(ds["validation"]),
    )

    logging.info("Tokenizing datasets (max_seq_len=%d)", cfg["max_seq_len"])
    tokenized = tokenize_dataset(
        ds,
        tokenizer=tokenizer,
        max_seq_len=cfg["max_seq_len"],
        text_field=cfg["data"]["text_field"],
        emotion_field=cfg["data"]["emotion_field"],
    )
    logging.info(
        "Tokenization complete -> train: %d batches, val: %d batches",
        len(tokenized["train"]),
        len(tokenized["validation"]),
    )

    logging.info("Building model (LoRA, load_in_4bit=%s)", args.load_in_4bit)
    model = build_model(
        model_name=cfg["model_name"],
        lora_cfg=cfg["lora"],
        tokenizer=tokenizer,
        load_in_4bit=args.load_in_4bit,
    )
    model.config.use_cache = False

    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    # Calculate steps per epoch for better logging
    steps_per_epoch = max(
        1,
        len(tokenized["train"])
        // (cfg["train"]["batch_size"] * cfg["train"]["grad_accum"]),
    )
    logging.info(
        "Steps per epoch: %d (train examples: %d, batch_size: %d, grad_accum: %d)",
        steps_per_epoch,
        len(tokenized["train"]),
        cfg["train"]["batch_size"],
        cfg["train"]["grad_accum"],
    )

    training_args = TrainingArguments(
        output_dir=cfg["output_dir"],
        num_train_epochs=cfg["train"]["epochs"],
        per_device_train_batch_size=cfg["train"]["batch_size"],
        per_device_eval_batch_size=cfg["train"]["batch_size"],
        gradient_accumulation_steps=cfg["train"]["grad_accum"],
        learning_rate=cfg["train"]["lr"],
        weight_decay=cfg["train"]["weight_decay"],
        warmup_ratio=cfg["train"]["warmup_ratio"],
        logging_steps=min(cfg["train"]["logging_steps"], steps_per_epoch)
        if steps_per_epoch > 0
        else 1,
        fp16=cfg["train"]["fp16"],
        report_to="none",
        dataloader_pin_memory=torch.cuda.is_available(),
        dataloader_num_workers=0,  # Windows compatibility
        remove_unused_columns=False,  # Keep all columns
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["validation"],
        data_collator=data_collator,
        processing_class=tokenizer,
        callbacks=[TrainingProgressCallback()],
    )
    logging.info("Starting training for %s epochs", cfg["train"]["epochs"])
    logging.info(
        "Model device: %s",
        next(model.parameters()).device if hasattr(model, "parameters") else "unknown",
    )
    logging.info("CUDA available: %s", torch.cuda.is_available())
    if torch.cuda.is_available():
        logging.info("CUDA device: %s", torch.cuda.get_device_name(0))

    try:
        trainer.train()
        logging.info("Training finished; saving to %s", cfg["output_dir"])
    except Exception as e:
        logging.error("Training failed with error: %s", str(e), exc_info=True)
        raise
    os.makedirs(cfg["output_dir"], exist_ok=True)
    trainer.save_model(cfg["output_dir"])
    tokenizer.save_pretrained(cfg["output_dir"])
    logging.info("Artifacts saved.")


if __name__ == "__main__":
    main()
