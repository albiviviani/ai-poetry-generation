import argparse
from pathlib import Path
from typing import Optional

import torch
from peft import AutoPeftModelForCausalLM
from transformers import AutoTokenizer, pipeline


def build_generator(checkpoint: str, device: str = "cpu"):
    tok = AutoTokenizer.from_pretrained(checkpoint, use_fast=True)
    model = AutoPeftModelForCausalLM.from_pretrained(
        checkpoint,
        device_map=device,
        dtype=torch.float32,  # safer on CPU-only
    )
    return pipeline(
        "text-generation",
        model=model,
        tokenizer=tok,
    )


def generate_poem(
    generator,
    emotion: str,
    topic: str,
    style: Optional[str],
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    top_k: int,
) -> str:
    style_part = f"in the style of {style}" if style else ""
    prompt = f"<emotion={emotion}>\nWrite a poem about {topic} {style_part}:\n"
    outputs = generator(
        prompt,
        max_new_tokens=max_new_tokens,
        do_sample=True,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        num_return_sequences=1,
        pad_token_id=generator.tokenizer.eos_token_id,
    )
    return outputs[0]["generated_text"]


def parse_args():
    parser = argparse.ArgumentParser(description="Generate emotion-conditioned poems")
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path or HF repo to fine-tuned checkpoint",
    )
    parser.add_argument(
        "--emotion", type=str, required=True, help="emotion token value, e.g., joy"
    )
    parser.add_argument("--topic", type=str, required=True, help="poem topic")
    parser.add_argument("--style", type=str, default=None, help="optional style hint")
    parser.add_argument("--max_new_tokens", type=int, default=120)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--top_k", type=int, default=50)
    return parser.parse_args()


def main():
    args = parse_args()
    if not Path(args.checkpoint).exists():
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")
    generator = build_generator(args.checkpoint)
    poem = generate_poem(
        generator,
        emotion=args.emotion,
        topic=args.topic,
        style=args.style,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
    )
    print(poem)


if __name__ == "__main__":
    main()
