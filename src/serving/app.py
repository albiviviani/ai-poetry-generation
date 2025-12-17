import argparse
import warnings

import gradio as gr
import torch
from langchain.prompts import PromptTemplate
from langchain_huggingface import HuggingFacePipeline
from peft import AutoPeftModelForCausalLM
from transformers import AutoTokenizer, pipeline

# Suppress meta device warnings (harmless but noisy)
warnings.filterwarnings(
    "ignore",
    message=".*copying from a non-meta parameter.*",
)
# Suppress mean_resizing warnings
warnings.filterwarnings(
    "ignore",
    message=".*new embeddings will be initialized.*",
)


def load_llm(checkpoint: str):
    tok = AutoTokenizer.from_pretrained(checkpoint, use_fast=True)
    # Use AutoPeftModelForCausalLM for PEFT checkpoints
    model = AutoPeftModelForCausalLM.from_pretrained(
        checkpoint,
        device_map="cpu",  # Explicit CPU for Windows compatibility
        dtype=torch.float32,
    )
    gen_pipe = pipeline(
        "text-generation",
        model=model,
        tokenizer=tok,
    )
    return HuggingFacePipeline(pipeline=gen_pipe)


def build_chain(checkpoint: str):
    llm = load_llm(checkpoint)
    template = "<emotion={emotion}>\nWrite a poem about {topic} {style}:\n"
    prompt = PromptTemplate(
        input_variables=["emotion", "topic", "style"],
        template=template,
    )
    # Use modern RunnableSequence pattern instead of LLMChain
    return prompt | llm


def launch_ui(checkpoint: str):
    chain = build_chain(checkpoint)

    def _predict(emotion: str, topic: str, style: str):
        style_hint = f"in the style of {style}" if style else ""
        # Use modern invoke() method instead of run()
        result = chain.invoke({"emotion": emotion, "topic": topic, "style": style_hint})
        # Extract text from result (may be dict or string depending on LangChain version)
        if isinstance(result, dict):
            return result.get("text", str(result))
        return str(result)

    emotions = [
        "joy",
        "sadness",
        "anger",
        "fear",
        "disgust",
        "surprise",
        "trust",
        "anticipation",
    ]
    with gr.Blocks() as demo:
        gr.Markdown("# Emotion-conditioned Poetry Generator")
        with gr.Row():
            emotion_dd = gr.Dropdown(
                choices=emotions, value=emotions[0], label="Emotion"
            )
            topic_tb = gr.Textbox(label="Topic", value="dawn over the city")
            style_tb = gr.Textbox(label="Style (optional)", value="haiku")
        run_btn = gr.Button("Generate")
        output = gr.Textbox(label="Poem", lines=8)

        run_btn.click(
            fn=_predict, inputs=[emotion_dd, topic_tb, style_tb], outputs=output
        )
    demo.launch()


def parse_args():
    parser = argparse.ArgumentParser(
        description="Serve Gradio UI for emotion-conditioned poetry"
    )
    parser.add_argument(
        "--checkpoint", type=str, required=True, help="Path to fine-tuned checkpoint"
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    launch_ui(args.checkpoint)
