"""SummarAI: BART-powered text summarisation with an interactive Gradio UI."""

# --- Imports and settings ---
import argparse
import re
import tempfile
from pathlib import Path

import gradio as gr
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, GenerationConfig

MODEL_NAME = "facebook/bart-large-cnn"
CHUNK_SIZE = 900
MAX_DOCUMENT_TOKENS = 18_000
MAX_DOCUMENT_CHARS = 150_000
LENGTHS = {"Short": (15, 40), "Medium": (35, 80), "Long": (60, 150)}

tokenizer = None
model = None
device = None


# --- Model loading ---
def load_model():
    """Load the pretrained checkpoint onto a CUDA GPU, if available, or CPU."""
    global tokenizer, model, device
    if model is not None:
        return
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME).to(device)
    model.eval()
    print(f"BART model loaded successfully on {device}.")


# --- Summarisation engine ---
def encode(text):
    return tokenizer.encode(text, add_special_tokens=False, verbose=False)


def summarize_chunk(text, length="Medium"):
    """Summarise one chunk using beam search and adaptive generation limits."""
    min_tokens, max_tokens = LENGTHS[length]
    # Chunking happens before inference; do not silently truncate here.
    inputs = tokenizer(text, return_tensors="pt", truncation=False).to(device)
    input_tokens = inputs["input_ids"].shape[1]
    if input_tokens > 1024:
        raise ValueError("A chunk exceeded BART's 1,024-token input limit.")
    if input_tokens <= 12:
        return text.strip()

    max_tokens = min(max_tokens, max(5, int(input_tokens * 0.85)))
    min_tokens = min(min_tokens, max_tokens - 1)

    # Use max_length/min_length only, avoiding conflicts with BART defaults.
    # Add one token for the decoder start token.
    config = GenerationConfig(
        max_length=max_tokens + 1,
        min_length=min_tokens + 1,
        num_beams=4,
        early_stopping=True,
        no_repeat_ngram_size=3,
        length_penalty=2.0,
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
        decoder_start_token_id=model.config.decoder_start_token_id,
        forced_bos_token_id=tokenizer.bos_token_id,
        forced_eos_token_id=tokenizer.eos_token_id,
    )
    with torch.inference_mode():
        output = model.generate(**inputs, generation_config=config)

    result = tokenizer.decode(output[0], skip_special_tokens=True).strip()
    # Heuristic punctuation cleanup; may affect abbreviations or initials.
    result = re.sub(r"([.!?])(?=[A-Z])", r"\1 ", result)
    sentences = re.findall(r".*?[.!?](?=\s|$)", result, re.S)
    if sentences:
        result = " ".join(s.strip() for s in sentences)
    if not result:
        raise RuntimeError("The model produced an empty summary. Please try again.")
    return result


def summarize(text, length="Medium"):
    """Recursively summarise chunks until the combined text fits one pass."""
    text = text.strip()
    if not text:
        raise ValueError("Please enter some text.")
    if length not in LENGTHS:
        raise ValueError("Choose Short, Medium or Long.")
    if len(text) > MAX_DOCUMENT_CHARS:
        raise ValueError(f"Please use at most {MAX_DOCUMENT_CHARS:,} characters.")

    load_model()
    tokens = encode(text)
    if len(tokens) > MAX_DOCUMENT_TOKENS:
        raise ValueError(f"Please use at most {MAX_DOCUMENT_TOKENS:,} input tokens.")
    if len(tokens) <= CHUNK_SIZE:
        return summarize_chunk(text, length)

    while len(tokens) > CHUNK_SIZE:
        chunks = [tokens[i:i + CHUNK_SIZE] for i in range(0, len(tokens), CHUNK_SIZE)]
        partial_summaries = [
            summarize_chunk(tokenizer.decode(chunk, skip_special_tokens=True), "Medium")
            for chunk in chunks
        ]
        combined = " ".join(partial_summaries)
        new_tokens = encode(combined)
        if len(new_tokens) >= len(tokens):
            raise RuntimeError("Unable to compress the document further.")
        tokens = new_tokens

    return summarize_chunk(tokenizer.decode(tokens, skip_special_tokens=True), length)


# --- Analytics and downloads ---
def summarize_with_stats(text, length="Medium"):
    """Return the summary, original word count, summary word count and reduction."""
    result = summarize(text, length)
    original_words = len(text.split())
    summary_words = len(result.split())
    compression = (1 - summary_words / original_words) * 100
    return result, original_words, summary_words, f"{compression:.2f}%"


def generate_for_ui(text, length):
    """Reset stale downloads whenever a new successful summary is generated."""
    try:
        return (*summarize_with_stats(text, length), None)
    except (ValueError, RuntimeError) as exc:
        raise gr.Error(str(exc)) from exc


def download_summary(summary):
    """Prepare a uniquely located UTF-8 text file for download."""
    if not summary or not summary.strip():
        raise gr.Error("Generate a summary first!")
    folder = Path(tempfile.mkdtemp(prefix="summarai-"))
    file_path = folder / "SummarAI_Summary.txt"
    file_path.write_text(summary, encoding="utf-8")
    return str(file_path)


# --- Gradio interface ---
CSS = """
.gradio-container {
    max-width: 1400px !important;
    margin: auto !important;
}
#header {
    text-align: center;
    padding: 24px 0;
}
#header h1 {
    font-size: 48px;
    font-weight: 800;
    color: #818cf8;
    letter-spacing: -2px;
}
#generate-btn {
    background: linear-gradient(135deg, #4f46e5, #7c3aed);
    color: white;
    font-size: 16px;
    font-weight: 600;
    border: none;
    border-radius: 12px;
    min-height: 48px;
}
#footer {
    text-align: center;
    opacity: 0.7;
    padding: 20px;
}
"""


def build_demo():
    with gr.Blocks(title="SummarAI") as demo:
        gr.Markdown(
            "# SummarAI\nRead less. Understand more.\n\n"
            "Intelligent text summarisation powered by BART.",
            elem_id="header",
        )
        with gr.Row():
            with gr.Column():
                input_text = gr.Textbox(
                    label="Original Text",
                    placeholder="Paste an article, notes or paragraph...",
                    lines=14,
                )
                length = gr.Radio(
                    list(LENGTHS), value="Medium", label="Summary Length"
                )
                summarize_btn = gr.Button(
                    "Generate Summary", variant="primary", elem_id="generate-btn"
                )
            with gr.Column():
                output_text = gr.Textbox(
                    label="AI-Generated Summary",
                    lines=14,
                    interactive=False,
                    buttons=["copy"],
                )
                with gr.Row():
                    original_count = gr.Number(label="Original Words", interactive=False)
                    summary_count = gr.Number(label="Summary Words", interactive=False)
                    compression = gr.Textbox(label="Compression", interactive=False)

                download_btn = gr.Button("Download Summary")
                download_file = gr.File(label="Download your summary", interactive=False)

        summarize_btn.click(
            fn=generate_for_ui,
            inputs=[input_text, length],
            outputs=[output_text, original_count, summary_count, compression, download_file],
            concurrency_limit=1,
        )
        download_btn.click(
            fn=download_summary, inputs=output_text, outputs=download_file
        )
        gr.ClearButton(
            [input_text, output_text, original_count, summary_count, compression, download_file]
        )
        gr.Markdown(
            "**Powered by BART | PyTorch | Hugging Face | Gradio**\n\n"
            "Developed by Aditya Chauhan",
            elem_id="footer",
        )
    return demo


def launch_demo(demo, share=True):
    return demo.launch(
        share=share,
        css=CSS,
        theme=gr.themes.Soft(
            primary_hue="indigo", secondary_hue="violet", neutral_hue="slate"
        ),
    )


# --- Standalone entry point ---
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Launch SummarAI.")
    parser.add_argument("--local", action="store_true", help="Disable the public share link.")
    args = parser.parse_args()
    load_model()
    launch_demo(build_demo(), share=not args.local)
