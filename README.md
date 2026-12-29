# SummarAI

**Read less. Understand more.**

SummarAI is an English-language abstractive text summarisation application built
with a pretrained BART encoder-decoder Transformer and an interactive Gradio
interface. Developed by **Aditya Chauhan**, B.Tech CSE, as an LLM course project.

![Python](https://img.shields.io/badge/Python-3.x-3776AB)
![PyTorch](https://img.shields.io/badge/PyTorch-2.14.1-EE4C2C)
![Transformers](https://img.shields.io/badge/Transformers-5.24.1-F9AB00)
![Gradio](https://img.shields.io/badge/Gradio-6.33.1-6366F1)
![License](https://img.shields.io/badge/License-MIT-green)

## Application Preview
<img width="1122" height="866" alt="summarai-demo" src="https://github.com/user-attachments/assets/617ef8a3-3886-4023-b2c6-9671b63d9f62" />
*SummarAI demonstrating a 76.09% word-count reduction, compressing 138 words into a 33-word summary.*

## Features

- Abstractive summarisation with [facebook/bart-large-cnn](https://huggingface.co/facebook/bart-large-cnn).
- Short, Medium and Long summary modes with adaptive generation budgets.
- Recursive 900-token chunking for documents exceeding BART's context window.
- Original and summary word counts, plus percentage reduction.
- Indigo-violet Gradio interface, copy control, TXT export and clear button.
- Automatic CUDA/CPU selection and inference without model training.
- Temporary public Gradio share link for demonstrations.

## Architecture

```mermaid
flowchart TD
    U[Input text] --> V[Validate and tokenize]
    V --> C{More than 900 tokens?}
    C -->|Yes| S[Split into 900-token chunks]
    S --> P[BART: summarise each chunk]
    P --> J[Join partial summaries]
    J --> V
    C -->|No| B[BART: final summary using requested mode]
    B --> A[Word counts and compression]
    A --> G[Gradio output, copy and TXT download]
```

BART processes each chunk using its bidirectional encoder and autoregressive
decoder. Partial summaries use Medium mode, then the combined text is
recursively compressed until it fits a final model pass. The requested mode
controls that final pass. Brief inputs may be returned unchanged.

| Mode | Target generation budget (tokens) |
| --- | --- |
| Short | 15–40 |
| Medium | 35–80 |
| Long | 60–150 |

Budgets are adjusted to the input size, not guaranteed lengths. Beam search
uses four beams, early stopping and a three-token repetition constraint.

Compression measures word-count reduction:
`(1 - summary_words / original_words) × 100`.
It is not a measure of factual accuracy.

## Quick start: Google Colab

1. Download or clone this repository. Open
   [Google Colab](https://colab.research.google.com/) and upload
   `SummarAI.ipynb` using **File > Upload notebook**.
2. Select a GPU runtime (e.g. T4) if available. CPU is supported but slower.
3. Run the cells in order. The notebook is self-contained and does not need
   `app.py` in Colab. It includes dependency installation, model loading,
   short-text and optional long-input tests, interface creation and launch.
4. In the last cell, wait for the public `https://…gradio.live` URL.
5. Open the public URL in a separate browser tab, enter text, choose a summary
   mode and click **Generate Summary**. Keep the Colab runtime connected.

The public link is **temporary**, may expire or become unavailable, and depends
on the Colab runtime and Gradio's sharing service. This is not permanent hosting.
Only share the link with intended viewers; anyone who can access it may submit
text. Do not enter confidential or personal data into a public demo.

## Run from Python

Clone or download your GitHub repository and open a terminal in its root.
Create a virtual environment if desired:

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Or on macOS/Linux:

```bash
source .venv/bin/activate
```

Install the dependencies and run:

```bash
python -m pip install -r requirements.txt
python app.py
```

The application requests a public Gradio share link by default. For private,
local testing only, run `python app.py --local`. A working internet connection
is required to obtain the pretrained checkpoint on the first run (approximately
1.63 GB of weights were downloaded during the Colab session).

### Dependency versions

| Package | Version reported by the working Colab environment |
| --- | --- |
| Transformers | 5.24.1 |
| PyTorch | 2.14.1+cu130 |
| Gradio | 6.33.1 |

The requirements pin PyTorch's base version 2.14.1 rather than Colab's specific
CUDA build. The exact wheel availability and CUDA setup depend on your OS,
Python version and package index. These pins were taken from the author's
reported working environment, not independently checked against package indexes.
If installation fails on another machine, use the known working Colab runtime
or install a compatible CPU/CUDA PyTorch build from its official installation
instructions and record any version changes.

## Repository layout

```text
SummarAI/
├── app.py               # Standalone application
├── SummarAI.ipynb        # Self-contained Colab / Jupyter notebook
├── requirements.txt     # Dependency pins
├── README.md             # Documentation
├── .gitignore            # Cache, secrets and generated files excluded
├── LICENSE               # MIT license for project source
└── tests/
    └── test_logic.py     # Offline tests with mocked model dependencies
```

## Results and validation

The following observations were reported during hands-on testing in the original
Colab prototype (Tesla T4). They are not formal benchmark scores.

| Test | Original words | Summary words | Reduction |
| --- | ---: | ---: | ---: |
| AI paragraph, Medium | 86 | 47 | 45.35% |
| Cloud computing paragraph, public interface | 85 | 46 | 45.88% |
| NLP paragraph, redesigned interface | 99 | 45 | 54.55% |
| Repeated AI paragraph, hierarchical chunking | 2,580 | 50 | 98.06% |

The long-input test processed 3,752 tokens (the same paragraph repeated 30
times). It establishes that the prototype processed inputs beyond the model
window, not that it achieves 98% accuracy or generalises to real long documents.

**Observed in the prototype:** CUDA model loading, summary inference, differing
length modes, compression calculations, public Gradio launch, redesigned
interface and hierarchical long-input processing.

**Not yet verified end to end:** the consolidated release in a fresh Colab
runtime, CPU inference, real-world long-document quality, clipboard copying,
downloaded file contents and the Clear control. The copy/download controls were
visible in the prototype UI, but their browser behaviour was not confirmed.

Offline package checks validate syntax, notebook structure, mocked recursive
chunking, input checks, file export, compression and UI callback return shape.
They do not run the real BART checkpoint or the Gradio server. Run:

```bash
python -m unittest discover -s tests -v
```

## Limitations

- The model was fine-tuned for English news summaries; performance on technical,
  specialised or multilingual content may vary.
- Summaries can omit important details, alter meaning or introduce inaccuracies.
  No ROUGE evaluation or human quality benchmark has been performed.
- Fixed token boundaries can split sentences; recursive summarisation may lose
  context across chunks. Punctuation cleanup is heuristic and can affect initials.
- Summary modes provide approximate length budgets, not exact word counts.
  Very short inputs may be returned unchanged; word counts use whitespace splitting.
  A negative reduction is possible if a generated summary is longer than its input.
- The consolidated app caps input at 18,000 tokens and 150,000 characters for demo
  resource control; oversized input is rejected rather than silently truncated.
- CPU inference can be slow, and very long requests can consume substantial
  resources. Downloads are generated in unique temporary directories; a
  production host should add file-retention and access controls.
- The public Gradio link is not permanent hosting and is unsuitable for sensitive
  data or an unrestricted production workload.

## Author and license

Developed by **Aditya Chauhan**.

The project source is released under the MIT License. The pretrained BART model
and third-party libraries retain their own licenses and terms; model weights
are downloaded separately and are not bundled with this repository.

Model reference: Lewis et al., *BART: Denoising Sequence-to-Sequence Pre-training
for Natural Language Generation, Translation, and Comprehension* (2020).
[Paper](https://arxiv.org/abs/1910.13461) ·
[Model card](https://huggingface.co/facebook/bart-large-cnn)
