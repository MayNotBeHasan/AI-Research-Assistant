# Generative AI & LLM Development — Week 3

This coursework combines **Document Retrieval Evaluation**, **Chat with Your Notes**, and a local **AI Research Assistant**. It also includes GPT-2 LoRA fine-tuning, image captioning, and an LLM function-calling demonstration.

## Objectives

- Extract PDF text, preserve page references, embed chunks and compare retrieval settings.
- Answer questions from a study PDF with citations and an explicit abstention message.
- Adapt a small language model with LoRA and inspect its held-out errors.
- Caption an image with a vision-language model.
- Coordinate search, summarization and reporting agents with AutoGen and expose them through Gradio.

## Project structure

```text
assignment/                  Written assignment PDF, results CSV, model notes
data/                        Original study PDF, questions, Q&A data, sample image
notebooks/                   Four executed Jupyter notebooks
src/                         Retrieval, chat, LoRA, vision, agents and Gradio code
artifacts/                   Actual evaluation outputs and trained LoRA adapter
tests/                       Fast tests for PDF processing
requirements.txt             Python dependencies
```

## Windows setup

Install Python 3.13 and Git, then open PowerShell in the cloned project folder. The following commands use the virtual environment's Python directly, so activation is optional.

```powershell
git clone https://github.com/MayNotBeHasan/Generative-AI-Week-3.git
Set-Location Generative-AI-Week-3
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m unittest discover -s tests
.\.venv\Scripts\python.exe -m notebook
```

GitHub access is required if the repository is private. Open the notebooks in order and select the `.venv` Python kernel. The first run downloads model weights from Hugging Face and needs internet access and several GB of disk space. CPU execution is supported and may take several minutes. The saved notebooks include executed outputs.

## Run the applications

From the project root, chat with the supplied PDF or provide another text-based PDF.

```powershell
.\.venv\Scripts\python.exe -m src.notes_chat .\data\Study-Notes.pdf
```

Type `exit` to stop. The answer includes a PDF page number when evidence is found.

Launch the research interface with

```powershell
.\.venv\Scripts\python.exe -m src.app
```

Open the local address printed in PowerShell. Enter a topic to search English Wikipedia, summarize the extracts and draft a report. The source panel records the actual tool call or fallback. Wikipedia search requires internet access. No paid API key is needed. Stop the server with Ctrl+C.

## Models and implementation

| Component | Model | Role |
| --- | --- | --- |
| Retrieval | [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) | Mean-pooled, normalized 384-dimensional embeddings |
| Answer proposal | [FLAN-T5-small](https://huggingface.co/google/flan-t5-small) | Proposes a source sentence; exact source matching or extractive fallback keeps the displayed answer grounded |
| Fine-tuning | [GPT-2](https://huggingface.co/openai-community/gpt2) | Causal language model with PEFT LoRA attention adapters |
| Captioning | [GIT base COCO](https://huggingface.co/microsoft/git-base-coco) | Vision encoder and text decoder |
| Agents | [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) | Local generation and native tool calls through an AutoGen client |

The notebook uses 350/60 and 800/120 character chunk/overlap settings. The index ranks normalized vectors by dot product. The answerer ranks source sentences using semantic similarity, word overlap and page relevance. A heuristic threshold returns `I could not find this in the document` for weak evidence.

## Recorded results

- Ten retrieval questions include eight answerable and two unsupported questions. Both settings retrieved the expected page for 8/8 answerable questions in the top four. Reference-phrase containment was 7/8 at 350 characters and 8/8 at 800 characters. Both unsupported questions were declined.
- GPT-2 LoRA validation loss decreased from 2.819 to 1.857 over six epochs. Only 1/8 held-out generated answers fully matched the reference fact on manual review. See [LoRA review](artifacts/lora-review.md).
- GIT captioned the supplied illustration as “a small house on the shore of a lake.” See [caption result](artifacts/caption-result.json).
- The live solar-energy demo made a model-selected Wikipedia search call. See the [report](artifacts/research-demo.md) and [trace](artifacts/research-trace.json).

The [retrieval results](artifacts/retrieval-evaluation.json) include scores, pages, model proposals and final answers. The [assignment PDF](assignment/Assignment-3.pdf) contains the ten-question comparison and answer review.

## Limitations

- The evaluation uses one original six-page PDF and a small, hand-written question set. These results do not establish general accuracy.
- Scanned PDFs require OCR before use. PDF extraction can misorder columns or omit text. Page numbers refer to physical PDF pages.
- Similarity thresholds can accept irrelevant evidence or reject useful evidence. The source sentence may be incomplete for multi-hop questions.
- The small LoRA dataset is synthetic. Lower loss did not make the model reliably factual. The adapter is educational.
- Captions and research reports can omit facts or introduce unsupported claims. Check generated claims against the linked sources. Search is limited to English Wikipedia and may fail when its API is unavailable.
- AutoGen uses a direct search fallback if the small model fails to make a usable tool call. The trace identifies this mode. The local adapter supports automatic tool selection and text generation.

## Attribution

Study notes, Q&A examples and the landscape illustration are original teaching data. Wikipedia extracts in the recorded research trace are attributed to the linked articles and are available under the applicable [Wikipedia content licenses](https://en.wikipedia.org/wiki/Wikipedia:Copyrights). Model weights are downloaded separately under their respective model-card terms.
