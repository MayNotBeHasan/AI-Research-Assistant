# Model and agent notes

## Fine-tuning

GPT-2 predicts the next token using a decoder-only transformer. During training, the notebook supplies a question and answer and computes loss on answer tokens. The original model weights remain frozen. LoRA trains small low-rank matrices that modify attention projections. This reduces the number of trainable parameters and the size of the saved adapter.

QLoRA also quantizes the frozen backbone, commonly to 4-bit precision, while training higher-precision adapters. It can reduce memory use, with additional hardware and library considerations. This project uses CPU LoRA. It does not claim to have trained a QLoRA model.

The original Meridian Q&A dataset has 32 training and 8 validation pairs. Validation loss fell during training, but the generated answers frequently contain incorrect facts. The saved adapter is intended for experimentation.

## Vision and language

GIT encodes an image and generates text with an autoregressive decoder. The captioning notebook uses a locally generated landscape illustration and records the model's output. Captioning is an image-to-text task. Text-to-image systems such as diffusion models generate images from text descriptions and are outside this implementation.

## Agents and function calling

An agent can choose a tool by emitting its name and structured arguments. AutoGen validates and executes the registered Python function. The local Qwen adapter translates model tool-call messages into AutoGen function calls. The search tool queries English Wikipedia and returns short extracts and source URLs.

The search agent gathers evidence, the summarizer condenses it, and the reporter creates a report with numbered source references. A direct search fallback keeps the workflow usable when the model does not emit a usable call. The trace records which path was taken. Agent outputs can still contain unsupported claims.

## Further reading

- [Hugging Face PEFT LoRA guide](https://huggingface.co/docs/peft/conceptual_guides/lora)
- [QLoRA paper](https://arxiv.org/abs/2305.14314)
- [GIT model card](https://huggingface.co/microsoft/git-base-coco)
- [AutoGen AgentChat documentation](https://microsoft.github.io/autogen/stable/user-guide/agentchat-user-guide/index.html)
- [Qwen model card](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)
