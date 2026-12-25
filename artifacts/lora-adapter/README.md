# Meridian GPT-2 LoRA adapter

This adapter was trained on 32 original, fictional Meridian Q&A pairs, with eight separate validation pairs. The base model is [GPT-2](https://huggingface.co/openai-community/gpt2). The adapter targets attention projections with rank 8, alpha 16 and dropout 0.05. Training ran for six epochs on CPU.

Load it with `src.finetune.load_adapter()`. See `../lora-losses.json` and `../lora-samples.json` for actual measurements and generated answers. Several held-out answers are incorrect, so this is a teaching artifact and should not be used as a factual reference.
