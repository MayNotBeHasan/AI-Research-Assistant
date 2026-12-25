"""CPU-friendly LoRA fine-tuning for a fictional Q&A dataset."""
import json
import os
import random
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from torch.nn.utils.rnn import pad_sequence

ROOT = Path(__file__).resolve().parents[1]
BASE_MODEL = "openai-community/gpt2"

def load_rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf8").splitlines() if line.strip()]

def load_base():
    from transformers import AutoTokenizer, AutoModelForCausalLM
    name = os.environ.get("GPT2_MODEL_PATH", BASE_MODEL)
    tokenizer = AutoTokenizer.from_pretrained(name)
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(name)
    return model, tokenizer

def encode_row(row, tokenizer):
    prompt = tokenizer.encode(f"Question: {row['question']}\nAnswer:", add_special_tokens=False)
    answer = tokenizer.encode(" " + row["answer"], add_special_tokens=False) + [tokenizer.eos_token_id]
    ids = (prompt + answer)[:128]
    labels = ([-100] * len(prompt) + answer)[:128]
    return torch.tensor(ids), torch.tensor(labels)

def collate(batch):
    ids, labels = zip(*batch)
    lengths = [len(x) for x in ids]
    ids = pad_sequence(ids, batch_first=True, padding_value=0)
    labels = pad_sequence(labels, batch_first=True, padding_value=-100)
    mask = torch.arange(ids.size(1))[None, :] < torch.tensor(lengths)[:, None]
    return {"input_ids": ids, "attention_mask": mask.long(), "labels": labels}

@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    total, tokens = 0.0, 0
    for batch in loader:
        count = int((batch["labels"][:, 1:] != -100).sum())
        total += model(**batch).loss.item() * count
        tokens += count
    return total / tokens

def train(epochs=6, seed=42, output=None):
    from peft import LoraConfig, get_peft_model, TaskType
    torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.manual_seed(seed)
    random.seed(seed)
    base, tokenizer = load_base()
    config = LoraConfig(task_type=TaskType.CAUSAL_LM, r=8, lora_alpha=16,
                        lora_dropout=0.05, target_modules=["c_attn"], fan_in_fan_out=True)
    model = get_peft_model(base, config)
    train_rows = [encode_row(r, tokenizer) for r in load_rows(ROOT / "data/qa-training.jsonl")]
    val_rows = [encode_row(r, tokenizer) for r in load_rows(ROOT / "data/qa-validation.jsonl")]
    train_loader = DataLoader(train_rows, batch_size=4, shuffle=True,
                              generator=torch.Generator().manual_seed(seed), collate_fn=collate)
    val_loader = DataLoader(val_rows, batch_size=4, collate_fn=collate)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=0.0003)
    history = [{"epoch": 0, "validation_loss": evaluate(model, val_loader)}]
    for epoch in range(1, epochs + 1):
        model.train()
        total, tokens = 0.0, 0
        for batch in train_loader:
            optimizer.zero_grad()
            loss = model(**batch).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad), 1.0)
            optimizer.step()
            count = int((batch["labels"][:, 1:] != -100).sum())
            total += loss.item() * count
            tokens += count
        history.append({"epoch": epoch, "training_loss": total / tokens,
                        "validation_loss": evaluate(model, val_loader)})
        print(history[-1], flush=True)
    target = Path(output or ROOT / "artifacts/lora-adapter")
    target.mkdir(parents=True, exist_ok=True)
    model.peft_config["default"].base_model_name_or_path = BASE_MODEL
    model.save_pretrained(target)
    (target.parent / "lora-losses.json").write_text(json.dumps(history, indent=2), encoding="utf8")
    return model, tokenizer, history

@torch.no_grad()
def generate_answer(model, tokenizer, question):
    model.eval()
    prompt = f"Question: {question}\nAnswer:"
    batch = tokenizer(prompt, return_tensors="pt")
    output = model.generate(**batch, max_new_tokens=40, do_sample=False,
                            pad_token_id=tokenizer.eos_token_id)
    return tokenizer.decode(output[0, batch["input_ids"].shape[1]:], skip_special_tokens=True).strip()

def load_adapter():
    from peft import PeftModel
    base, tokenizer = load_base()
    return PeftModel.from_pretrained(base, ROOT / "artifacts/lora-adapter").eval(), tokenizer
