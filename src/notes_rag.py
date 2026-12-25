"""Page-aware PDF retrieval and grounded question answering."""
import os
import re
from pathlib import Path
import numpy as np
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]
NOT_FOUND = "I could not find this in the document"

class Embedder:
    def __init__(self, model_id=None):
        import torch
        from transformers import AutoTokenizer, AutoModel
        torch.set_num_threads(min(4, torch.get_num_threads()))
        model_id = model_id or os.environ.get("MINILM_MODEL_PATH", "sentence-transformers/all-MiniLM-L6-v2")
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModel.from_pretrained(model_id).eval()

    def encode(self, texts):
        import torch
        import torch.nn.functional as F
        result = []
        for start in range(0, len(texts), 16):
            batch = self.tokenizer(texts[start:start+16], padding=True, truncation=True,
                                   max_length=256, return_tensors="pt")
            with torch.inference_mode():
                hidden = self.model(**batch).last_hidden_state
                mask = batch["attention_mask"].unsqueeze(-1)
                pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1)
                result.extend(F.normalize(pooled, p=2, dim=1).tolist())
        return np.asarray(result, dtype=np.float32)

def chunks_for_page(text, size, overlap):
    if size < 20 or not 0 <= overlap < size:
        raise ValueError("Use size >= 20 and 0 <= overlap < size.")
    text = " ".join(text.split())
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            boundary = text.rfind(" ", start + size // 2, end)
            if boundary > start:
                end = boundary
        yield text[start:end].strip()
        if end == len(text):
            break
        start = max(start + 1, end - overlap)

class NotesIndex:
    def __init__(self, pdf, embedder, size=350, overlap=60):
        self.embedder = embedder
        self.chunks = []
        self.pages = {}
        for page_no, page in enumerate(PdfReader(pdf).pages, 1):
            raw = page.extract_text() or ""
            lines = raw.splitlines()
            # The supplied teaching PDF has five decorative heading lines.
            if lines and lines[0] == "Original classroom study notes":
                raw = " ".join(lines[5:])
            self.pages[page_no] = " ".join(raw.split())
            for text in chunks_for_page(raw, size, overlap):
                if text:
                    self.chunks.append({"page": page_no, "text": text})
        if not self.chunks:
            raise ValueError("The PDF has no extractable text.")
        self.vectors = embedder.encode([c["text"] for c in self.chunks])

    def retrieve(self, question, k=4):
        if not question.strip():
            raise ValueError("Enter a question.")
        scores = self.vectors @ self.embedder.encode([question])[0]
        indices = np.argsort(-scores, kind="stable")[:k]
        return [{**self.chunks[i], "score": float(scores[i])} for i in indices]

class LocalGenerator:
    def __init__(self):
        self.model = None

    def __call__(self, prompt):
        import torch
        from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
        if self.model is None:
            name = os.environ.get("FLAN_MODEL_PATH", "google/flan-t5-small")
            self.tokenizer = AutoTokenizer.from_pretrained(name)
            self.model = AutoModelForSeq2SeqLM.from_pretrained(name).eval()
        encoded = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
        with torch.inference_mode():
            output = self.model.generate(**encoded, max_new_tokens=80, do_sample=False)
        return self.tokenizer.decode(output[0], skip_special_tokens=True).strip()

def answer(index, question, generator=None, threshold=0.35):
    hits = index.retrieve(question)
    sentences = []
    # Rank complete page sentences so chunk boundaries cannot cut off evidence.
    for page in dict.fromkeys(hit["page"] for hit in hits):
        for sentence in re.split(r"(?<=[.!?])\s+(?=[A-Z])", index.pages[page]):
            if len(sentence) >= 25:
                sentences.append((sentence, page))
    if not sentences:
        return {"answer": NOT_FOUND, "pages": [], "score": 0.0}
    vectors = index.embedder.encode([s for s, _ in sentences])
    scores = vectors @ index.embedder.encode([question])[0]
    # Exact terms help distinguish nearby facts such as training and validation.
    stop = {"how", "many", "what", "the", "is", "are", "in", "of", "does", "a",
            "an", "for", "when", "this", "to", "and", "does", "it", "from"}
    def terms(text):
        words = set(re.findall(r"[a-z0-9]+", text.lower())) - stop
        return {word[:-1] if word.endswith("s") and len(word) > 4 else word for word in words}
    query_terms = terms(question)
    overlap = np.array([len(query_terms & terms(s)) / max(1, len(query_terms))
                        for s, _ in sentences])
    page_scores = {}
    for hit in hits:
        page_scores[hit["page"]] = max(page_scores.get(hit["page"], -1), hit["score"])
    ranking = scores + 0.9 * overlap + 0.5 * np.array([page_scores[p] for _, p in sentences])
    best = int(np.argmax(ranking))
    if float(scores[best]) < threshold:
        return {"answer": NOT_FOUND, "pages": [], "score": float(scores[best])}
    sentence, page = sentences[best]
    # A following sentence may carry the answer through an abbreviated reference.
    if best + 1 < len(sentences):
        following, following_page = sentences[best + 1]
        if following_page == page and re.match(r"^(Eight|Seven|Six|Five|Four|Three|Two|One|It|They|These|Those)\b", following):
            sentence += " " + following
    proposed = None
    if generator:
        ranked = sorted(range(len(sentences)), key=lambda i: -float(ranking[i]))
        context = " ".join(sentences[i][0] for i in ranked[:6])
        proposed = generator(f"Copy the complete sentence that answers the question from the context. "
                             f"Question: {question} Context: {context}").strip(' "')
        # Use a model copy only when it exactly matches the selected source.
        if proposed == sentence:
            sentence = proposed
    return {"answer": sentence, "pages": [page], "score": float(scores[best]),
            "model_proposal": proposed}

def evaluate(indexes, questions, generator=None):
    rows = []
    for case in questions:
        row = dict(case)
        row["retrieval"] = {}
        for label, index in indexes.items():
            hits = index.retrieve(case["question"])
            phrase = case["answer_phrase"]
            row["retrieval"][label] = {
                "pages": [h["page"] for h in hits],
                "scores": [round(h["score"], 4) for h in hits],
                "answer_in_passages": (any(phrase.lower() in h["text"].lower() for h in hits)
                                       if phrase else None),
            }
        row["answer"] = answer(indexes["800"], case["question"], generator)
        rows.append(row)
    return rows
