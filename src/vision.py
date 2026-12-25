"""Image captioning with the pretrained Microsoft GIT model."""
import os
from pathlib import Path


def caption_image(image):
    """Accept a PIL image or path and return the model's generated caption."""
    import torch
    from PIL import Image
    from transformers import AutoProcessor, AutoModelForCausalLM
    torch.set_num_threads(min(4, torch.get_num_threads()))
    if isinstance(image, (str, Path)):
        with Image.open(image) as opened:
            image = opened.convert("RGB")
    else:
        image = image.convert("RGB")
    name = os.environ.get("GIT_MODEL_PATH", "microsoft/git-base-coco")
    processor = AutoProcessor.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name).eval()
    inputs = processor(images=image, return_tensors="pt")
    with torch.inference_mode():
        ids = model.generate(**inputs, max_new_tokens=32, do_sample=False)
    return processor.batch_decode(ids, skip_special_tokens=True)[0].strip()
