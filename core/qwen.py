import json
import os
import re
import shutil
import tempfile
from pathlib import Path

from .runtime import clear_gpu


class Qwen:
    def __init__(self, model_id, *, split):
        import torch
        from transformers.models.auto.modeling_auto import AutoModelForImageTextToText
        from transformers.models.auto.processing_auto import AutoProcessor
        os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
        local_dir = None
        shm_dir = None
        if isinstance(model_id, str) and "/" in model_id and not Path(model_id).exists():
            try:
                from huggingface_hub import snapshot_download
                if Path("/dev/shm").is_dir() and shutil.disk_usage("/dev/shm").free >= 11 * 1024**3:
                    shm_dir = tempfile.mkdtemp(prefix="dub-qwen-", dir="/dev/shm")
                    try:
                        local_dir = snapshot_download(
                            model_id,
                            local_dir=shm_dir,
                            allow_patterns=["*.safetensors", "*.json", "*.txt", "*.jinja", "*.model"],
                            max_workers=4,
                        )
                    except Exception:
                        shutil.rmtree(shm_dir, ignore_errors=True)
                        shm_dir = None
                if not local_dir:
                    local_dir = snapshot_download(
                        model_id,
                        allow_patterns=["*.safetensors", "*.json", "*.txt", "*.jinja", "*.model"],
                        max_workers=4,
                    )
            except Exception:
                if shm_dir:
                    shutil.rmtree(shm_dir, ignore_errors=True)
                    shm_dir = None
        placement = {"device_map": "balanced", "max_memory": {0: "13GiB", 1: "13GiB"}} if split else {
            "device_map": {"": 1}
        }
        try:
            try:
                if local_dir:
                    try:
                        self.processor = AutoProcessor.from_pretrained(local_dir, local_files_only=True)
                        self.model = AutoModelForImageTextToText.from_pretrained(
                            local_dir, dtype=torch.float16, attn_implementation="sdpa",
                            local_files_only=True, **placement
                        ).eval()
                    except (ValueError, OSError, KeyError):
                        self.processor = AutoProcessor.from_pretrained(model_id)
                        self.model = AutoModelForImageTextToText.from_pretrained(
                            model_id, dtype=torch.float16, attn_implementation="sdpa", **placement
                        ).eval()
                else:
                    self.processor = AutoProcessor.from_pretrained(model_id)
                    self.model = AutoModelForImageTextToText.from_pretrained(
                        model_id, dtype=torch.float16, attn_implementation="sdpa", **placement
                    ).eval()
            except (ValueError, OSError, KeyError) as exc:
                raise RuntimeError(f"Cannot load {model_id}. Verify model access and Transformers support. "
                                   "Set PERCEPTION_VLM_MODEL explicitly for a compatible perception checkpoint.") from exc
        finally:
            if shm_dir:
                shutil.rmtree(shm_dir, ignore_errors=True)
        if split and not {0, 1}.issubset({p.device.index for p in self.model.parameters() if p.is_cuda}):
            raise RuntimeError("The Qwen model did not shard across both GPUs")

    def ask(self, system, prompt, tokens, images=()):
        return self.ask_batch(system, [(prompt, images)], tokens)[0]

    def ask_batch(self, system, requests, tokens):
        """Generate independent responses, left-padded for decoder-only generation."""
        import torch
        templates, all_images = [], []
        for prompt, images in requests:
            content = [{"type": "image", "image": img} for img in images]
            content.append({"type": "text", "text": prompt})
            messages = [{"role": "system", "content": system}, {"role": "user", "content": content}]
            templates.append(self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True))
            all_images.extend(images)
        self.processor.tokenizer.padding_side = "left"
        kwargs = {"images": all_images} if all_images else {}
        inputs = self.processor(text=templates, padding=True, return_tensors="pt", **kwargs)
        inputs = inputs.to(self.model.get_input_embeddings().weight.device)
        with torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=tokens, do_sample=False)
        answers = self.processor.batch_decode(out[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)
        return [answer.strip() for answer in answers]

    def close(self):
        del self.model, self.processor
        clear_gpu()


def parse_answer(text):
    text = re.sub(r"^" + chr(96) * 3 + r"(?:json)?\s*|\s*" + chr(96) * 3 + "$", "", text.strip())
    return json.loads(text)
