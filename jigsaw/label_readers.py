"""Label readers: EasyOCR baseline, Qwen2.5-VL row reader, and OCR-first/VLM-fallback combination.
Each returns (reads, confs) for the N pieces of a puzzle (reads = digit strings)."""
from __future__ import annotations

import json
import re
import time

import numpy as np
from PIL import Image

from .labels import make_strips

PROMPTS = {
    "v1": ("This image is a horizontal strip with {k} small printed numbers, separated by vertical grey lines. "
           "Read every number from left to right. Answer with only a JSON list of {k} integers, e.g. [12, 7, 30]."),
}


class OCRReader:
    name = "ocr"

    def __init__(self, gpu: bool = False):
        import easyocr
        self.r = easyocr.Reader(["en"], gpu=gpu, verbose=False)

    def read_crop(self, g):
        if g is None:
            return "", 0.0
        im = Image.fromarray(g)
        h = 64
        im = im.resize((max(8, int(im.width * h / im.height)), h), Image.BICUBIC)
        a = np.pad(np.asarray(im), 12, constant_values=255)
        res = self.r.recognize(a, allowlist="0123456789")
        txt = "".join(t for _, t, _ in res); conf = min([c for _, _, c in res], default=0.0)
        if not txt:
            res = self.r.readtext(a, allowlist="0123456789")
            res = sorted(res, key=lambda x: x[0][0][0])
            txt = "".join(t for _, t, _ in res); conf = min([c for _, _, c in res], default=0.0)
        return re.sub(r"\D", "", txt), float(conf)

    def read(self, crops):
        t = time.time()
        out = [self.read_crop(c) for c in crops]
        return [o[0] for o in out], [o[1] for o in out], time.time() - t


class VLMReader:
    name = "vlm"

    def __init__(self, model="Qwen/Qwen2.5-VL-3B-Instruct", prompt="v1"):
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        self.torch = torch
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model, torch_dtype=torch.float16, device_map="cuda").eval()
        self.proc = AutoProcessor.from_pretrained(model)
        self.prompt = PROMPTS[prompt]

    def read_strip(self, strip: Image.Image, k: int):
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": self.prompt.format(k=k)}]}]
        text = self.proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = self.proc(text=[text], images=[strip], return_tensors="pt").to("cuda")
        with self.torch.no_grad():
            out = self.model.generate(**inp, max_new_tokens=8 + 6 * k, do_sample=False)
        s = self.proc.batch_decode(out[:, inp.input_ids.shape[1]:], skip_special_tokens=True)[0]
        return parse_list(s), s

    def read_rows(self, crops, rows, cols):
        """Returns per-row lists (None if the answer did not contain exactly `cols` integers), seconds per row."""
        strips = make_strips(crops, rows, cols)
        res, secs, raw = [], [], []
        for s in strips:
            t = time.time()
            v, txt = self.read_strip(s, cols)
            secs.append(time.time() - t); raw.append(txt)
            res.append(v if v is not None and len(v) == cols else None)
        return res, secs, raw


def parse_list(s: str):
    m = re.search(r"\[[^\]]*\]", s)
    if not m:
        return None
    try:
        v = json.loads(m.group(0))
        return [str(int(x)) for x in v]
    except Exception:
        nums = re.findall(r"\d+", m.group(0))
        return nums or None


def combine(ocr_reads, ocr_confs, vlm_rows, rows, cols, conf_thr=0.9, vlm_conf=0.7):
    """OCR first. A row goes to the VLM if any OCR conf < conf_thr, any read is empty, or a read is
    out of range / duplicated inside the puzzle. VLM answer (if well-formed) replaces the whole row."""
    N = rows * cols
    reads, confs = list(ocr_reads), list(ocr_confs)
    cnt = {}
    for r in ocr_reads:
        cnt[r] = cnt.get(r, 0) + 1
    used = []
    for r in range(rows):
        sl = range(r * cols, (r + 1) * cols)
        unsure = any(ocr_confs[i] < conf_thr or not ocr_reads[i] or not ocr_reads[i].isdigit()
                     or int(ocr_reads[i]) >= N or cnt[ocr_reads[i]] > 1 for i in sl)
        if unsure and vlm_rows[r] is not None:
            for j, i in enumerate(sl):
                reads[i], confs[i] = vlm_rows[r][j], vlm_conf
            used.append(r)
    return reads, confs, used
