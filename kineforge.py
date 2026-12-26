# Copyright 2026 Brightforge Software Oy. KineForge Open Weights License 1.0, see LICENSE.
# SPDX-License-Identifier: LicenseRef-KineForge-Open-Weights-1.0
"""KineForge 2.1, a small vision-language-action model: one picture and one sentence in, a walking direction out.

    from kineforge import VLA
    model = VLA("kineforge-2.1")                     # or "kineforge-2.1-scout"; weights come from Hugging Face
    turn, meters, sure = model(picture, "it is too dark, turn on the light")

`picture` is a 256 x 256 RGB array of uint8 with an 80 degree field of view.
`turn` is in radians to the left, `meters` is the distance, `sure` goes from 0 to 1.
"""
import json
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file
from transformers import AutoTokenizer, Qwen3VLConfig, Qwen3VLModel

HERE = Path(__file__).resolve().parent
SIDE, GRID, WORDS, WIDTH = 256, 8, 18, 96            # picture size, patches per side, longest sentence, our width
FOCAL = (GRID / 2) / np.tan(np.radians(40))          # focal length of an 80 degree camera, in patches
IMAGE, PAD, SEE_START, SEE_END = 151655, 151643, 151652, 151653
LAYERS = 16                                          # the last 12 language layers are not used


class Block(nn.Module):
    """One look: `query` asks, `memory` answers."""

    def __init__(self, d):
        super().__init__()
        self.a, self.b, self.c = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.x = nn.MultiheadAttention(d, 4, batch_first=True)
        self.f = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(0.0), nn.Linear(2 * d, d))

    def forward(self, query, memory):
        memory = self.b(memory)
        query = query + self.x(self.a(query), memory, memory, need_weights=False)[0]
        return query + self.f(self.c(query))


class Pointer(nn.Module):
    """Our pointer, the only trained part in this repo: 595,332 numbers."""

    def __init__(self, d=WIDTH, borrowed=2048):
        super().__init__()
        self.eye = nn.Sequential(nn.LayerNorm(borrowed), nn.Linear(borrowed, d))
        self.word = nn.Sequential(nn.LayerNorm(borrowed), nn.Linear(borrowed, d))
        self.pos = nn.Parameter(torch.zeros(1, GRID * GRID, d))
        self.ask = nn.Linear(d, 1)
        self.see, self.read = Block(d), Block(d)
        self.null = nn.Parameter(torch.zeros(1, 1, d))           # "it is not in the picture"
        self.key, self.q = nn.Linear(d, d), nn.Linear(d, d)
        self.out = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, 3))

    def forward(self, eye, word, mask):
        words, patches = self.word(word), self.eye(eye) + self.pos
        weight = self.ask(words)[..., 0].masked_fill(~mask, -1e4).softmax(1)
        wish = weight[:, None] @ words
        patches = self.see(patches, wish)
        wish = self.read(wish, patches)

        # Which patch answers the wish? The extra slot means "none of them".
        slots = torch.cat([patches, self.null.expand(len(patches), -1, -1)], 1)
        score = (self.key(slots) @ self.q(wish).transpose(1, 2))[..., 0] / WIDTH**0.5
        n = GRID * GRID
        best, cell = score[:, :n].argmax(1), torch.arange(n, device=score.device)[None]
        far = ((cell // GRID - best[:, None] // GRID).abs() > 1) | ((cell % GRID - best[:, None] % GRID).abs() > 1)
        spot = score[:, :n].masked_fill(far, -1e4).softmax(1)    # two bright spots: keep the brighter one

        fine = self.out(torch.cat([(spot[:, None] @ patches)[:, 0], wish[:, 0]], 1))
        middle = torch.arange(GRID, device=score.device) + 0.5
        column = (spot.view(-1, GRID, GRID).sum(1) * middle).sum(1) + torch.tanh(fine[:, 0])
        turn = -torch.atan((column - GRID / 2) / FOCAL) + 0.3 * torch.tanh(fine[:, 1])
        meters = F.softplus(fine[:, 2] + 2)
        return turn, meters, score.softmax(1)[:, :n].max(1).values


def borrow_qwen(base):
    net = Qwen3VLModel.from_pretrained(base, dtype=torch.float16)
    net.language_model.layers = net.language_model.layers[:LAYERS]
    return net


def borrow_groot(base, prefix="backbone.model.model."):
    """GR00T N1.7 keeps a Qwen3-VL-shaped half inside. We read only that half, the action head is never loaded."""
    folder = Path(base)
    if not folder.exists():
        from huggingface_hub import snapshot_download
        folder = Path(snapshot_download(base, allow_patterns=["model-00001-of-*.safetensors", "LICENSE", "NOTICE"]))
    config = Qwen3VLConfig(
        text_config=dict(
            vocab_size=151936, hidden_size=2048, intermediate_size=6144, num_hidden_layers=LAYERS,
            num_attention_heads=16, num_key_value_heads=8, head_dim=128, max_position_embeddings=262144, rms_norm_eps=1e-6,
            rope_parameters=dict(rope_type="default", rope_theta=5e6, mrope_section=[24, 20, 20], mrope_interleaved=True)),
        vision_config=dict(
            depth=24, hidden_size=1024, intermediate_size=4096, num_heads=16, patch_size=16, spatial_merge_size=2,
            temporal_patch_size=2, out_hidden_size=2048, num_position_embeddings=2304,
            deepstack_visual_indexes=[5, 11, 17], hidden_act="gelu_pytorch_tanh"),
        image_token_id=IMAGE, vision_start_token_id=SEE_START, vision_end_token_id=SEE_END)
    net = Qwen3VLModel._from_config(config, dtype=torch.float16)
    own, seen = dict(net.named_parameters()), set()
    for file in sorted(folder.glob("model-00001-of-*.safetensors")):
        with safe_open(str(file), "pt") as weights:
            for name in weights.keys():
                short = name[len(prefix):]
                if name.startswith(prefix) and short in own:
                    own[short].data.copy_(weights.get_tensor(name))
                    seen.add(short)
    missing = sorted(set(own) - seen)
    if missing:
        raise RuntimeError(f"{len(missing)} tensors were not found in {folder}, for example {missing[0]}")
    return net


class VLA:
    def __init__(self, name="kineforge-2.1", base=None, weights=None, device=None, tokenizer=None, config=None):
        if weights is None:
            from huggingface_hub import snapshot_download
            repo = {"kineforge-2.1": "KineForge-2.1-Ranger", "kineforge-2.1-ranger": "KineForge-2.1-Ranger", "kineforge-2.1-scout": "KineForge-2.1-Scout"}[name]
            folder = Path(snapshot_download(f"KineforgeLab/{repo}", allow_patterns=["config.json", "*.safetensors"]))
            weights, config = folder / "kineforge.safetensors", folder / "config.json"
        config = json.loads(Path(config).read_text())
        base = str(base or config["base_model"])
        self.device = device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
        net = borrow_groot(base) if config["backbone"] == "groot" else borrow_qwen(base)
        self.net = net.to(self.device).eval().requires_grad_(False)
        self.pointer = Pointer()
        self.pointer.load_state_dict(load_file(str(weights)))
        self.pointer = self.pointer.to(self.device).eval()
        self.tok = AutoTokenizer.from_pretrained(tokenizer or (base if config["backbone"] == "qwen" else config["tokenizer"]))
        self.head = self._ids("<|im_start|>user\n") + [SEE_START]
        self.tail = self._ids("<|im_end|>\n")

    def _ids(self, text):
        return self.tok(text, add_special_tokens=False).input_ids

    def _patches(self, picture):
        g = SIDE // 16
        x = (torch.as_tensor(picture.copy()).float() / 127.5 - 1).permute(2, 0, 1)
        x = x.reshape(3, g // 2, 2, 16, g // 2, 2, 16).permute(1, 4, 2, 5, 0, 3, 6)      # neighbors stay together
        return x.unsqueeze(5).expand(-1, -1, -1, -1, -1, 2, -1, -1).reshape(g * g, -1), torch.tensor([[1, g, g]])

    @torch.no_grad()
    def __call__(self, picture, say):
        if picture.shape != (SIDE, SIDE, 3) or picture.dtype != np.uint8:
            raise ValueError("need one 256 x 256 RGB picture of uint8")
        words = self._ids(re.sub(r"[^\w\s]", "", say.lower()))[:WORDS]
        n = GRID * GRID
        row = self.head + [IMAGE] * n + [SEE_END] + words + self.tail
        ids = torch.full((1, len(self.head) + n + 1 + WORDS + len(self.tail)), PAD)
        ids[0, : len(row)] = torch.tensor(row)
        mask = torch.zeros_like(ids)
        mask[0, : len(row)] = 1
        pixels, grid = self._patches(picture)
        d = self.device
        h = self.net(input_ids=ids.to(d), attention_mask=mask.to(d), pixel_values=pixels.to(d).half(), image_grid_thw=grid.to(d),
                     mm_token_type_ids=(ids == IMAGE).long().to(d), use_cache=False).last_hidden_state.float()
        see, read = len(self.head), len(self.head) + n + 1
        known = (torch.arange(WORDS)[None] < len(words)).to(d)
        turn, meters, sure = self.pointer(h[:, see : see + n], h[:, read : read + WORDS], known)
        return float(turn), float(meters), float(sure)
