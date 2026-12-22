"""The mean image according to Stable Diffusion 1.5, the kind of model Steyerl writes about.

text     average the text encodings of the museum's descriptions of the chosen works, then draw that average
picture  give the model the plain average picture and let it draw what it sees there

    python tools/sd_means.py          writes the stored pictures to web/data/sd
"""
import io, json, os, sys, warnings
from pathlib import Path

warnings.filterwarnings("ignore")
if os.environ.get("WHOSE_MEAN_PACKAGES"):  # extra folder of installed packages, if diffusers lives elsewhere
    sys.path.append(os.environ["WHOSE_MEAN_PACKAGES"])

import numpy as np
import torch
from diffusers import AutoencoderKL, DDIMScheduler, UNet2DConditionModel
from PIL import Image
from transformers import CLIPTextModel, CLIPTokenizer

MODEL = "stable-diffusion-v1-5/stable-diffusion-v1-5"
DATA = Path(__file__).resolve().parents[1] / "web" / "data"
DEV, HALF = "cuda", torch.float16


class SDMean:
    def __init__(self, works):
        part = lambda cls, name: cls.from_pretrained(MODEL, subfolder=name, torch_dtype=HALF, local_files_only=True).to(DEV).eval()
        self.works = works
        self.tok = CLIPTokenizer.from_pretrained(MODEL, subfolder="tokenizer", local_files_only=True)
        self.text, self.unet, self.vae = part(CLIPTextModel, "text_encoder"), part(UNet2DConditionModel, "unet"), part(AutoencoderKL, "vae")
        self.sched = DDIMScheduler.from_pretrained(MODEL, subfolder="scheduler", local_files_only=True)
        said = [(w["text"] or f"{w['title']}, {w['kind']}").replace("The image shows ", "") for w in works]
        self.codes = torch.cat([self.encode(said[i:i + 128]) for i in range(0, len(said), 128)])
        self.size = self.codes.float().norm(dim=-1).mean(0)[None, :, None]
        self.empty = self.encode([""])
        tiles = []
        for s in range(-(-len(works) // 100)):
            a = np.asarray(Image.open(DATA / f"128-{s}.jpg").convert("RGB"))
            tiles.append(a.reshape(a.shape[0] // 128, 128, 10, 128, 3).swapaxes(1, 2).reshape(-1, 128, 128, 3))
        self.tiles = np.concatenate(tiles)[:len(works)]

    @torch.inference_mode()
    def encode(self, texts):
        ids = self.tok(texts, padding="max_length", max_length=77, truncation=True, return_tensors="pt").input_ids.to(DEV)
        return self.text(ids)[0]

    @torch.inference_mode()
    def draw(self, ids, seed, source, steps=25):
        noise = torch.randn(1, 4, 64, 64, generator=torch.Generator().manual_seed(seed)).to(DEV, HALF)
        self.sched.set_timesteps(steps)
        if source == "text":
            m = self.codes[ids].float().mean(0, keepdim=True)
            m = (m / m.norm(dim=-1, keepdim=True) * self.size).to(HALF)  # an average is shorter than what it averages
            x, times, guide = noise, self.sched.timesteps, 7.5
        else:
            pic = torch.from_numpy(self.tiles[ids].astype(np.float32).mean(0))[None].permute(0, 3, 1, 2) / 127.5 - 1
            pic = torch.nn.functional.interpolate(pic, size=(512, 512), mode="bicubic").clamp(-1, 1).to(DEV, HALF)
            z = self.vae.encode(pic).latent_dist.mean * self.vae.config.scaling_factor
            times, guide, m = self.sched.timesteps[steps // 10:], 1, self.empty
            x = self.sched.add_noise(z, noise, times[:1])
        both = torch.cat([self.empty, m])
        for t in times:
            a, b = self.unet(torch.cat([x, x]), t, both).sample.chunk(2)
            x = self.sched.step(a + guide * (b - a), t, x).prev_sample
        out = self.vae.decode(x / self.vae.config.scaling_factor).sample[0].float()
        return Image.fromarray(((out / 2 + .5).clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8))

    def webp(self, ids, seed, source):
        buffer = io.BytesIO()
        self.draw(ids, seed, source).save(buffer, "WEBP", quality=84)
        return buffer.getvalue()


def groups(works):
    pick = lambda test: [i for i, w in enumerate(works) if test(w)]
    return {"all": pick(lambda w: True), **{k.lower(): pick(lambda w: w["kind"] == k) for k in ("Print", "Drawing", "Painting", "Photograph")},
            "rosenwald": pick(lambda w: w["donor"] == "Rosenwald"), "without-rosenwald": pick(lambda w: w["donor"] != "Rosenwald")}


if __name__ == "__main__":
    works = json.loads((DATA / "works.json").read_text(encoding="utf-8"))
    model = SDMean(works)
    for name, ids in groups(works).items():
        for source in ("text", "picture"):
            for seed in range(4):
                target = DATA / "sd" / f"{name}-{source}-{seed}.webp"
                if not target.exists():
                    target.write_bytes(model.webp(ids, seed, source))
        print(name, len(ids), flush=True)
