"""The frozen CLIP model of the pipeline (common.CLIP_MODEL / CLIP_WEIGHTS), on the Apple GPU when there is one."""
import numpy as np
import open_clip
import torch

from common import CLIP_MODEL, CLIP_WEIGHTS

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


class Clip:
    def __init__(self):
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            CLIP_MODEL, pretrained=CLIP_WEIGHTS, device=DEVICE)
        self.model.eval()
        self.tokenizer = open_clip.get_tokenizer(CLIP_MODEL)  # cuts every text at 77 tokens

    @torch.no_grad()
    def texts(self, texts, batch=128):
        out = []
        for i in range(0, len(texts), batch):
            f = self.model.encode_text(self.tokenizer(texts[i:i + batch]).to(DEVICE)).float()
            out.append((f / f.norm(dim=-1, keepdim=True)).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, self.model.text_projection.shape[1]))

    @torch.no_grad()
    def images(self, pil_images):
        x = torch.stack([self.preprocess(im.convert("RGB")) for im in pil_images]).to(DEVICE)
        f = self.model.encode_image(x).float()
        return (f / f.norm(dim=-1, keepdim=True)).cpu().numpy()

    def used_text(self, text):
        """(the words of a text the encoder sees, in their own case; the text's full length in tokens).
        77 tokens, 2 of them the start and end markers."""
        out = []
        for word in text.split(" "):
            if len(self.tokenizer.encode(" ".join(out + [word]))) > 75:
                break
            out.append(word)
        return " ".join(out), len(self.tokenizer.encode(text)) + 2
