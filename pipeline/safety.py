"""Image scores for the content filter (content_filter.py): nudity and children.

  nsfw   Falconsai/nsfw_image_detection (ViT, Apache-2.0): the probability of its "nsfw" class
  child  OWLv2 (google/owlv2-base-patch16-ensemble, Apache-2.0; the motif detector of motifs.py) with
         CHILD_QUERIES: the best box score, 0 when no box reaches 0.05

Calibrated on the 5,623 Commons pool images and Gemini picks (8 December 2026); the thresholds are in
content_filter.py.
"""
import torch
from transformers import Owlv2ForObjectDetection, Owlv2Processor, pipeline

from clip_model import DEVICE
from motifs import OWL

NSFW = "Falconsai/nsfw_image_detection"
CHILD_QUERIES = ["a child", "a baby", "a toddler", "a young girl", "a young boy"]


class Safety:
    def __init__(self, owl=None):
        """owl: (processor, model) to share with motifs.Motifs; loaded here when not given."""
        self.nsfw = pipeline("image-classification", model=NSFW, device=DEVICE)
        self.processor, self.owl = owl or (Owlv2Processor.from_pretrained(OWL),
                                           Owlv2ForObjectDetection.from_pretrained(OWL).to(DEVICE).eval())

    @torch.no_grad()
    def __call__(self, image):
        """(nsfw, child) for one PIL image."""
        im = image.convert("RGB")
        nsfw = next(o["score"] for o in self.nsfw(im, top_k=2) if o["label"] == "nsfw")
        inputs = self.processor(text=[CHILD_QUERIES], images=im, return_tensors="pt",
                                padding="max_length", truncation=True).to(DEVICE)
        res = self.processor.post_process_grounded_object_detection(
            self.owl(**inputs), threshold=0.05, target_sizes=torch.tensor([[max(im.size)] * 2]))[0]
        return round(float(nsfw), 4), round(max(res["scores"].tolist(), default=0.0), 4)
