"""Gradio demo: multi-label chest X-ray screening with Grad-CAM and Grad-CAM++.

    python app/app.py --run-dir experiments/nih_demo_convnext_tiny

Needs <run-dir>/checkpoints/best.pt and <run-dir>/inference.json (written by scripts/evaluate.py).
Research prototype only: not a diagnosis.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import gradio as gr  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from src.data.transforms import build_transform, letterbox, to_tensor01  # noqa: E402
from src.explainability.gradcam import compute_cams  # noqa: E402
from src.explainability.overlay import overlay_heatmap  # noqa: E402
from src.training.checkpoint import load_model_for_inference  # noqa: E402
from src.utils.device import get_device  # noqa: E402

DISCLAIMER = (
    "**Experimental research prototype.** Not a medical device and not a diagnosis. Scores are model outputs "
    "calibrated on a research validation set, not clinically validated probabilities of disease. "
    "Heatmaps show regions that raised a score; they do not prove the model reasoned correctly. "
    "Any chest X-ray must be interpreted by a qualified clinician."
)


class Predictor:
    def __init__(self, run_dir: Path):
        self.device = get_device()
        self.model, state = load_model_for_inference(run_dir / "checkpoints" / "best.pt", map_location=self.device)
        self.model.to(self.device)
        info = json.loads((run_dir / "inference.json").read_text())
        self.classes = info["classes"]
        self.thr = np.array(info["thresholds"])
        self.temp = np.array(info["temperatures"])
        self.size = info["image_size"]
        self.tf = build_transform(False, mean=self.model.mean, std=self.model.std)
        self.model_name = f"{state['config']['model']['name']} ({state['config']['model'].get('weights', '')})"

    def to_gray(self, image) -> np.ndarray:
        img = np.asarray(image)
        if img.ndim == 3:
            img = cv2.cvtColor(img[..., :3].astype(np.uint8), cv2.COLOR_RGB2GRAY)
        if img.dtype != np.uint8:
            lo, hi = float(img.min()), float(img.max())
            img = ((img - lo) / (hi - lo + 1e-8) * 255).astype(np.uint8)
        return img

    def __call__(self, image):
        gray, _ = letterbox(self.to_gray(image), self.size)
        x = self.tf(to_tensor01(gray))[None].to(self.device)
        cams, logits = compute_cams(self.model, x)
        probs = 1 / (1 + np.exp(-logits[0].cpu().numpy() / self.temp))
        return gray, probs, {k: v[0].cpu().numpy() for k, v in cams.items()}


def build_ui(pred: Predictor, report_md: str):
    css = """
    .verdict {font-size: 1.6rem; font-weight: 700; padding: 18px 20px; border-radius: 10px; text-align: center;}
    .pos {background: #fde8e8; color: #9b1c1c; border: 2px solid #f8b4b4;}
    .neg {background: #e6f4ea; color: #1e6b34; border: 2px solid #a8dab5;}
    .chip {display: inline-block; margin: 4px 6px; padding: 6px 14px; border-radius: 999px; font-weight: 600;}
    .chip.on {background: #9b1c1c; color: white;} .chip.off {background: #eef0f2; color: #555;}
    """

    def verdict_html(detected: list[str]) -> str:
        if detected:
            names = " + ".join(detected)
            head = f'<div class="verdict pos">Detected: {names}</div>'
        else:
            head = '<div class="verdict neg">No finding detected (among the 3 classes)</div>'
        chips = "".join(
            f'<span class="chip {"on" if c in detected else "off"}">{c}: {"Detected" if c in detected else "Not detected"}</span>'
            for c in pred.classes)
        return head + f'<div style="text-align:center;margin-top:10px">{chips}</div>'

    def run(image):
        if image is None:
            return '<div class="verdict neg">Upload a chest X-ray first.</div>', [], [], []
        gray, probs, cams = pred(image)
        detected_idx = [int(c) for c in np.argsort(-probs) if probs[c] >= pred.thr[c]]
        detected = [pred.classes[c] for c in detected_idx]
        # Heatmaps for detected classes; if none, for the closest class so the image is still explained
        show = detected_idx or [int(np.argmax(probs / pred.thr))]
        disp = cv2.resize(gray, (448, 448), interpolation=cv2.INTER_LINEAR)
        g_cam = [(overlay_heatmap(disp, cams["gradcam"][c]),
                  pred.classes[c] if c in detected_idx else f"{pred.classes[c]} (closest, not detected)") for c in show]
        g_pp = [(overlay_heatmap(disp, cams["gradcampp"][c]),
                 pred.classes[c] if c in detected_idx else f"{pred.classes[c]} (closest, not detected)") for c in show]
        details = [[pred.classes[c], "Detected" if probs[c] >= pred.thr[c] else "Not detected",
                    round(float(probs[c]), 3), round(float(pred.thr[c]), 3)] for c in range(len(pred.classes))]
        return verdict_html(detected), g_cam, g_pp, details

    with gr.Blocks(title="Explainable Chest X-Ray Classifier", css=css) as demo:
        gr.Markdown("# Explainable chest X-ray classifier")
        gr.Markdown(f"Detects: **{', '.join(pred.classes)}** (an X-ray can have more than one). Model: {pred.model_name}")
        with gr.Tab("Analyse an image"):
            with gr.Row():
                with gr.Column(scale=1):
                    inp = gr.Image(label="Chest X-ray (PNG/JPG, frontal view)", type="numpy", image_mode="L")
                    btn = gr.Button("Analyse", variant="primary")
                with gr.Column(scale=1):
                    verdict = gr.HTML()
                    with gr.Accordion("Technical details (model scores and thresholds)", open=False):
                        table = gr.Dataframe(headers=["Finding", "Result", "Score", "Threshold"], interactive=False)
                        gr.Markdown("A finding is reported as detected when its score passes a per-class threshold chosen "
                                    "on validation data. Scores are not probabilities of disease.")
            gr.Markdown("### Where the model looked")
            with gr.Row():
                g1 = gr.Gallery(label="Grad-CAM", columns=3, height=380)
                g2 = gr.Gallery(label="Grad-CAM++", columns=3, height=380)
            btn.click(run, inputs=inp, outputs=[verdict, g1, g2, table])
        with gr.Tab("Model card and test results"):
            gr.Markdown(report_md or "Run scripts/evaluate.py to generate the test report.")
        gr.Markdown(DISCLAIMER)
    return demo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default="experiments/nih_demo_convnext_tiny")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--share", action="store_true")
    args = ap.parse_args()
    run_dir = Path(args.run_dir)
    if not run_dir.is_absolute():
        run_dir = ROOT / run_dir
    pred = Predictor(run_dir)
    report = run_dir / "eval" / "report.md"
    demo = build_ui(pred, report.read_text(encoding="utf-8") if report.exists() else "")
    demo.launch(server_name="127.0.0.1", server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
