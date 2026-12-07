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
    def run(image):
        if image is None:
            return None, [], [], "Upload a chest X-ray first."
        gray, probs, cams = pred(image)
        order = np.argsort(-(probs - pred.thr))
        table, gal_cam, gal_pp = [], [], []
        for c in order:
            name = pred.classes[c]
            call = "POSITIVE" if probs[c] >= pred.thr[c] else "negative"
            table.append([name, round(float(probs[c]), 3), round(float(pred.thr[c]), 3), call])
            disp = cv2.resize(gray, (448, 448), interpolation=cv2.INTER_LINEAR)
            gal_cam.append((overlay_heatmap(disp, cams["gradcam"][c]), f"{name}: {probs[c]:.2f} ({call})"))
            gal_pp.append((overlay_heatmap(disp, cams["gradcampp"][c]), f"{name}: {probs[c]:.2f} ({call})"))
        pos = [r[0] for r in table if r[3] == "POSITIVE"]
        summary = (f"Findings above threshold: **{', '.join(pos)}**" if pos else "No finding above its threshold.") + \
            "\n\nThresholds were chosen on validation data (max F1). " + DISCLAIMER
        return table, gal_cam, gal_pp, summary

    with gr.Blocks(title="Explainable Chest X-Ray Classifier") as demo:
        gr.Markdown("# Explainable multi-label chest X-ray classifier")
        gr.Markdown(f"Model: {pred.model_name} · Classes: {', '.join(pred.classes)}")
        gr.Markdown(DISCLAIMER)
        with gr.Tab("Analyse an image"):
            with gr.Row():
                with gr.Column(scale=1):
                    inp = gr.Image(label="Chest X-ray (PNG/JPG, frontal view)", type="numpy", image_mode="L")
                    btn = gr.Button("Analyse", variant="primary")
                with gr.Column(scale=1):
                    table = gr.Dataframe(headers=["Finding", "Score", "Threshold", "Call"], label="Per-class results",
                                         interactive=False)
                    summary = gr.Markdown()
            with gr.Row():
                g1 = gr.Gallery(label="Grad-CAM (one map per class)", columns=3, height=360)
                g2 = gr.Gallery(label="Grad-CAM++ (one map per class)", columns=3, height=360)
            btn.click(run, inputs=inp, outputs=[table, g1, g2, summary])
        with gr.Tab("Model card and test results"):
            gr.Markdown(report_md or "Run scripts/evaluate.py to generate the test report.")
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
