"""Minimal results viewer for the Hugging Face Space (runs on free CPU hardware)."""
import json
from pathlib import Path

import gradio as gr

ROOT = Path(__file__).parent
res = json.loads((ROOT / "results.json").read_text()) if (ROOT / "results.json").exists() else None
md = (ROOT / "results.md").read_text() if (ROOT / "results.md").exists() else "Results not uploaded yet."
readme = (ROOT / "README.md").read_text().split("---", 2)[-1]

with gr.Blocks(title="Repro: Learning Rate Matters (Table 7)") as demo:
    gr.Markdown("# Reproducing Table 7 of *Learning Rate Matters: Vanilla LoRA May Suffice* (arXiv 2602.04998)")
    if res:
        gr.Markdown(f"## Verdict: **{res['verdict'].upper()}**")
    if (ROOT / "lr_sweep.png").exists():
        gr.Image(str(ROOT / "lr_sweep.png"), show_label=False)
    with gr.Tab("Results table"):
        gr.Markdown(md)
    with gr.Tab("Write-up"):
        gr.Markdown(readme)

demo.launch()
