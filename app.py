"""
app.py
------
Depth Vision — Simple & Clean
Run: python app.py
"""

import os
import sys
import tempfile
import traceback
from pathlib import Path

import cv2
import numpy as np
import gradio as gr
from PIL import Image

# ── Setup ─────────────────────────────────────────────────────
ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

import models as M

# ── Load models at startup ────────────────────────────────────
print("\n" + "="*50)
print("  DEPTH VISION — Loading Models")
print("="*50)

M.load_unet(str(ROOT / "checkpoints" / "model1_depth_estimator.pth"))
M.load_midas("DPT_Large")
M.load_yolo("yolov8m.pt")

print("="*50 + "\n")

# ── Session state ─────────────────────────────────────────────
_state = {
    "ensemble":    None,   # float32 [0,1]
    "max_depth_m": 10.0,
}

# ─────────────────────────────────────────────────────────────
#  MAIN ANALYSE
# ─────────────────────────────────────────────────────────────

def analyse(image, max_depth_m, conf_thresh, cmap_name):
    if image is None:
        return None, None, None, None, "⚠️ Please upload an image first."

    try:
        # Save temp file for YOLO
        img_rgb = np.array(Image.fromarray(image).convert("RGB"))
        tmp = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False)
        Image.fromarray(img_rgb).save(tmp.name, quality=95)
        tmp.close()

        _state["max_depth_m"] = max_depth_m

        d1_img, d2_img, ens_img, annotated, dets, ens = M.run(
            img_rgb, tmp.name, max_depth_m, conf_thresh, cmap_name
        )

        _state["ensemble"] = ens

        # Build results text
        if dets:
            lines = [f"{'#':<3} {'Object':<16} {'Distance':>10}  {'Risk':<10}  {'Conf':>5}"]
            lines.append("-" * 52)
            for i, d in enumerate(sorted(dets, key=lambda x: x["dist_m"])):
                risk  = M._risk(d["dist_m"])
                emoji = {"CRITICAL":"🔴","WARNING":"🟡","CAUTION":"🟠","SAFE":"🟢"}[risk]
                lines.append(
                    f"{i+1:<3} {d['class']:<16} {d['dist_m']:>8.2f} m"
                    f"  {emoji} {risk:<8}  {d['conf']*100:>4.0f}%"
                )
            lines.append("-" * 52)
            lines.append(f"Total: {len(dets)} object(s) detected")
            nearest = min(dets, key=lambda x: x["dist_m"])
            lines.append(f"Nearest: {nearest['class']} at {nearest['dist_m']:.2f} m")
            result_text = "\n".join(lines)
        else:
            result_text = "No objects detected.\nTry lowering the confidence threshold."

        try:
            os.unlink(tmp.name)
        except Exception:
            pass

        return d1_img, ens_img, annotated, result_text, "✅ Analysis complete!"

    except Exception as e:
        traceback.print_exc()
        return None, None, None, "", f"❌ Error: {e}"


# ─────────────────────────────────────────────────────────────
#  CLICK TO MEASURE
# ─────────────────────────────────────────────────────────────

def on_image_click(evt: gr.SelectData):
    ens = _state.get("ensemble")
    if ens is None:
        return "⚠️ Run analysis first, then click on the depth map."

    x, y    = evt.index[0], evt.index[1]
    dist_m  = M.pixel_depth(ens, x, y, _state["max_depth_m"])
    risk    = M._risk(dist_m)
    emoji   = {"CRITICAL":"🔴","WARNING":"🟡","CAUTION":"🟠","SAFE":"🟢"}[risk]

    return (
        f"📍 Pixel ({x}, {y})\n"
        f"━━━━━━━━━━━━━━━━━━━\n"
        f"Distance : {dist_m:.3f} m\n"
        f"Risk     : {emoji} {risk}\n"
        f"━━━━━━━━━━━━━━━━━━━\n"
        f"(depth normalised: {dist_m / _state['max_depth_m']:.4f})"
    )


# ─────────────────────────────────────────────────────────────
#  CSS
# ─────────────────────────────────────────────────────────────

CSS = """
/* Fonts */
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

/* Base */
body, .gradio-container {
    background: #0f1117 !important;
    font-family: 'Space Grotesk', sans-serif !important;
}

/* Header */
.app-header {
    background: linear-gradient(135deg, #1a1f2e 0%, #0f1117 100%);
    border: 1px solid #2a2d3e;
    border-radius: 14px;
    padding: 28px 36px;
    margin-bottom: 20px;
    text-align: center;
}
.app-title {
    font-size: 2.4rem;
    font-weight: 700;
    background: linear-gradient(135deg, #60a5fa, #34d399);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin: 0;
    letter-spacing: 1px;
}
.app-sub {
    color: #6b7280;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.85rem;
    margin-top: 6px;
}

/* Cards */
.card {
    background: #1a1f2e;
    border: 1px solid #2a2d3e;
    border-radius: 12px;
    padding: 20px;
}

/* Labels */
.gr-block .gr-box label span,
.gradio-container label span {
    color: #93c5fd !important;
    font-weight: 600 !important;
    font-size: 0.88rem !important;
    text-transform: uppercase;
    letter-spacing: 0.8px;
}

/* Analyse button */
#analyse-btn {
    background: linear-gradient(135deg, #3b82f6, #1d4ed8) !important;
    border: none !important;
    border-radius: 10px !important;
    font-family: 'Space Grotesk', sans-serif !important;
    font-size: 1.1rem !important;
    font-weight: 700 !important;
    letter-spacing: 1px !important;
    color: white !important;
    box-shadow: 0 4px 16px rgba(59,130,246,0.4) !important;
    transition: all 0.2s !important;
}
#analyse-btn:hover {
    opacity: 0.88 !important;
    transform: translateY(-1px) !important;
}

/* Result textbox */
#result-box textarea {
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 0.88rem !important;
    background: #0d1117 !important;
    color: #e2e8f0 !important;
    border: 1px solid #2a2d3e !important;
    border-radius: 10px !important;
    line-height: 1.7 !important;
}

/* Click output */
#click-box textarea {
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 0.95rem !important;
    background: #0d1117 !important;
    color: #34d399 !important;
    border: 1px solid #2a2d3e !important;
    border-radius: 10px !important;
    line-height: 1.8 !important;
    font-weight: 500 !important;
}

/* Status */
#status-box textarea {
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 0.82rem !important;
    background: #0d1117 !important;
    color: #6b7280 !important;
    border: 1px solid #2a2d3e !important;
    border-radius: 8px !important;
}

/* Image outputs */
.image-output img {
    border-radius: 10px !important;
    border: 1px solid #2a2d3e !important;
}

/* Sliders */
input[type=range] { accent-color: #3b82f6 !important; }

/* Dropdowns */
.gr-dropdown {
    background: #1a1f2e !important;
    border: 1px solid #2a2d3e !important;
    color: #e2e8f0 !important;
    border-radius: 8px !important;
}

/* Upload */
.gr-file-upload {
    border: 2px dashed #2a2d3e !important;
    background: #1a1f2e !important;
    border-radius: 12px !important;
}
.gr-file-upload:hover {
    border-color: #3b82f6 !important;
}

/* Footer */
.app-footer {
    text-align: center;
    color: #374151;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.75rem;
    padding: 20px 0 8px;
    border-top: 1px solid #1a1f2e;
    margin-top: 24px;
}

/* Scrollbar */
::-webkit-scrollbar { width: 5px; }
::-webkit-scrollbar-track { background: #0f1117; }
::-webkit-scrollbar-thumb { background: #2a2d3e; border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: #3b82f6; }

/* Tab styles */
.tab-nav button {
    font-family: 'Space Grotesk', sans-serif !important;
    font-weight: 600 !important;
    color: #6b7280 !important;
    font-size: 0.92rem !important;
}
.tab-nav button.selected {
    color: #60a5fa !important;
    border-bottom: 2px solid #3b82f6 !important;
}

/* Checkbox */
.gr-checkbox label span { text-transform: none !important; }

/* Block backgrounds */
.gr-panel, .gr-box, .gr-form {
    background: #1a1f2e !important;
    border: 1px solid #2a2d3e !important;
    border-radius: 12px !important;
}
"""

# ─────────────────────────────────────────────────────────────
#  UI
# ─────────────────────────────────────────────────────────────

CMAPS = ["plasma", "inferno", "magma", "viridis", "turbo", "jet"]

HEADER = """
<div class="app-header">
  <div class="app-title">🔭 DEPTH VISION</div>
  <div class="app-sub">
    Upload an image &nbsp;·&nbsp; Get depth maps &nbsp;·&nbsp;
    Detect objects &nbsp;·&nbsp; Measure distances
  </div>
</div>
"""

FOOTER = """
<div class="app-footer">
  Depth Vision &nbsp;·&nbsp; U-Net ResNet-50 + MiDaS DPT + YOLOv8
</div>
"""

HOWTO = """
**How to use:**
1. Upload any image
2. Adjust settings if needed
3. Click **ANALYSE**
4. Click anywhere on the **Ensemble Depth** map to measure distance at that pixel
"""


def build_app():
    with gr.Blocks(css=CSS, title="Depth Vision") as demo:

        # ── Header ────────────────────────────────────────────
        gr.HTML(HEADER)

        # ── Main layout ───────────────────────────────────────
        with gr.Row(equal_height=False):

            # LEFT — Upload + Settings
            with gr.Column(scale=1, min_width=280):

                image_input = gr.Image(
                    label="Upload Image",
                    type="numpy",
                    height=260,
                )

                gr.Markdown(HOWTO)

                with gr.Accordion("⚙️ Settings", open=True):
                    max_depth = gr.Slider(
                        1.0, 50.0, value=10.0, step=0.5,
                        label="Max Scene Depth (metres)",
                    )
                    conf_slider = gr.Slider(
                        0.05, 0.90, value=0.30, step=0.05,
                        label="Detection Confidence",
                    )
                    cmap_drop = gr.Dropdown(
                        choices=CMAPS, value="plasma",
                        label="Depth Colourmap",
                    )

                analyse_btn = gr.Button(
                    "🔍  ANALYSE IMAGE",
                    variant="primary",
                    elem_id="analyse-btn",
                )

                status_out = gr.Textbox(
                    label="Status",
                    interactive=False,
                    lines=1,
                    elem_id="status-box",
                )

                # Click-to-measure output
                gr.Markdown("### 📍 Click-to-Measure")
                gr.Markdown(
                    "<span style='color:#6b7280; font-size:0.82rem;'>"
                    "Click on the Ensemble depth map (right) to measure distance.</span>"
                )
                click_out = gr.Textbox(
                    label="Pixel Depth",
                    interactive=False,
                    lines=7,
                    elem_id="click-box",
                )

            # RIGHT — Outputs
            with gr.Column(scale=3):

                with gr.Tabs():

                    # Tab 1: Depth Maps
                    with gr.TabItem("🗺️ Depth Maps"):
                        with gr.Row():
                            out_d1 = gr.Image(
                                label="Model 1 — U-Net Depth",
                                elem_classes=["image-output"],
                            )
                            out_ens = gr.Image(
                                label="Ensemble Depth (click to measure)",
                                elem_classes=["image-output"],
                                interactive=True,
                            )
                        gr.HTML("""
                        <div style="text-align:center; color:#4b5563;
                            font-family:'JetBrains Mono',monospace; font-size:0.78rem;
                            padding:6px 0;">
                            🔵 Bright = Close &nbsp;&nbsp;|&nbsp;&nbsp;
                            🟣 Dark = Far &nbsp;&nbsp;|&nbsp;&nbsp;
                            Click ensemble map to measure any pixel
                        </div>
                        """)

                    # Tab 2: Detection
                    with gr.TabItem("🎯 Detection"):
                        out_canvas = gr.Image(
                            label="Objects + Distances",
                            elem_classes=["image-output"],
                            height=500,
                        )
                        gr.HTML("""
                        <div style="display:flex; gap:20px; padding:10px 0;
                            font-family:'JetBrains Mono',monospace; font-size:0.8rem;">
                          <span style="color:#ef4444;">🔴 Critical (&lt;1m)</span>
                          <span style="color:#eab308;">🟡 Warning (&lt;2.5m)</span>
                          <span style="color:#f97316;">🟠 Caution (&lt;5m)</span>
                          <span style="color:#22c55e;">🟢 Safe (&gt;5m)</span>
                        </div>
                        """)

                    # Tab 3: Results Table
                    with gr.TabItem("📊 Results"):
                        result_out = gr.Textbox(
                            label="Detection Results",
                            interactive=False,
                            lines=20,
                            elem_id="result-box",
                        )

        # ── Footer ────────────────────────────────────────────
        gr.HTML(FOOTER)

        # ── Events ───────────────────────────────────────────

        # Analyse on button click
        analyse_btn.click(
            fn=analyse,
            inputs=[image_input, max_depth, conf_slider, cmap_drop],
            outputs=[out_d1, out_ens, out_canvas, result_out, status_out],
        )

        # Also analyse when image is uploaded
        image_input.upload(
            fn=analyse,
            inputs=[image_input, max_depth, conf_slider, cmap_drop],
            outputs=[out_d1, out_ens, out_canvas, result_out, status_out],
        )

        # Click-to-measure on ensemble image
        out_ens.select(
            fn=on_image_click,
            inputs=[],
            outputs=[click_out],
        )

    return demo


# ─────────────────────────────────────────────────────────────
#  ENTRY POINT
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    app = build_app()
    app.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        show_error=True,
    )
