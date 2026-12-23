import gradio as gr
import numpy as np
from pathlib import Path

from src.forensic import analyze_image
from src.model_backend import MODEL_FILENAMES, ModelBackend, discover_model, validate_model_file


MODELS_DIR = Path("models")
_backend = None
_backend_note = ""
FAKE_THRESHOLD = 0.62


def _get_backend():
    global _backend, _backend_note
    if _backend is not None:
        return _backend, _backend_note

    model_path = discover_model(MODELS_DIR)
    if model_path is None:
        bad_files = []
        for name in MODEL_FILENAMES:
            p = MODELS_DIR / name
            is_valid, reason = validate_model_file(p)
            if p.exists() and p.is_file() and not is_valid:
                bad_files.append(f"{name} [{reason}]")
        _backend = None
        if bad_files:
            _backend_note = (
                "Backend: Forensic fallback (model file found but invalid/too small). "
                f"Detected: {', '.join(bad_files)}"
            )
        else:
            _backend_note = "Backend: Forensic fallback (no pretrained model found in models/)"
        return _backend, _backend_note

    try:
        _backend = ModelBackend(model_path)
        _backend_note = f"Using pretrained model: {model_path.name}"
    except Exception as exc:
        _backend = None
        _backend_note = f"Backend fallback due to model load error: {type(exc).__name__}"
    return _backend, _backend_note


def infer(image: np.ndarray):
    if image is None:
        return "No image provided.", None, gr.update(interactive=False)

    backend, backend_note = _get_backend()
    if backend is None:
        text = (
            "Model-only mode enabled.\n"
            "Valid pretrained model is required.\n"
            "Place one file in models/:\n"
            "- deepfake_model.onnx (recommended)\n"
            "- or deepfake_model.keras\n"
            "- or deepfake_model.h5\n"
            "- or deepfake_model.pt (TorchScript)\n"
            "- or deepfake_mode.onnx (accepted alias)\n"
            f"{backend_note}"
        )
        return text, None, gr.update(interactive=True)

    pred = backend.predict(image)
    model_p_fake = float(np.clip(pred.p_fake, 0.0, 1.0))
    result = analyze_image(image)
    forensic_p_fake = float(np.clip(result["p_fake"], 0.0, 1.0))

    # Conservative fusion to reduce false "Real -> Fake" decisions.
    p_fake = float(np.clip(0.65 * model_p_fake + 0.35 * forensic_p_fake, 0.0, 1.0))
    if result["label"] == "Real" and float(result["confidence"]) >= 0.85 and model_p_fake < 0.80:
        p_fake = min(p_fake, 0.45)

    p_real = 1.0 - p_fake
    label = "Fake" if p_fake >= FAKE_THRESHOLD else "Real"
    active_note = f"{backend_note} | {pred.backend_note}"

    confidence = p_fake if label == "Fake" else p_real

    if confidence >= 0.75:
        reliability = "High"
    elif confidence >= 0.65:
        reliability = "Medium"
    else:
        reliability = "Low"

    note = (
        "Note: Single-image forensic detection is probabilistic. "
        "Use this as screening evidence, not final legal proof."
    )

    text = (
        f"Prediction: {label}\n"
        f"Confidence: {confidence:.2%}\n"
        f"Reliability: {reliability}\n"
        f"P(real): {p_real:.4f}\n"
        f"P(fake): {p_fake:.4f}\n"
        f"Model P(fake): {model_p_fake:.4f}\n"
        f"Forensic P(fake): {forensic_p_fake:.4f}\n"
        f"Decision threshold (Fake): {FAKE_THRESHOLD:.2f}\n"
        f"ELA score: {result['ela_score']:.4f}\n"
        f"Block artifacts: {result['block_score']:.4f}\n"
        f"Noise inconsistency: {result['noise_score']:.4f}\n"
        f"{active_note}\n"
        f"{note}"
    )
    return text, result["heatmap_rgb"], gr.update(interactive=True)


def clear_all():
    return None, "", None, gr.update(interactive=False)


with gr.Blocks(title="Deep Fake Image Detection (Single Image)") as demo:
    gr.Markdown(
        "## Deep Fake Image Detection (Single Image)\n"
        "Upload one image to classify as Real/Fake with forensic heatmap."
    )

    image_in = gr.Image(type="numpy", label="Image To Check")
    submit_btn = gr.Button("Submit", variant="primary", elem_id="run_btn")
    clear_btn = gr.Button("Clear", elem_id="clear_btn", interactive=False)
    result_out = gr.Textbox(label="Result")
    heatmap_out = gr.Image(type="numpy", label="Forensic Heatmap")

    submit_btn.click(
        fn=infer,
        inputs=[image_in],
        outputs=[result_out, heatmap_out, clear_btn],
    )
    clear_btn.click(
        fn=clear_all,
        inputs=[],
        outputs=[image_in, result_out, heatmap_out, clear_btn],
    )

    demo.load(
        fn=None,
        js="""
() => {
  if (window.__df_enter_bound) return;
  window.__df_enter_bound = true;
  document.addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      const submit = document.getElementById("run_btn");
      const clear = document.getElementById("clear_btn");
      const result = document.querySelector("textarea");
      if (clear && !clear.disabled && result && result.value.trim().length > 0) {
        e.preventDefault();
        clear.click();
      } else if (submit) {
        e.preventDefault();
        submit.click();
      }
    }
  });
}
""",
    )


if __name__ == "__main__":
    demo.launch()
