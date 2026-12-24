"""StoneSense, the Gradio interface.  Run:  python app.py   (add --share for a public link)"""
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import gradio as gr

from stonesense import views as V
from stonesense.content import ANALYSIS_ERRORS
from stonesense.files import FileRefused, open_image
from stonesense.service import DetectionService

ROOT = Path(__file__).resolve().parent
UI = ROOT / "stonesense"
SERVICE = DetectionService(ROOT)

# phase: idle -> processing -> done | failed | cancelled. A new image goes back to idle.
EMPTY = dict(image=None, phase="idle", result=None, error=None)


# ---------- what each action does ----------
def show(s, file_error=None):
    """Everything on the page that depends on the state, in the order of OUTPUTS."""
    has, busy = s["image"] is not None, s["phase"] == "processing"
    return [
        s,
        gr.update(value=None, label="Replace image…" if has else "Choose image…",
                  variant="secondary" if has else "primary", interactive=not busy),
        gr.update(interactive=has and not busy),
        gr.update(visible=bool(s["result"] and s["result"]["boxes"])),
        V.file_error(file_error),
        V.viewer(s),
        V.analysis(s),
        gr.update(variant="primary" if has else "secondary", interactive=has and not busy),
        gr.update(interactive=busy),
        V.result(s),
        V.activity(s),
    ]


def open_files(files, names, s):
    if not files:
        return show(s)
    try:
        return show({**EMPTY, "image": open_image([(str(f), n) for f, n in zip(files, names)])})
    except FileRefused as e:
        return show(s, str(e))  # the image that is already open, and its result, stay


def remove():
    return show(EMPTY)


def start(s):
    return show({**s, "phase": "processing", "result": None, "error": None})


def detect(path):
    """Runs the service and returns plain values that can be shown or sent as JSON."""
    t = time.perf_counter()
    d = SERVICE.analyze(path)
    return dict(stone=d.stone, score=d.score, threshold=d.threshold, boxes=d.boxes, mask=V.mask_url(d.mask),
                seconds=time.perf_counter() - t, at=datetime.now(timezone.utc).isoformat(timespec="seconds"))


def run(s):
    if SERVICE.status != "ready":
        return show({**s, "phase": "failed", "error": SERVICE.status})
    try:
        return show({**s, "phase": "done", "result": detect(s["image"]["path"])})
    except Exception:
        traceback.print_exc()
        return show({**s, "phase": "failed", "error": "error"})


def cancel(s):
    return show({**s, "phase": "cancelled"} if s["phase"] == "processing" else s)


def service_status():
    # Stops asking once the answer cannot change any more.
    return V.service(SERVICE.status), gr.Timer(active=SERVICE.status == "loading")


def predict(file):
    """API endpoint /predict: one JPG or PNG in, finding, score, boxes and mask (PNG data URL) out."""
    if not file:
        raise gr.Error("Send one JPG or PNG image.")
    if SERVICE.status != "ready":
        raise gr.Error(ANALYSIS_ERRORS[SERVICE.status][0])
    try:
        open_image([(file, Path(file).name)])
    except FileRefused as e:
        raise gr.Error(f"File refused: {e}") from e
    r = detect(file)
    return dict(finding="stone" if r["stone"] else "no_stone", **{k: r[k] for k in ("score", "threshold", "boxes", "mask")})


# ---------- layout ----------
def html(value="", **kw):
    return gr.HTML(value, apply_default_css=False, **kw)


with gr.Blocks(title="StoneSense", analytics_enabled=False, delete_cache=(600, 3600)) as demo:
    state, names = gr.State(EMPTY), gr.JSON(visible=False)
    with gr.Column(elem_id="ss-window"):
        html(V.title_bar())
        with gr.Tabs(elem_id="ss-tabs"):
            with gr.Tab("Detection"):
                with gr.Row(elem_id="ss-layout"):
                    with gr.Column():
                        html(V.intro(), elem_id="ss-intro")
                        with gr.Column(elem_id="ss-image", elem_classes="ss-panel"):
                            html('<h2 class="ss-head">CT image</h2>')
                            with gr.Row(elem_id="ss-toolbar"):
                                choose = gr.UploadButton("Choose image…", file_count="multiple", variant="primary",
                                                         elem_id="ss-choose", elem_classes="ss-btn")
                                remove_btn = gr.Button("Remove image", interactive=False, elem_classes="ss-btn")
                                marks = gr.Checkbox(True, label="Show marked areas", visible=False, interactive=True,
                                                    container=False, elem_id="ss-show")
                            file_error = html(elem_id="ss-file-error")
                            viewer = html(V.viewer(EMPTY), elem_id="ss-viewer")
                    with gr.Column():
                        html(V.disclaimer(), elem_id="ss-disclaimer")
                        with gr.Column(elem_id="ss-analysis", elem_classes="ss-panel"):
                            html('<h2 class="ss-head">Analysis</h2>')
                            analysis = html(V.analysis(EMPTY))
                            with gr.Row(elem_id="ss-actions"):
                                analyze_btn = gr.Button("Analyze image", interactive=False, elem_classes="ss-btn")
                                cancel_btn = gr.Button("Cancel", interactive=False, elem_classes="ss-btn")
                        result = html(V.result(EMPTY), elem_id="ss-result")
            with gr.Tab("Instructions"):
                html(V.instructions_page())
            with gr.Tab("About"):
                html(V.about_page())
        with gr.Row(elem_id="ss-status"):
            activity = html(V.activity(EMPTY), elem_id="ss-activity")
            service = html(V.service("loading"), elem_id="ss-service")

    OUTPUTS = [state, choose, remove_btn, marks, file_error, viewer, analysis, analyze_btn, cancel_btn, result, activity]
    quiet = dict(show_progress="hidden", api_visibility="private")

    # The js part passes on the name the file had on the user's computer; Gradio itself gives a simplified one.
    choose.upload(open_files, [choose, names, state], OUTPUTS, **quiet,
                  js="(files, _, s) => { files = [files ?? []].flat(); return [files, files.map((f) => f.orig_name ?? 'image'), s]; }")
    remove_btn.click(remove, None, OUTPUTS, **quiet)
    job = analyze_btn.click(start, state, OUTPUTS, **quiet).then(run, state, OUTPUTS, concurrency_limit=1, **quiet)
    # Brings the outcome into view, and to screen readers, when an analysis ends.
    job.then(None, js="() => { const r = document.querySelector('#ss-result .ss-panel'); r.tabIndex = -1; r.focus(); }")
    cancel_btn.click(cancel, state, OUTPUTS, cancels=[job], **quiet)

    timer = gr.Timer(1)
    timer.tick(service_status, None, [service, timer], **quiet)
    demo.load(service_status, None, [service, timer], **quiet)

    with gr.Column(elem_classes="ss-gone"):  # not shown; gives other programs a clean /predict endpoint
        api_in, api_out, api_btn = gr.File(), gr.JSON(), gr.Button()
        api_btn.click(predict, api_in, api_out, api_name="predict", concurrency_limit=1)


def launch(**kw):
    """demo.launch() with the StoneSense look. Used below and by the notebook."""
    head = (f"<style>{(UI / 'style.css').read_text(encoding='utf-8')}</style>"
            f"<script>{(UI / 'behaviour.js').read_text(encoding='utf-8')}</script>")
    return demo.launch(theme=gr.themes.Base(), head=head, favicon_path=UI / "favicon.png", footer_links=[], **kw)


if __name__ == "__main__":
    launch(share="--share" in sys.argv)