"""Small functions that return the HTML of one part of the page."""
import base64
import io
import math
from html import escape
from pathlib import Path
from urllib.parse import quote

import numpy as np
from PIL import Image

from . import content as C

HERE = Path(__file__).parent


# ---------- building blocks ----------
def panel(title, body):
    return f'<section class="ss-panel"><h2 class="ss-head">{title}</h2><div class="ss-body">{body}</div></section>'


def table(caption, rows):
    cells = "".join(f'<tr><th scope="row">{k}</th><td>{v}</td></tr>' for k, v in rows)
    return f'<table class="ss-table"><caption class="ss-hidden">{caption}</caption><tbody>{cells}</tbody></table>'


def message(title, text):
    return f'<div class="ss-message" role="alert"><p class="ss-message-title">{title}</p><p>{text}</p></div>'


def items(tag, rows):
    return f"<{tag}>" + "".join(f"<li>{r}</li>" for r in rows) + f"</{tag}>"


# ---------- frame ----------
def title_bar():
    return ('<header class="ss-title"><span class="ss-name">StoneSense</span>'
            '<span class="ss-note">Kidney stone detection. Experimental, not for diagnosis.</span></header>')


def activity(s):
    if not s["image"]:
        text = "No image open"
    else:
        text = {"processing": "Analyzing {}", "done": "Analysis finished for {}", "failed": "Analysis failed for {}",
                "cancelled": "Analysis cancelled for {}"}.get(s["phase"], "Image open: {}").format(s["image"]["name"])
    return f'<p class="ss-cell" role="status">{escape(text)}</p>'


def service(status):
    return (f'<p class="ss-cell">Detection service: <span data-service="{C.SERVICE_LABELS[status]}">'
            f"{C.SERVICE_LABELS[status]}</span></p>")


# ---------- detection page ----------
def intro():
    return f'<div class="ss-intro"><h1>{C.INTRO_TITLE}</h1><p>{C.INTRO_TEXT}</p></div>'


def disclaimer():
    return panel("Medical disclaimer", f"<p>{C.DISCLAIMER}</p>")


def file_error(code):
    return message(*C.FILE_ERRORS[code]) if code else ""


def viewer(s):
    im = s["image"]
    if not im:
        return ('<div class="ss-film ss-vacant"><div class="ss-empty">'
                '<p class="ss-prompt ss-mouse ss-rest">Drop a CT image here</p>'
                '<p class="ss-prompt ss-mouse ss-over">Release to open this image</p>'
                '<p class="ss-prompt ss-touch">Tap to choose a CT image</p>'
                f"<p>{C.FORMATS}, up to {C.MAX_SIZE_MB} MB</p></div></div>")
    name = escape(im["name"], quote=True)
    return (f'<div class="ss-film"><figure class="ss-figure"><div class="ss-readout"><span class="ss-file" '
            f'title="{name}">{name}</span><span>{im["width"]} × {im["height"]} pixels</span></div>'
            f'<div class="ss-frame"><img src="gradio_api/file={quote(im["path"])}" '
            f'alt="CT image selected for analysis: {name}">{marks(s)}'
            '<p class="ss-overlay ss-over">Release to replace this image</p></div>'
            f'<div class="ss-readout"><span>{im["format"]} image</span><span>{file_size(im["size"])}</span></div>'
            "</figure></div>")


def marks(s):
    """Marked pixels and a box around each area. The viewBox is the image, so marks fit at any size."""
    r, im = s["result"], s["image"]
    if not r or not r["boxes"]:
        return ""
    w, h, m, n = im["width"], im["height"], max(im["width"], im["height"]) * 0.012, len(r["boxes"])
    rects = "".join(f'<rect x="{x - m:.1f}" y="{y - m:.1f}" width="{bw + 2 * m:.1f}" height="{bh + 2 * m:.1f}"/>'
                    for x, y, bw, bh in r["boxes"])
    return (f'<svg class="ss-marks" viewBox="0 0 {w} {h}" role="img" aria-label="{n} marked area{"s" * (n != 1)}">'
            f'<image href="{r["mask"]}" width="{w}" height="{h}" preserveAspectRatio="none"/>{rects}</svg>')


def mask_url(mask):
    """Transparent PNG with the marked pixels in red (40 %)."""
    rgba = np.zeros((*mask.shape, 4), np.uint8)
    rgba[mask > 0] = (255, 0, 0, 102)
    b = io.BytesIO()
    Image.fromarray(rgba).save(b, "PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()


def analysis(s):
    if s["phase"] == "processing":
        return ('<div class="ss-state"><p class="ss-running"><span>Analyzing image</span><span data-seconds>0 s</span>'
                '</p><div class="ss-track" role="progressbar" aria-label="Analyzing image"><div class="ss-blocks">'
                "</div></div></div>")
    text = "Choose a CT image to begin." if not s["image"] else {
        "cancelled": "The analysis was cancelled. The image is still open.",
        "done": "This image has been analyzed.",
        "failed": "The last analysis did not finish.",
    }.get(s["phase"], "The image is ready. Press Analyze image to start.")
    return f'<div class="ss-state"><p>{text}</p></div>'


def result(s):
    if s["phase"] == "failed":
        body = message(*C.ANALYSIS_ERRORS[s["error"]])
    elif s["phase"] == "processing":
        body = '<p class="ss-quiet">Waiting for the analysis to finish.</p>'
    elif s["phase"] == "done":
        body = finding(s)
    else:
        body = '<p class="ss-quiet">No result yet. The finding and its confidence score will appear here.</p>'
    return panel("Result", body)


def finding(s):
    r = s["result"]
    if r["stone"]:
        conf, label, css = r["score"], "Stone detected", "ss-finding ss-positive"
        note = ("The model marked what looks like a stone in this image. Ask a doctor or radiologist to confirm it."
                if r["boxes"] else "The model scored this image as showing a stone but could not mark where. "
                "Treat this result as uncertain and ask a doctor or radiologist.")
        about = (f"The model’s score that this image shows a stone. It reports a stone from {r['threshold']:.0%} up. "
                 "It is not a medical probability.")
    else:
        conf, label, css = 1 - r["score"], "No stone detected", "ss-finding"
        note = ("The model marked nothing in this image. That does not rule out a stone, because it can miss small "
                "ones, and it does not mean the scan is normal.")
        about = "The model’s score that this image shows no stone. It is not a medical probability."
    pct = percent(conf)
    return (f'<p class="{css}">{label}</p><p>{note}</p>'
            f'<div><p class="ss-row"><span>Confidence</span><strong>{pct}</strong></p>'
            f'<div class="ss-gauge" role="meter" aria-label="Confidence" aria-valuemin="0" aria-valuemax="100" '
            f'aria-valuenow="{conf * 100:.1f}" aria-valuetext="{pct}"><div style="width:{conf:.1%}"></div></div>'
            '<div class="ss-scale" aria-hidden="true"><span>0</span><span>50</span><span>100</span></div>'
            f'<p class="ss-small">{about}</p></div>'
            + table("Analysis details", [
                ("Image", escape(s["image"]["name"])), ("Marked areas", len(r["boxes"])), ("Model", C.MODEL_NAME),
                ("Analyzed", f'<time datetime="{r["at"]}">{r["at"][:16].replace("T", " ")}</time>'),
                ("Time taken", "Less than 1 second" if r["seconds"] < 1 else f'{r["seconds"]:.1f} seconds')]))


# ---------- text pages ----------
def columns(title, left, right):
    return (f'<div class="ss-page"><h1>{title}</h1><div class="ss-columns"><div>{"".join(left)}</div>'
            f'<div>{"".join(right)}</div></div></div>')


def instructions_page():
    return columns("Instructions",
                   [panel("How to analyze an image", items("ol", C.HOW_TO)),
                    panel("If something goes wrong", table("Problems and what to do", C.PROBLEMS))],
                   [panel("Accepted images", table("Accepted images", C.ACCEPTED))])


def about_page():
    logo = "data:image/png;base64," + base64.b64encode((HERE / "logo.png").read_bytes()).decode()
    return columns("About StoneSense",
                   [panel("The model", table("Facts about the model", C.MODEL_FACTS)),
                    panel("Limits", items("ul", C.LIMITS))],
                   [f'<div class="ss-panel ss-logo"><img src="{logo}" width="375" height="199" '
                    'alt="StoneSense logo"></div>',
                    disclaimer(), panel("Your image", f"<p>{C.YOUR_IMAGE}</p>")])


# ---------- formats ----------
def file_size(n):
    return f"{n} bytes" if n < 1024 else f"{round(n / 1024)} KB" if n < 1024 ** 2 else f"{n / 1024 ** 2:.1f} MB"


def percent(x):
    """Rounds down, so 99.97 % is never shown as 100 %."""
    return f"{math.floor(x * 1000 + 1e-9) / 10:.1f}%"
