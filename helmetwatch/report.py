"""Two-page PDF evidence report for one checked image (ReportLab)."""

from __future__ import annotations

import io
import uuid
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Image as RLImage
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from helmetwatch.core import Analysis
from helmetwatch.draw import STATUS_COLOURS, VERDICT_COLOURS


def report_path(out_dir: str | Path, when: datetime | None = None) -> Path:
    """A unique file name (timestamp + random suffix), so two reports in the same second never collide."""
    when = when or datetime.now()
    out = Path(out_dir) / "reports"
    out.mkdir(parents=True, exist_ok=True)
    return out / f"helmetwatch_{when:%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:6]}.pdf"


def _rgb(c) -> colors.Color:
    return colors.Color(*(v / 255 for v in c))


def _image_flowable(img: np.ndarray, max_w: float, max_h: float) -> RLImage:
    buf = io.BytesIO()
    im = Image.fromarray(img)
    im.thumbnail((1600, 1600))  # plenty for an A4 page; keeps the PDF small enough to e-mail
    im.save(buf, format="JPEG", quality=85)
    buf.seek(0)
    h, w = img.shape[:2]
    s = min(max_w / w, max_h / h)
    return RLImage(buf, width=w * s, height=h * s)


def build_report(path: str | Path, annotated: np.ndarray, a: Analysis, *, source_name: str = "uploaded image",
                 model_name: str = "", thresholds: dict | None = None, thresholds_source: str = "",
                 timing_ms: dict | None = None, when: datetime | None = None) -> Path:
    when = when or datetime.now()
    path = Path(path)
    st = getSampleStyleSheet()
    small = st["BodyText"].clone("small", fontSize=8.5, leading=11)
    doc = SimpleDocTemplate(str(path), pagesize=A4, leftMargin=15 * mm, rightMargin=15 * mm,
                            topMargin=14 * mm, bottomMargin=14 * mm, title="HelmetWatch report",
                            author="HelmetWatch")
    W = A4[0] - 30 * mm
    story = [Paragraph("HelmetWatch: helmet compliance report", st["Title"]),
             Paragraph(f"Checked {when:%Y-%m-%d %H:%M:%S} &nbsp;·&nbsp; source: {source_name}", small),
             Spacer(1, 4 * mm)]

    c = a.counts
    verdict = Table([[a.verdict, f"{len(a.workers)} workers: {c['HELMET']} helmet, {c['NO HELMET']} no helmet, "
                                 f"{c['UNKNOWN']} unknown"]], colWidths=[55 * mm, W - 55 * mm])
    verdict.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, 0), _rgb(VERDICT_COLOURS[a.verdict])),
        ("TEXTCOLOR", (0, 0), (0, 0), colors.white), ("FONTNAME", (0, 0), (0, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (0, 0), 15), ("FONTSIZE", (1, 0), (1, 0), 11),
        ("BOX", (0, 0), (-1, -1), 0.6, colors.grey), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 7), ("BOTTOMPADDING", (0, 0), (-1, -1), 7)]))
    story += [verdict, Spacer(1, 5 * mm), _image_flowable(annotated, W, 185 * mm), Spacer(1, 3 * mm),
              Paragraph("Green = helmet on the head, red = bare head, amber = body found but no head could be "
                        "checked, thin grey = helmet not on anyone's head (ignored).", small),
              PageBreak()]

    story.append(Paragraph("Workers", st["Heading2"]))
    rows = [["#", "status", "head conf.", "found by", "note", "body box (x1, y1, x2, y2)"]]
    for w in a.workers:
        box = w.person_box if w.person_box is not None else w.head_box
        rows.append([str(w.id), w.status, "-" if w.head_conf is None else f"{w.head_conf:.2f}", w.source,
                     w.reason or "-", ", ".join(f"{v:.0f}" for v in box)])
    if len(rows) == 1:
        rows.append(["-", "no workers found", "", "", "", ""])
    t = Table(rows, colWidths=[9 * mm, 24 * mm, 20 * mm, 24 * mm, 52 * mm, W - 129 * mm], repeatRows=1)
    style = [("FONTSIZE", (0, 0), (-1, -1), 8.5), ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
             ("GRID", (0, 0), (-1, -1), 0.4, colors.lightgrey), ("BACKGROUND", (0, 0), (-1, 0), colors.whitesmoke)]
    for r, w in enumerate(a.workers, 1):
        style.append(("TEXTCOLOR", (1, r), (1, r), _rgb(STATUS_COLOURS[w.status])))
    t.setStyle(TableStyle(style))
    story += [t, Spacer(1, 6 * mm), Paragraph("How this result was produced", st["Heading2"])]

    lines = [f"Model: {model_name or 'unknown'}."]
    if thresholds:
        lines.append("Confidence thresholds: " + ", ".join(f"{k} {v:.2f}" for k, v in thresholds.items())
                     + (f" (from {thresholds_source})." if thresholds_source else "."))
    if timing_ms:
        lines.append(f"Time: {timing_ms.get('total_ms', 0):.0f} ms in total ({timing_ms.get('detect_ms', 0):.0f} ms "
                     f"detection, {timing_ms.get('second_look_ms', 0):.0f} ms worker logic and "
                     f"{a.second_looks} zoomed re-check(s)).")
    lines += ["A head counts for a worker only when it sits at the top of that worker's body; a helmet held in the "
              "hand or lying nearby does not make anyone compliant. A body whose head cannot be seen is UNKNOWN "
              "and makes the image CHECK NEEDED. Verdict order: any NO HELMET gives UNSAFE; otherwise any UNKNOWN "
              "gives CHECK NEEDED; otherwise SAFE.",
              "This is an automated aid. A person should confirm UNSAFE and CHECK NEEDED results before acting on them."]
    story += [Paragraph(s, small) for s in lines]
    doc.build(story)
    return path
