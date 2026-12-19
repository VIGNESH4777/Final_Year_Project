"""Step 10: PDF report with question-wise marks, chart, feedback (ReportLab)."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

from reportlab.graphics.charts.barcharts import VerticalBarChart
from reportlab.graphics.shapes import Drawing, String
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle)

INK = colors.HexColor("#0f172a")
MUTED = colors.HexColor("#64748b")
ACCENT = colors.HexColor("#4f46e5")
ACCENT_2 = colors.HexColor("#06b6d4")
LIGHT = colors.HexColor("#f1f5f9")
GOOD, MID, BAD = colors.HexColor("#16a34a"), colors.HexColor("#d97706"), colors.HexColor("#dc2626")


def _esc(t: str) -> str:
    return (t or "").replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _tone(pct: float):
    return GOOD if pct >= 70 else MID if pct >= 40 else BAD


def _styles():
    ss = getSampleStyleSheet()
    return {
        "h1": ParagraphStyle("h1", parent=ss["Title"], fontName="Helvetica-Bold", fontSize=19, textColor=colors.white,
                             alignment=0, leading=23),
        "sub": ParagraphStyle("sub", fontName="Helvetica", fontSize=9.5, textColor=colors.HexColor("#c7d2fe"), leading=13),
        "h2": ParagraphStyle("h2", fontName="Helvetica-Bold", fontSize=12.5, textColor=INK, spaceBefore=10, spaceAfter=6),
        "body": ParagraphStyle("body", fontName="Helvetica", fontSize=9.5, textColor=INK, leading=13.5),
        "small": ParagraphStyle("small", fontName="Helvetica", fontSize=8.5, textColor=MUTED, leading=12),
        "label": ParagraphStyle("label", fontName="Helvetica-Bold", fontSize=8, textColor=MUTED, leading=10),
        "big": ParagraphStyle("big", fontName="Helvetica-Bold", fontSize=26, textColor=ACCENT, alignment=TA_CENTER, leading=30),
        "center": ParagraphStyle("center", fontName="Helvetica", fontSize=9, textColor=MUTED, alignment=TA_CENTER),
    }


def _chart(questions: list[dict]) -> Drawing:
    d = Drawing(170 * mm, 52 * mm)
    c = VerticalBarChart()
    c.x, c.y, c.width, c.height = 12 * mm, 8 * mm, 150 * mm, 38 * mm
    c.data = [[q["max_marks"] for q in questions], [q["marks"] for q in questions]]
    c.categoryAxis.categoryNames = [f"Q{q['number']}" for q in questions]
    c.categoryAxis.labels.fontSize = 8
    c.categoryAxis.labels.fontName = "Helvetica"
    c.valueAxis.labels.fontName = "Helvetica"
    c.valueAxis.valueMin = 0
    c.valueAxis.labels.fontSize = 7
    c.valueAxis.gridStrokeColor = colors.HexColor("#e2e8f0"); c.valueAxis.visibleGrid = True
    c.bars[0].fillColor = colors.HexColor("#e0e7ff"); c.bars[0].strokeColor = None
    c.bars[1].fillColor = ACCENT; c.bars[1].strokeColor = None
    c.barSpacing, c.groupSpacing = 1, 8
    d.add(c)
    d.add(String(14 * mm, 48 * mm, "Marks awarded (indigo) vs maximum (light)", fontSize=7.5, fontName="Helvetica", fillColor=MUTED))
    return d


def build_report(ev: dict, out_path: Path) -> Path:
    s = _styles()
    doc = SimpleDocTemplate(str(out_path), pagesize=A4, leftMargin=16 * mm, rightMargin=16 * mm,
                            topMargin=14 * mm, bottomMargin=16 * mm, title="Answer Script Evaluation Report",
                            author="Intelligent Handwritten Answer Script Evaluation System")
    W = A4[0] - 32 * mm
    qs = ev["questions"]
    total, mx = ev["total_marks"], ev["max_marks"]
    pct = 100 * total / mx if mx else 0
    story = []

    head = Table([[Paragraph("Answer Script Evaluation Report", s["h1"])],
                  [Paragraph(f"{_esc(ev.get('exam_title') or 'Examination')} &nbsp;·&nbsp; "
                             f"Generated {datetime.now():%d %b %Y, %H:%M}", s["sub"])]], colWidths=[W])
    head.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), INK), ("LEFTPADDING", (0, 0), (-1, -1), 14),
                              ("TOPPADDING", (0, 0), (-1, 0), 14), ("BOTTOMPADDING", (0, -1), (-1, -1), 14),
                              ("LINEBELOW", (0, -1), (-1, -1), 3, ACCENT)]))
    story += [head, Spacer(1, 10)]

    def cell(label, value):
        return [Paragraph(label.upper(), s["label"]), Paragraph(_esc(str(value)), s["body"])]

    info = Table([[cell("Student", ev.get("student_name") or "—"), cell("Roll number", ev.get("roll_number") or "—"),
                   cell("Evaluation mode", ev["mode"].capitalize())],
                  [cell("Pages", ev.get("pages", "—")), cell("OCR engine", ev.get("ocr_engine", "—")),
                   cell("OCR confidence", f"{100 * ev.get('ocr_confidence', 0):.0f}%")]], colWidths=[(W - 60 * mm) / 3] * 3)
    info.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))

    score = Table([[Paragraph(f"{total:g} / {mx:g}", s["big"])], [Paragraph(f"{pct:.1f}% &nbsp;·&nbsp; Grade {ev.get('grade', '')}", s["center"])]],
                  colWidths=[52 * mm])
    score.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#eef2ff")),
                               ("BOX", (0, 0), (-1, -1), 0.8, colors.HexColor("#c7d2fe")),
                               ("TOPPADDING", (0, 0), (-1, 0), 12), ("BOTTOMPADDING", (0, -1), (-1, -1), 12)]))
    top = Table([[info, score]], colWidths=[W - 58 * mm, 58 * mm])
    top.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("LEFTPADDING", (0, 0), (-1, -1), 0)]))
    story += [top, Spacer(1, 6), _chart(qs)]

    story.append(Paragraph("Question-wise summary", s["h2"]))
    rows = [["Q", "Max", "Awarded", "Relevance", "Similarity", "Verdict"]]
    for q in qs:
        rows.append([f"Q{q['number']}", f"{q['max_marks']:g}", f"{q['marks']:g}", f"{100 * q['relevance']:.0f}%",
                     f"{q['similarity']:.2f}", q["verdict"]])
    rows.append(["Total", f"{mx:g}", f"{total:g}", "", "", f"{pct:.1f}%"])
    t = Table(rows, colWidths=[16 * mm, 18 * mm, 22 * mm, 24 * mm, 24 * mm, W - 104 * mm], repeatRows=1)
    st = [("FONT", (0, 0), (-1, 0), "Helvetica-Bold", 8.5), ("FONT", (0, 1), (-1, -1), "Helvetica", 9),
          ("BACKGROUND", (0, 0), (-1, 0), INK), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
          ("ROWBACKGROUNDS", (0, 1), (-1, -2), [colors.white, LIGHT]), ("FONT", (0, -1), (-1, -1), "Helvetica-Bold", 9),
          ("LINEABOVE", (0, -1), (-1, -1), 1, INK), ("ALIGN", (1, 0), (4, -1), "CENTER"),
          ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5)]
    for i, q in enumerate(qs, 1):
        st.append(("TEXTCOLOR", (5, i), (5, i), _tone(q["percentage"])))
    t.setStyle(TableStyle(st))
    story += [t, Spacer(1, 8)]

    story.append(Paragraph("Overall feedback", s["h2"]))
    fb = Table([[Paragraph(_esc(ev.get("overall_feedback", "")), s["body"])]], colWidths=[W])
    fb.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#ecfeff")),
                            ("LINEBEFORE", (0, 0), (0, -1), 3, ACCENT_2), ("LEFTPADDING", (0, 0), (-1, -1), 10),
                            ("TOPPADDING", (0, 0), (-1, -1), 8), ("BOTTOMPADDING", (0, 0), (-1, -1), 8)]))
    story += [fb, Spacer(1, 4)]

    story.append(Paragraph("Detailed evaluation", s["h2"]))
    for q in qs:
        tone = _tone(q["percentage"])
        block = [
            Table([[Paragraph(f"<b>Q{q['number']}.</b> {_esc(q['question'])}", s["body"]),
                    Paragraph(f"<font color='{tone.hexval()}'><b>{q['marks']:g} / {q['max_marks']:g}</b></font>", s["body"])]],
                  colWidths=[W - 28 * mm, 28 * mm],
                  style=TableStyle([("BACKGROUND", (0, 0), (-1, -1), LIGHT), ("ALIGN", (1, 0), (1, 0), "RIGHT"),
                                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 6),
                                    ("BOTTOMPADDING", (0, 0), (-1, -1), 6)])),
            Spacer(1, 4),
            Paragraph("<b>Recognised answer:</b> " + (_esc(q["student_answer"][:900]) or "<i>(not found)</i>"), s["small"]),
            Spacer(1, 3),
            Paragraph(f"<b>Reference ({_esc(q['reference_source'])}):</b> " + _esc(q["reference_answer"][:700]), s["small"]),
            Spacer(1, 3),
        ]
        if q.get("matched_concepts"):
            block.append(Paragraph("<b>Concepts covered:</b> " + _esc(", ".join(q["matched_concepts"])), s["small"]))
        if q.get("missing_concepts"):
            block.append(Paragraph("<b>Concepts missing:</b> " + _esc(", ".join(q["missing_concepts"])), s["small"]))
        block += [Spacer(1, 3), Paragraph("<b>Feedback:</b> " + _esc(q["feedback"]), s["body"]), Spacer(1, 9)]
        story.append(KeepTogether(block))

    story.append(Paragraph("Scores are produced by an AI model (OCR + BERT semantic scoring) and are intended to "
                           "assist the examiner. Final marks should be reviewed by a teacher.", s["small"]))

    def footer(canvas, d):
        canvas.saveState()
        canvas.setFont("Helvetica", 7.5); canvas.setFillColor(MUTED)
        canvas.drawString(16 * mm, 9 * mm, "Intelligent Handwritten Answer Script Evaluation System · Team Hackstreak")
        canvas.drawRightString(A4[0] - 16 * mm, 9 * mm, f"Page {d.page}")
        canvas.restoreState()

    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    return out_path
