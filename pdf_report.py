"""
======================================================================
 PDF REPORT GENERATOR
 Creates official violation evidence PDF reports.
 Save as: pdf_report.py
======================================================================
"""

import os
from datetime import datetime

from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.units import inch
from reportlab.pdfgen import canvas
from reportlab.lib.utils import ImageReader


PDF_OUTPUT_DIR = os.path.join("traffic_output", "pdf_reports")


def _safe_text(value):
    if value is None:
        return ""
    return str(value)


def generate_case_pdf(case_data, output_dir=PDF_OUTPUT_DIR):
    os.makedirs(output_dir, exist_ok=True)

    case_id = case_data.get("case_id", "UNKNOWN_CASE")
    pdf_path = os.path.join(output_dir, f"{case_id}.pdf")

    c = canvas.Canvas(pdf_path, pagesize=A4)
    width, height = A4

    margin = 40
    y = height - margin

    # ==========================================================
    # HEADER
    # ==========================================================
    c.setFillColor(colors.HexColor("#0f172a"))
    c.rect(0, height - 90, width, 90, fill=True, stroke=False)

    c.setFillColor(colors.white)
    c.setFont("Helvetica-Bold", 20)
    c.drawString(margin, height - 42, "Smart Traffic Sentinel")

    c.setFont("Helvetica", 11)
    c.drawString(
        margin,
        height - 63,
        "AI-Assisted Traffic Violation Evidence Report"
    )

    y = height - 120

    # ==========================================================
    # CASE SUMMARY BOX
    # ==========================================================
    c.setFillColor(colors.HexColor("#e0f2fe"))
    c.roundRect(margin, y - 120, width - 2 * margin, 120, 8, fill=True)

    c.setFillColor(colors.black)
    c.setFont("Helvetica-Bold", 14)
    c.drawString(margin + 15, y - 25, "Case Summary")

    c.setFont("Helvetica", 10)

    fields = [
        ("Case ID", case_data.get("case_id")),
        ("Created At", case_data.get("created_at")),
        ("Violation Type", case_data.get("violation_type", "").replace("_", " ").title()),
        ("Confidence", f"{float(case_data.get('confidence', 0)):.0%}"),
        ("Status", case_data.get("status")),
        ("License Plate", case_data.get("plate_text")),
    ]

    text_y = y - 48

    for label, value in fields:
        c.setFont("Helvetica-Bold", 9)
        c.drawString(margin + 15, text_y, f"{label}:")
        c.setFont("Helvetica", 9)
        c.drawString(margin + 120, text_y, _safe_text(value))
        text_y -= 16

    y -= 150

    # ==========================================================
    # VIOLATION DETAILS
    # ==========================================================
    c.setFillColor(colors.black)
    c.setFont("Helvetica-Bold", 13)
    c.drawString(margin, y, "Violation Details")

    y -= 20

    details = [
        ("Description", case_data.get("description")),
        ("Vehicle Type", case_data.get("vehicle_type")),
        ("Plate Confidence", f"{float(case_data.get('plate_confidence', 0)):.0%}"),
        ("Image Name", case_data.get("image_name")),
        ("Source Image", case_data.get("source_image")),
    ]

    c.setFont("Helvetica", 9)

    for label, value in details:
        c.setFont("Helvetica-Bold", 9)
        c.drawString(margin, y, f"{label}:")
        c.setFont("Helvetica", 9)

        value_text = _safe_text(value)

        if len(value_text) > 80:
            value_text = value_text[:80] + "..."

        c.drawString(margin + 110, y, value_text)
        y -= 16

    y -= 10

    # ==========================================================
    # REVIEW DETAILS
    # ==========================================================
    c.setFont("Helvetica-Bold", 13)
    c.drawString(margin, y, "Review Details")

    y -= 20

    review_fields = [
        ("Reviewed By", case_data.get("reviewed_by")),
        ("Reviewed At", case_data.get("reviewed_at")),
        ("Review Notes", case_data.get("review_notes")),
    ]

    for label, value in review_fields:
        c.setFont("Helvetica-Bold", 9)
        c.drawString(margin, y, f"{label}:")
        c.setFont("Helvetica", 9)

        value_text = _safe_text(value)
        if len(value_text) > 80:
            value_text = value_text[:80] + "..."

        c.drawString(margin + 110, y, value_text)
        y -= 16

    y -= 20

    # ==========================================================
    # EVIDENCE IMAGE
    # ==========================================================
    evidence_path = case_data.get("evidence_path")

    c.setFont("Helvetica-Bold", 13)
    c.drawString(margin, y, "Annotated Evidence Image")

    y -= 15

    if evidence_path and os.path.exists(evidence_path):
        try:
            image_reader = ImageReader(evidence_path)
            img_w, img_h = image_reader.getSize()

            max_w = width - 2 * margin
            max_h = 300

            scale = min(max_w / img_w, max_h / img_h)
            draw_w = img_w * scale
            draw_h = img_h * scale

            if y - draw_h < 80:
                c.showPage()
                y = height - margin

            c.drawImage(
                image_reader,
                margin,
                y - draw_h,
                width=draw_w,
                height=draw_h,
                preserveAspectRatio=True,
                mask="auto"
            )

            y -= draw_h + 20

        except Exception as e:
            c.setFont("Helvetica", 10)
            c.drawString(margin, y, f"Could not load evidence image: {e}")
            y -= 20
    else:
        c.setFont("Helvetica", 10)
        c.drawString(margin, y, "Evidence image not available.")
        y -= 20

    # ==========================================================
    # DISCLAIMER
    # ==========================================================
    if y < 120:
        c.showPage()
        y = height - margin

    c.setStrokeColor(colors.grey)
    c.line(margin, 80, width - margin, 80)

    c.setFont("Helvetica-Oblique", 8)
    c.setFillColor(colors.grey)
    c.drawString(
        margin,
        60,
        "Disclaimer: This report is AI-assisted. Final enforcement decision must be verified by an authorized officer."
    )

    c.drawString(
        margin,
        45,
        f"Generated on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
    )

    c.save()

    return pdf_path