"""Deterministic enterprise document image generator with exact ground-truth Markdown & fields."""

from __future__ import annotations

import io
import random
from dataclasses import dataclass

from PIL import Image, ImageDraw, ImageFont


@dataclass(frozen=True)
class DocPage:
    doc_id: str
    doc_type: str  # "invoice" | "contract" | "financial" | "postmortem"
    png_bytes: bytes
    ground_truth_text: str
    key_fields: dict[str, str]


def _load_font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    for path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/System/Library/Fonts/Menlo.ttc",
        "/System/Library/Fonts/Supplemental/Courier New.ttf",
    ):
        try:
            return ImageFont.truetype(path, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def _render_lines_to_png(title: str, lines: list[str], width: int = 1024, height: int = 1280) -> bytes:
    img = Image.new("RGB", (width, height), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    title_font = _load_font(28)
    body_font = _load_font(20)

    y = 40
    draw.text((48, y), title, fill=(15, 23, 42), font=title_font)
    y += 48
    draw.line([(48, y), (width - 48, y)], fill=(100, 116, 139), width=2)
    y += 24

    for line in lines:
        draw.text((48, y), line, fill=(15, 23, 42), font=body_font)
        y += 32
        if y > height - 48:
            break

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def build_doc_corpus(n_pages: int = 32, seed: int = 42) -> list[DocPage]:
    """Generate n_pages deterministic enterprise documents across 4 realistic types."""
    rng = random.Random(seed)
    doc_types = ["invoice", "contract", "financial", "postmortem"]
    companies = ["Northstar Logistics", "Helios Health", "Cobalt FinTech", "Meridian Retail", "Apex Robotics"]
    regions = ["NA-East", "EMEA-West", "APAC-Tokyo"]
    pages: list[DocPage] = []

    for i in range(1, n_pages + 1):
        dtype = doc_types[(i - 1) % len(doc_types)]
        company = companies[i % len(companies)]
        region = regions[i % len(regions)]
        doc_id = f"doc_{i:03d}_{dtype}"

        if dtype == "invoice":
            inv_no = f"INV-2026-{1000 + i}"
            qty_a = rng.randint(10, 80)
            price_a = 45
            qty_b = rng.randint(2, 12)
            price_b = 250
            total = qty_a * price_a + qty_b * price_b
            title = f"INVOICE {inv_no}"
            lines = [
                f"Account: {company}",
                f"Region: {region}",
                "Billing Period: 2026-11-01 to 2026-11-30",
                "Payment Terms: Net 30",
                "",
                "ITEM                    | QTY | UNIT USD | SUBTOTAL USD",
                "------------------------|-----|----------|-------------",
                f"Enterprise Seats        | {qty_a:<3} | {price_a:<8} | {qty_a * price_a}",
                f"Dedicated GPU Workers   | {qty_b:<3} | {price_b:<8} | {qty_b * price_b}",
                "",
                f"TOTAL DUE USD: ${total:,.2f}",
                "Wire Routing: 021000021  Status: UNPAID",
            ]
            key_fields = {
                "doc_ref": inv_no,
                "account": company,
                "total": f"${total:,.2f}",
            }
        elif dtype == "contract":
            ctr_no = f"MSA-2026-{200 + i}"
            arr = rng.randint(40, 240) * 1000
            sla = rng.choice(["99.90%", "99.95%", "99.99%"])
            title = f"MASTER SERVICES AGREEMENT {ctr_no}"
            lines = [
                f"Customer: {company}",
                f"Primary Region: {region}",
                f"Annual Contract Value: ${arr:,.2f}",
                f"Uptime SLA Commitment: {sla}",
                "",
                "Clause 4.1 Data Residency: All customer payloads stay in region.",
                "Clause 4.2 Retention: Logs purged automatically after 30 days.",
                "Clause 7.1 Termination: 60 days written notice before renewal.",
                "Clause 9.3 Liability Cap: 12 months of fees paid.",
            ]
            key_fields = {
                "doc_ref": ctr_no,
                "account": company,
                "sla": sla,
            }
        elif dtype == "financial":
            qtr = f"Q{(i % 4) + 1} 2026"
            rev = rng.randint(1200, 4800)
            cogs = int(rev * 0.28)
            margin = round(100.0 * (rev - cogs) / rev, 1)
            title = f"QUARTERLY SUMMARY {qtr} - {company}"
            lines = [
                f"Business Unit: {company} ({region})",
                f"Reporting Quarter: {qtr}",
                "",
                "METRIC                  | VALUE",
                "------------------------|-------------",
                f"Recognized Revenue      | ${rev}k",
                f"Cloud & GPU COGS        | ${cogs}k",
                f"Gross Margin            | {margin}%",
                f"Net Dollar Retention    | {108 + (i % 15)}%",
            ]
            key_fields = {
                "doc_ref": qtr,
                "account": company,
                "margin": f"{margin}%",
            }
        else:
            inc_no = f"INC-{3000 + i}"
            dur = rng.randint(12, 95)
            title = f"INCIDENT POSTMORTEM {inc_no}"
            lines = [
                f"Affected Customer: {company}",
                f"Cluster Region: {region}",
                f"Total Duration Minutes: {dur}",
                "Severity: SEV-2",
                "",
                "Root Cause: KV cache eviction spike caused prefill queue buildup.",
                "Mitigation: Enabled CPU KV offload and increased max-num-seqs.",
                "Follow-up: Add TTFT p95 alert at 1500 ms.",
            ]
            key_fields = {
                "doc_ref": inc_no,
                "account": company,
                "duration": str(dur),
            }

        gt_text = "\n".join([title, *lines])
        png = _render_lines_to_png(title, lines)
        pages.append(DocPage(doc_id, dtype, png, gt_text, key_fields))

    return pages
