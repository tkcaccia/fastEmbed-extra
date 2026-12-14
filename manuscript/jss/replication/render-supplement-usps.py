"""Replay the original seed-42 USPS layouts from the supplied manuscript."""
import argparse
from pathlib import Path
import subprocess
import tempfile

from PIL import Image
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas

DPI = 240
# Panel boundaries in PDF points, measured on source supplement page 9.
BOXES = ((123.8, 337.7, 274.3, 497.8), (328.0, 337.7, 478.5, 497.8))
COLORS = ("#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
          "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf")


def render(source, destination, page):
    with tempfile.TemporaryDirectory(prefix="fer-usps-render-") as temp:
        prefix = Path(temp) / "page"
        subprocess.run(["/usr/bin/pdftoppm", "-f", str(page), "-l", str(page), "-singlefile",
                        "-r", str(DPI), "-png", str(source), str(prefix)], check=True)
        page = Image.open(prefix.with_suffix(".png")).convert("RGB")
        panels = [page.crop(tuple(round(value * DPI / 72) for value in box))
                  for box in BOXES]
        width, height = 432, 247
        sheet = canvas.Canvas(str(destination), pagesize=(width, height), invariant=True)
        sheet.setFillColor(HexColor("#202020"))
        sheet.setFont("Helvetica-Bold", 12)
        panel_width = 170
        panel_height = panel_width * panels[0].height / panels[0].width
        for x, label, panel in zip((27, 235), ("(a) Fuzzy UMAP", "(b) Binary UMAP"), panels):
            sheet.drawCentredString(x + panel_width / 2, 230, label)
            sheet.drawImage(ImageReader(panel), x, 39, panel_width, panel_height)
        sheet.setFont("Helvetica", 10.5)
        sheet.drawString(18, 16, "Digit")
        for digit, color in enumerate(COLORS):
            x = 59 + 35 * digit
            sheet.setFillColor(HexColor(color))
            sheet.circle(x, 20, 4, stroke=0, fill=1)
            sheet.setFillColor(HexColor("#202020"))
            sheet.drawString(x + 8, 16.5, str(digit))
        sheet.showPage()
        sheet.save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original_supplement", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--page", type=int, default=9,
                        help="Use 1 for the bundled source-page extract.")
    args = parser.parse_args()
    render(args.original_supplement, args.output, args.page)
