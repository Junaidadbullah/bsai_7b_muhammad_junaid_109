from pathlib import Path
from PIL import Image
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parent
required = [
    "partA_charts.py", "partA_diagnosis.pdf", "partB_windows.py",
    "partC_shares.py", "partD_figure.py", "partD_figure.png",
    "partE_justification.pdf",
]
missing = [name for name in required if not (ROOT / name).exists()]
print("Missing required files:", missing)
print("Part A pages:", len(PdfReader(ROOT / "partA_diagnosis.pdf").pages))
print("Part E pages:", len(PdfReader(ROOT / "partE_justification.pdf").pages))
image = Image.open(ROOT / "partD_figure.png")
print("Part D pixels:", image.size, "DPI:", image.info.get("dpi"))
print("Part C status:", "pending live reader results" if not (ROOT / "pie_ranking_results.csv").exists() else "recorded")
raise SystemExit(1 if missing or len(PdfReader(ROOT / "partA_diagnosis.pdf").pages) != 9 or len(PdfReader(ROOT / "partE_justification.pdf").pages) != 1 else 0)
