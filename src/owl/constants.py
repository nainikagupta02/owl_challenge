# grand challenge interface slugs and file names
from pathlib import Path

INPUT_PATH = Path("/input")
OUTPUT_PATH = Path("/output")
MODEL_PATH = Path("/opt/ml/model")

WSI_SLUG = "prostatectomy-tissue-whole-slide-image"
MASK_SLUG = "prostatectomy-tissue-mask"

YEARS_JSON = "overall-survival-years.json"
REPORT_PDF = "pathology-report.pdf"
HEATMAP_DIR = "images/prostatectomy-overall-survival-attribution-heatmap"
RISK_CLASS_JSON = "prostate-cancer-risk-classification.json"

RISK_CLASSES = ("low", "medium", "high")
