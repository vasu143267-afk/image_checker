# Boxed Text Block Detector (PDF)

This project scans PDF files and detects simple boxed callout blocks (single outer rectangle + short text), while attempting to avoid tables and large structured layouts.

## What it does

- Reads all PDF files from an input folder and all subfolders
- Skips first 2 pages by default
- Detects rectangular bordered blocks via OpenCV
- Filters out table-like regions by checking internal grid-like lines
- Extracts text inside candidate boxes using PyMuPDF
- Keeps only short-text blocks
- Exports detections to CSV with columns:
  - `file_name`
  - `sub_folder_name` (blank if PDF is in the input root folder)
  - `page_no` (format: `(14,195,198)`)

## Install

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

If PowerShell blocks activation scripts, run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

## Run

Basic:

```powershell
python detect_boxed_blocks.py "C:\path\to\pdf_folder" --output detections.csv
```

Custom workers:

```powershell
python detect_boxed_blocks.py "C:\path\to\pdf_folder" --workers 8 --output detections.csv
```

## Useful options

- `--skip-pages 2` : skip first N pages per PDF
- `--dpi 120` : rendering DPI for image processing
- `--workers N` : multiprocessing worker count
Subfolders are always included automatically.

## Notes for large-scale runs

- Start with `--dpi 120` for speed. Increase if boxes are thin and missed.
- Use worker count near CPU cores (`cores-1` is default).
- If false positives appear (tables), tighten filters in `DetectionConfig`:
  - reduce `max_internal_lines`
  - reduce `max_area_ratio`
  - reduce `max_text_chars`

## Output format

CSV columns are exactly:

```text
file_name,sub_folder_name,page_no
```

Only files with valid detected callout boxes are included, one row per file.
