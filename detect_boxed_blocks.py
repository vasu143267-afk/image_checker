#!/usr/bin/env python3
"""
Detect simple boxed text blocks (callout boxes) in PDFs.

Features:
- Scans all PDFs in a folder (recursive)
- Skips first N pages of each PDF
- Uses OpenCV contour + line analysis to find simple rectangular boxes
- Uses PyMuPDF text extraction to validate short-text callout content
- Avoids table-like structures via internal line counting
- Multiprocessing support for large batches
- Progress bar with tqdm
- Graceful error handling for corrupted PDFs

Output CSV columns:
- file_name
- sub_folder_name
- page_no
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime
from multiprocessing import Pool, cpu_count
from pathlib import Path
from typing import List, Sequence, Tuple

import cv2
import fitz  # PyMuPDF
import numpy as np
import pandas as pd
from tqdm import tqdm


@dataclass(frozen=True)
class DetectionConfig:
    skip_pages: int = 2
    dpi: int = 120
    min_area_ratio: float = 0.015
    max_area_ratio: float = 0.45
    min_aspect_ratio: float = 0.6
    max_aspect_ratio: float = 6.0
    max_internal_lines: int = 2
    min_text_chars: int = 12
    max_text_chars: int = 420
    min_text_lines: int = 1
    max_text_lines: int = 8
    min_words: int = 3
    max_words: int = 80


@dataclass
class FileResult:
    file_name: str
    sub_folder_name: str
    pages: List[int]
    error: str = ""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Detect simple boxed text blocks in PDFs and export matches to CSV."
    )
    parser.add_argument(
        "input_dir",
        nargs="?",
        default=".",
        type=str,
        help="Folder containing PDF files (default: current directory)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="boxed_text_detections.csv",
        help="Output CSV path (default: boxed_text_detections.csv)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=max(1, cpu_count() - 1),
        help="Number of worker processes (default: CPU cores - 1)",
    )
    parser.add_argument(
        "--skip-pages",
        type=int,
        default=2,
        help="Number of pages to skip from start of each PDF (default: 2)",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=120,
        help="Rendering DPI for OpenCV processing (default: 120)",
    )
    return parser.parse_args()


def find_pdf_files(input_dir: Path) -> List[Path]:
    # Always scan recursively so PDFs in nested subfolders are included.
    return sorted(p for p in input_dir.rglob("*.pdf") if p.is_file())


def normalize_input_path(raw: str) -> str:
    cleaned = raw.strip()
    if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in {"\"", "'"}:
        cleaned = cleaned[1:-1].strip()
    return cleaned


def render_page_to_gray(page: fitz.Page, dpi: int) -> np.ndarray:
    scale = dpi / 72.0
    mat = fitz.Matrix(scale, scale)
    pix = page.get_pixmap(matrix=mat, alpha=False)
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    if pix.n == 1:
        return img
    return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)


def preprocess_for_contours(gray: np.ndarray) -> np.ndarray:
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    # Invert binary image so dark borders become foreground for contour detection.
    binary = cv2.adaptiveThreshold(
        blur,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        31,
        10,
    )
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    return cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=1)


def count_internal_lines(binary: np.ndarray, x: int, y: int, w: int, h: int) -> int:
    pad_x = max(2, int(w * 0.03))
    pad_y = max(2, int(h * 0.03))
    x1, y1 = x + pad_x, y + pad_y
    x2, y2 = x + w - pad_x, y + h - pad_y

    if x2 <= x1 or y2 <= y1:
        return 999

    roi = binary[y1:y2, x1:x2]
    lines = cv2.HoughLinesP(
        roi,
        rho=1,
        theta=np.pi / 180,
        threshold=35,
        minLineLength=max(15, int(min(w, h) * 0.25)),
        maxLineGap=4,
    )
    if lines is None:
        return 0

    internal = 0
    roi_h, roi_w = roi.shape[:2]
    for line in lines[:, 0]:
        x_a, y_a, x_b, y_b = line
        dx = abs(x_b - x_a)
        dy = abs(y_b - y_a)
        is_horizontal = dy <= 3 and dx >= int(roi_w * 0.45)
        is_vertical = dx <= 3 and dy >= int(roi_h * 0.45)
        if is_horizontal or is_vertical:
            internal += 1

    # Hough often returns duplicate segments, so normalize the score.
    return internal // 2


def extract_candidate_rectangles(binary: np.ndarray, cfg: DetectionConfig) -> List[Tuple[int, int, int, int]]:
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    img_h, img_w = binary.shape[:2]
    page_area = float(img_w * img_h)
    candidates: List[Tuple[int, int, int, int]] = []

    for contour in contours:
        peri = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.02 * peri, True)

        if len(approx) != 4 or not cv2.isContourConvex(approx):
            continue

        x, y, w, h = cv2.boundingRect(approx)
        rect_area = float(w * h)
        area_ratio = rect_area / page_area
        aspect_ratio = w / max(h, 1)

        if area_ratio < cfg.min_area_ratio or area_ratio > cfg.max_area_ratio:
            continue
        if aspect_ratio < cfg.min_aspect_ratio or aspect_ratio > cfg.max_aspect_ratio:
            continue

        # Exclude border-like boxes hugging page edges.
        margin_x = int(img_w * 0.01)
        margin_y = int(img_h * 0.01)
        if x <= margin_x or y <= margin_y or (x + w) >= (img_w - margin_x) or (y + h) >= (img_h - margin_y):
            continue

        internal_lines = count_internal_lines(binary, x, y, w, h)
        if internal_lines > cfg.max_internal_lines:
            continue

        candidates.append((x, y, w, h))

    return candidates


def image_rect_to_pdf_rect(
    rect: Tuple[int, int, int, int],
    image_shape: Tuple[int, int],
    page_rect: fitz.Rect,
) -> fitz.Rect:
    x, y, w, h = rect
    img_h, img_w = image_shape
    sx = page_rect.width / img_w
    sy = page_rect.height / img_h

    return fitz.Rect(
        x * sx,
        y * sy,
        (x + w) * sx,
        (y + h) * sy,
    )


def is_text_block_valid(text: str, cfg: DetectionConfig) -> bool:
    cleaned = "\n".join(line.strip() for line in text.splitlines() if line.strip())
    if not cleaned:
        return False

    char_count = len(cleaned)
    lines = cleaned.splitlines()
    line_count = len(lines)
    word_count = len(cleaned.split())

    if char_count < cfg.min_text_chars or char_count > cfg.max_text_chars:
        return False
    if line_count < cfg.min_text_lines or line_count > cfg.max_text_lines:
        return False
    if word_count < cfg.min_words or word_count > cfg.max_words:
        return False

    # Reject content that looks too tabular by counting separators/delimiters.
    table_like_tokens = cleaned.count("|") + cleaned.count(";") + cleaned.count("\t")
    if table_like_tokens > 3:
        return False

    long_line_count = sum(1 for ln in lines if len(ln) > 120)
    if long_line_count > 1:
        return False

    return True


def detect_boxes_on_page(page: fitz.Page, cfg: DetectionConfig) -> bool:
    gray = render_page_to_gray(page, cfg.dpi)
    binary = preprocess_for_contours(gray)
    candidates = extract_candidate_rectangles(binary, cfg)

    if not candidates:
        return False

    for rect in candidates:
        pdf_rect = image_rect_to_pdf_rect(rect, gray.shape[:2], page.rect)
        text = page.get_text("text", clip=pdf_rect).strip()
        if is_text_block_valid(text, cfg):
            return True

    return False


def process_single_pdf(args: Tuple[str, str, DetectionConfig]) -> FileResult:
    pdf_path_str, input_dir_str, cfg = args
    pdf_path = Path(pdf_path_str)
    input_dir = Path(input_dir_str)

    try:
        detected_pages: List[int] = []
        with fitz.open(pdf_path) as doc:
            start_page = min(cfg.skip_pages, len(doc))
            for page_index in range(start_page, len(doc)):
                page = doc[page_index]
                if detect_boxes_on_page(page, cfg):
                    detected_pages.append(page_index + 1)  # 1-based page number

        relative_parent = pdf_path.parent.relative_to(input_dir)
        sub_folder_name = "" if str(relative_parent) == "." else relative_parent.name

        return FileResult(
            file_name=pdf_path.name,
            sub_folder_name=sub_folder_name,
            pages=detected_pages,
        )
    except Exception as exc:  # noqa: BLE001
        return FileResult(file_name=pdf_path.name, sub_folder_name="", pages=[], error=str(exc))


def write_output_csv(csv_path: Path, rows: Sequence[Tuple[str, str, int]]) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    grouped: dict[Tuple[str, str], List[int]] = {}
    for file_name, sub_folder_name, page_number in rows:
        key = (file_name, sub_folder_name)
        grouped.setdefault(key, []).append(page_number)

    aggregated_rows: List[Tuple[str, str, str]] = []
    for file_name, sub_folder_name in sorted(grouped.keys(), key=lambda item: (item[0].lower(), item[1].lower())):
        unique_sorted_pages = sorted(set(grouped[(file_name, sub_folder_name)]))
        pages_text = "(" + ",".join(str(p) for p in unique_sorted_pages) + ")"
        aggregated_rows.append((file_name, sub_folder_name, pages_text))

    df = pd.DataFrame(aggregated_rows, columns=["file_name", "sub_folder_name", "page_no"])
    df.to_csv(csv_path, index=False)


def run_batch(
    pdf_files: Sequence[Path],
    input_dir: Path,
    cfg: DetectionConfig,
    workers: int,
) -> Tuple[List[Tuple[str, str, int]], List[Tuple[str, str]]]:
    tasks = [(str(path), str(input_dir), cfg) for path in pdf_files]
    found_rows: List[Tuple[str, str, int]] = []
    errors: List[Tuple[str, str]] = []

    with Pool(processes=workers) as pool:
        for result in tqdm(
            pool.imap_unordered(process_single_pdf, tasks),
            total=len(tasks),
            desc="Processing PDFs",
        ):
            if result.error:
                errors.append((result.file_name, result.error))
                continue
            for page_num in result.pages:
                found_rows.append((result.file_name, result.sub_folder_name, page_num))

    found_rows.sort(key=lambda x: (x[0].lower(), x[1].lower(), x[2]))
    return found_rows, errors


def main() -> int:
    args = parse_args()

    input_dir = Path(normalize_input_path(args.input_dir))
    output_csv = Path(args.output)
    used_default_input = args.input_dir == "."

    if not input_dir.exists() or not input_dir.is_dir():
        print(f"[ERROR] Input directory not found: {input_dir}")
        return 1

    pdf_files = find_pdf_files(input_dir)

    # Friendly fallback: if user ran with default folder and no PDFs are found,
    # ask once for the actual PDF directory.
    if not pdf_files and used_default_input:
        entered = input(
            "[INPUT] No PDFs found in current folder. Enter PDF folder path (or press Enter to exit): "
        ).strip()
        if entered:
            input_dir = Path(normalize_input_path(entered))
            if not input_dir.exists() or not input_dir.is_dir():
                print(f"[ERROR] Input directory not found: {input_dir}")
                return 1
            pdf_files = find_pdf_files(input_dir)

    if not pdf_files:
        print(f"[INFO] No PDF files found in: {input_dir}")
        write_output_csv(output_csv, [])
        print(f"[INFO] Empty output CSV created: {output_csv}")
        return 0

    cfg = DetectionConfig(skip_pages=max(0, args.skip_pages), dpi=max(72, args.dpi))
    workers = max(1, args.workers)

    print(f"[INFO] PDFs found: {len(pdf_files)}")
    print(f"[INFO] Workers: {workers}")
    print(f"[INFO] Skip first pages: {cfg.skip_pages}")

    found_rows, errors = run_batch(pdf_files, input_dir, cfg, workers)
    final_output_path = output_csv
    try:
        write_output_csv(output_csv, found_rows)
    except PermissionError:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        fallback_name = f"{output_csv.stem}_{timestamp}{output_csv.suffix}"
        final_output_path = output_csv.with_name(fallback_name)
        print(
            f"[WARN] Could not write to {output_csv} (file may be open/locked). "
            f"Writing to fallback file: {final_output_path}"
        )
        write_output_csv(final_output_path, found_rows)

    print(f"[INFO] Detections written: {len(found_rows)} rows -> {final_output_path}")

    if errors:
        print(f"[WARN] Failed files: {len(errors)}")
        for file_name, err in errors[:20]:
            print(f"  - {file_name}: {err}")
        if len(errors) > 20:
            print(f"  ... and {len(errors) - 20} more")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
