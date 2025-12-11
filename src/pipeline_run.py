import os
import json
import argparse
from typing import Dict, Any

from src.config import JSON_OUTPUT_DIR
from src.stage1_input import stage1_input_handling
from src.stage2_preprocess import stage2_preprocess
from src.stage3_ocr import stage3_ocr_and_fusion
from src.stage4_layout import stage4_layout


def run_pipeline(pdf_path: str) -> Dict[str, Any]:
    print(f"[INFO] Running pipeline on: {pdf_path}")

    # Stage 1
    print("[STAGE 1] Input handling...")
    doc_state = stage1_input_handling(pdf_path)
    print(f"  - Pages detected: {doc_state['num_pages']}")
    print(f"  - First page meta: {doc_state['pages'][0]['meta']}")

    # Stage 2
    print("[STAGE 2] Preprocessing pages...")
    stage2_preprocess(pdf_path, doc_state)
    print("  - Example preprocessed image:", doc_state["pages"][0]["preprocessed_image_path"])

    # Stage 3
    print("[STAGE 3] OCR + fusion + validation...")
    stage3_ocr_and_fusion(doc_state)
    print("  - Example OCR validation (page 0):")
    print("    ", json.dumps(doc_state["pages"][0]["ocr"]["validation"], indent=4))

    # Stage 4
    print("[STAGE 4] Layout detection...")
    stage4_layout(pdf_path, doc_state)
    if doc_state["pages"][0]["layout"]["blocks"]:
        print("  - First layout block on page 0:")
        print("    ", doc_state["pages"][0]["layout"]["blocks"][0])

    # Save final JSON
    base_name = os.path.splitext(os.path.basename(pdf_path))[0]
    out_path = os.path.join(JSON_OUTPUT_DIR, f"{base_name}_stage1_4.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(doc_state, f, ensure_ascii=False, indent=2)

    print(f"[DONE] Saved JSON state to: {out_path}")
    return doc_state


def main():
    parser = argparse.ArgumentParser(description="Run PDF extraction pipeline (Stages 1–4).")
    parser.add_argument("--pdf", type=str, required=True, help="Path to input PDF file.")
    args = parser.parse_args()

    run_pipeline(args.pdf)


if __name__ == "__main__":
    main()
