from src.stage1_input import stage1_process_folder
from src.stage2_preprocess import stage2_preprocessing
from src.stage2_metrics import run_stage2_all_metrics
import os


# -------------------------------
# Stage 1
# -------------------------------
stage1_results = stage1_process_folder("data/input/")


# -------------------------------
# Stage 2 Preprocessing
# -------------------------------
stage2_results = {}
for fname, result in stage1_results.items():
    pdf_path = os.path.join("data/input/", fname)
    print(f"Running Stage 2 for: {fname}")
    stage2_results[fname] = stage2_preprocessing(result, pdf_path)


# -------------------------------
# Stage 2 Metrics
# -------------------------------
metrics = run_stage2_all_metrics(stage2_results)

import pprint
pprint.pp(metrics)

print("\nStage 2 processing + metrics completed.")








'''# ------------------------------------------------------------
# File: src/stage2_run.py
# ------------------------------------------------------------

import os
from src.stage1_input import stage1_process_folder
from src.stage2_preprocess import stage2_preprocessing

INPUT_DIR = "data/input/"
RAW_DIR = "outputs/raw_pages/"
PRE_DIR = "outputs/preprocessed/"

def run_stage2():
    print("\n========== STAGE 1: INPUT PROCESSING ==========\n")
    stage1_all = stage1_process_folder(INPUT_DIR)

    print("\n========== STAGE 2: PREPROCESSING ==========\n")
    stage2_all = {}

    for fname, s1 in stage1_all.items():
        pdf_path = os.path.join(INPUT_DIR, fname)

        print(f"\nRunning Stage-2 for: {fname}")
        print("------------------------------------------")

        out = stage2_preprocessing(
            result=s1,
            pdf_path=pdf_path,
            save_dir=PRE_DIR,
            save_raw_dir=RAW_DIR,

            # Choose one super-resolution mode
            super_resolution="swinir",     # "none" | "bicubic" | "realesrgan" | "swinir"

            swinir_model_path="models/swinir/swinir_x4.pth",

            enable_deblurring=True,
            enable_text_enhance=True,
            enable_geometry_refine=True,
        )

        stage2_all[fname] = out

    print("\n========== STAGE 2 COMPLETED SUCCESSFULLY ==========\n")
    return stage2_all
'''