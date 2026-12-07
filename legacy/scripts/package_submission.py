"""
scripts/package_submission.py — Packages the final ML CP submission archive.

Assembles:
1. Core source code: app.py, src/*.py
2. Documentation: FINAL_PROJECT_REPORT.md, MODEL_METHODOLOGY.md, EXPERIMENT_RESULTS.md,
                 LIMITATIONS.md, REPRODUCIBILITY.md, FIGURES_INDEX.md, README.md
3. Environment config: requirements.txt
4. Final Colab Notebook: notebooks/02_current_colab_pipeline.ipynb
5. Final Model Checkpoint: outputs/weights/best_p2.keras
6. Visual assets & evaluation deliverables: outputs/evaluation/ (best_p2_final, gradcam_phase2,
                                                                 reliability_phase3, app_phase4)
7. Core verification scripts: scripts/

Excludes:
- venv/
- .git/
- __pycache__/
- *.bak
- Raw image datasets
- Unnecessary large archives
"""

import os
import shutil
import zipfile
import hashlib
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
SUBMISSION_DIR = ROOT_DIR / "submission"
ZIP_PATH = ROOT_DIR / "ML_CP_Final_Submission.zip"

def copy_file(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    print(f"Copied: {src.relative_to(ROOT_DIR)} -> {dst.relative_to(ROOT_DIR)}")

def assemble_submission():
    print("=" * 75)
    print("ASSEMBLING FINAL SUBMISSION PACKAGE")
    print("=" * 75)

    if SUBMISSION_DIR.exists():
        shutil.rmtree(SUBMISSION_DIR)
    SUBMISSION_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Root documents
    root_files = [
        "app.py",
        "requirements.txt",
        "README.md",
        "FINAL_PROJECT_REPORT.md",
        "MODEL_METHODOLOGY.md",
        "EXPERIMENT_RESULTS.md",
        "LIMITATIONS.md",
        "REPRODUCIBILITY.md",
        "FIGURES_INDEX.md"
    ]
    for rf in root_files:
        src = ROOT_DIR / rf
        if src.exists():
            copy_file(src, SUBMISSION_DIR / rf)
        else:
            print(f"⚠ Missing root file: {rf}")

    # 2. src/ directory
    src_dir = ROOT_DIR / "src"
    for py_file in src_dir.glob("*.py"):
        copy_file(py_file, SUBMISSION_DIR / "src" / py_file.name)

    # 3. Final Notebook
    nb_src = ROOT_DIR / "notebooks" / "02_current_colab_pipeline.ipynb"
    if nb_src.exists():
        copy_file(nb_src, SUBMISSION_DIR / "notebooks" / "02_current_colab_pipeline.ipynb")

    # 4. Checkpoint best_p2.keras
    ckpt_src = ROOT_DIR / "outputs" / "weights" / "best_p2.keras"
    assert ckpt_src.exists(), "Fatal: best_p2.keras missing!"
    copy_file(ckpt_src, SUBMISSION_DIR / "outputs" / "weights" / "best_p2.keras")

    # 5. Evaluation Deliverables & Artifacts
    eval_subdirs = [
        "best_p2_final",
        "gradcam_phase2",
        "reliability_phase3",
        "app_phase4"
    ]
    for sub in eval_subdirs:
        sub_path = ROOT_DIR / "outputs" / "evaluation" / sub
        if sub_path.exists():
            for f in sub_path.rglob("*"):
                if f.is_file() and not f.name.endswith(".bak"):
                    rel = f.relative_to(ROOT_DIR / "outputs" / "evaluation")
                    copy_file(f, SUBMISSION_DIR / "outputs" / "evaluation" / rel)

    # 6. Verification scripts
    scripts_to_include = [
        "test_gradcam_phase2.py",
        "verify_phase2_architecture_consistency.py",
        "finish_phase3.py",
        "test_app_phase4.py"
    ]
    for s in scripts_to_include:
        s_path = ROOT_DIR / "scripts" / s
        if s_path.exists():
            copy_file(s_path, SUBMISSION_DIR / "scripts" / s)

    print("\n" + "=" * 75)
    print("CREATING ML_CP_Final_Submission.zip")
    print("=" * 75)

    if ZIP_PATH.exists():
        ZIP_PATH.unlink()

    with zipfile.ZipFile(ZIP_PATH, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zipf:
        for file_path in SUBMISSION_DIR.rglob("*"):
            if file_path.is_file():
                arcname = file_path.relative_to(SUBMISSION_DIR)
                zipf.write(file_path, arcname)

    zip_size_mb = ZIP_PATH.stat().st_size / (1024 * 1024)
    print(f"✓ Created {ZIP_PATH.name}: {zip_size_mb:.2f} MB")

    # Verify ZIP integrity
    print("\n[Verifying ZIP Archive Integrity...]")
    with zipfile.ZipFile(ZIP_PATH, 'r') as zipf:
        bad_file = zipf.testzip()
        assert bad_file is None, f"Corrupted file in zip: {bad_file}"
        namelist = zipf.namelist()
        print(f"✓ ZIP verified intact: contains {len(namelist)} files.")
        
        # Verify essential items are inside
        expected_items = [
            "app.py",
            "README.md",
            "FINAL_PROJECT_REPORT.md",
            "MODEL_METHODOLOGY.md",
            "EXPERIMENT_RESULTS.md",
            "LIMITATIONS.md",
            "REPRODUCIBILITY.md",
            "FIGURES_INDEX.md",
            "src/gradcam.py",
            "src/uncertainty.py",
            "src/reliability.py",
            "notebooks/02_current_colab_pipeline.ipynb",
            "outputs/weights/best_p2.keras",
            "outputs/evaluation/app_phase4/gradio_app_screenshot.png",
            "outputs/evaluation/reliability_phase3/reliability_metrics.csv",
            "outputs/evaluation/gradcam_phase2/gradcam_comparison_panel.png"
        ]
        for item in expected_items:
            assert item in namelist, f"Missing {item} inside ZIP archive!"
            print(f"  ✓ Confirmed inside archive: {item}")

    print("\n" + "=" * 75)
    print("SUBMISSION PACKAGING COMPLETED SUCCESSFULLY.")
    print("=" * 75)

if __name__ == '__main__':
    assemble_submission()
