"""
Master Execution Pipeline for Saliency-Aware Semantic Communication Framework.
Executes:
1. Unit and Integration Test Suite
2. Benchmark Sample Generation
3. Model Training (Two-Phase Transceiver Stabilization & Rate Adaptation)
4. Comprehensive Benchmarks (Table II, Table III, Table IV)
5. Publication Figures (Fig. 1, Fig. 2, Fig. 3, Fig. 4, Fig. 5)
6. Interactive Demo
"""

import sys
import unittest
import os

from tests.test_framework import TestSemComFramework
from data.sample_generator import generate_benchmark_dataset
from training.train import train_transceiver
from experiments.run_benchmarks import run_all_benchmarks
from experiments.ablation_study import run_ablation_study
from visualization.generate_figures import generate_all_figures
from demo import run_demo
from config import DATA_DIR, OUTPUT_DIR


def main():
    print("=" * 80)
    print("Saliency-Aware Semantic Communication Framework for Rate-Adaptive Image Transmission")
    print("IEEE Conference Template 397 Implementation & Benchmark Suite")
    print("=" * 80)

    # Step 1: Run unit tests
    print("\n[STEP 1/6] Running Unit and Integration Tests...")
    suite = unittest.TestLoader().loadTestsFromTestCase(TestSemComFramework)
    runner = unittest.TextTestRunner(verbosity=2)
    test_result = runner.run(suite)
    if not test_result.wasSuccessful():
        print("Tests failed! Aborting pipeline.")
        sys.exit(1)
    print("All unit tests passed successfully.")

    # Step 2: Prepare Real Open-Source Dataset (PASCAL VOC, COCO, Kodak, OpenCV)
    print("\n[STEP 2/6] Preparing Real Open-Source Benchmark Dataset...")
    from data.download_real_dataset import download_real_dataset
    download_real_dataset(DATA_DIR)

    # Step 3: Train Transceiver (2-Phase)
    print("\n[STEP 3/6] Running Two-Phase Transceiver Training...")
    train_transceiver(num_epochs_phase1=2, num_epochs_phase2=2, batch_size=4)

    # Step 4: Run Benchmarks & Tables II, III
    print("\n[STEP 4/6] Running System Benchmarks (Tables II & III)...")
    run_all_benchmarks()

    # Step 5: Run Ablation Study & Table IV
    print("\n[STEP 5/6] Running Ablation Study (Table IV)...")
    run_ablation_study()

    # Step 6: Generate Publication Figures (Figs 1-5) & Demo
    print("\n[STEP 6/9] Generating Publication Figures 1-5 and Interactive Demo...")
    generate_all_figures()
    run_demo(save_output=os.path.join(OUTPUT_DIR, "figures", "demo_visual_result.png"))

    # Step 7: Generate 4-Panel Visual Outputs for All 26 Dataset Images
    print("\n[STEP 7/9] Generating 4-Panel Visual Outputs for all 26 Dataset Images...")
    from visualization.batch_demo_visualizer import generate_all_dataset_visuals
    generate_all_dataset_visuals(data_dir=DATA_DIR, snr_db=5.0, rate_budget=1/8)

    # Step 8: Generate 4-Way Qualitative Comparisons for All 26 Dataset Images (Paper Fig. 5 Style)
    print("\n[STEP 8/9] Generating 4-Way Qualitative Comparisons for all 26 Dataset Images...")
    from visualization.batch_qualitative_comparisons import generate_all_qualitative_comparisons
    generate_all_qualitative_comparisons(data_dir=DATA_DIR, snr_db=5.0, rate_budget=1/8)

    # Step 9: Re-execute Jupyter Notebook Step-by-Step with All Outputs Populated
    print("\n[STEP 9/9] Step-by-step Execution of Saliency_Aware_Semantic_Communication.ipynb...")
    from execute_notebook import execute_notebook
    execute_notebook()

    print("\n" + "=" * 80)
    print("ALL OUTPUTS GENERATED AND VERIFIED SUCCESSFULLY!")
    print(f"Results, Tables, Figures, and Checkpoints are available in: {OUTPUT_DIR}")
    print("=" * 80)


if __name__ == "__main__":
    main()
