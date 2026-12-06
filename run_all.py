"""Run the whole study: python run_all.py"""
from src import step1_reliability, step2_calibrate_compare, step3_multiseed

for step in (step1_reliability, step2_calibrate_compare, step3_multiseed):
    print(f"\n=== {step.__name__} ===")
    step.main()
