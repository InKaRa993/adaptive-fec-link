"""Run every lab in order and rebuild all results (takes about 2 minutes)."""
import subprocess, sys, os
here = os.path.dirname(os.path.abspath(__file__))
for lab in ["lab1_channel", "lab2_frames", "lab3_stop_and_wait", "lab4_sliding_window",
            "lab5_fec", "lab6_ml_adaptive", "lab8_linkedin_figures"]:
    print(f"\n========== {lab} ==========", flush=True)
    subprocess.run([sys.executable, os.path.join(here, "labs", lab + ".py")], check=True)
