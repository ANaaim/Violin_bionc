import os
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import ezc3d

from upper_limb_model import main  # kept to mirror your imports (not used below)
from upper_limb_scapula import main_scapula, wrist_angle


# -------- CONFIG -------- #
ROOT = "data_clean"  # subjects live here
list_subjects = ["ART08", "BEL02", "BOU10", "DUG09", "FOR05", "LAN06", "MAC01", "ROS03", "STR07"]
#list_subjects = [ "BEL02",  "DUG09", "FOR05", "LAN06"]
#list_subjects = ["STR07_Red"]  # <- uncomment to restrict quickly
folder_export = "results_2_dof_to_3dof_first_frame"
N_JOBS = os.cpu_count() - 5 or 1
# ------------------------ #s


def compute_wrist_offset(static_file):
    """
    Load the static c3d once and compute the wrist angle offset used by main_scapula.
    Returns a float: -mean(wrist_angle_value).
    """
    c3d_data = ezc3d.c3d(static_file)
    labels = c3d_data["parameters"]["POINT"]["LABELS"]["value"]

    def idx(lbl):
        try:
            return labels.index(lbl)
        except ValueError:
            raise RuntimeError(f"Marker '{lbl}' not found in static file: {static_file}")

    PrSM = c3d_data["data"]["points"][0:3, idx("PrSM"), :]
    PrSL = c3d_data["data"]["points"][0:3, idx("PrSL"), :]
    M3   = c3d_data["data"]["points"][0:3, idx("M3"), :]
    M5Pr = c3d_data["data"]["points"][0:3, idx("M5Pr"), :]

    angle_series = wrist_angle(PrSM, PrSL, M3, M5Pr)
    # Keep your original behavior (mean). If NaNs are possible, consider np.nanmean.
    return float(-np.mean(angle_series))

def compute_AC_distance(static_file):
    """
    Load the static c3d once and compute the distance AC-SJC used by main_scapula.
    Returns a float: the distance in meters.
    """
    c3d_data = ezc3d.c3d(static_file)
    labels = c3d_data["parameters"]["POINT"]["LABELS"]["value"]

    def idx(lbl):
        try:
            return labels.index(lbl)
        except ValueError:
            raise RuntimeError(f"Marker '{lbl}' not found in static file: {static_file}")

    RAC = c3d_data["data"]["points"][0:3, idx("Acr_ant"), :]
    C7 = c3d_data["data"]["points"][0:3, idx("C7"), :]
    IJ  = c3d_data["data"]["points"][0:3, idx("IJ"), :]

    dist_SAT = np.mean(np.linalg.norm(RAC - (C7 + IJ) / 2, axis=0)) * 2
    return float(dist_SAT)

def process_trial(static_file, dynamic_file, dist_AC, wrist_offset, subject, folder_export):
    """
    Worker: run a single trial with main_scapula.
    """
    print(f"[PROCESS] {subject} → {os.path.basename(dynamic_file)}")
    # Your original call signature
    return main_scapula(static_file, dynamic_file, dist_AC, wrist_offset, 240, folder_export, subject)


if __name__ == "__main__":
    os.makedirs(folder_export, exist_ok=True)

    # Discover subjects from ROOT
    subjects = [
        f for f in os.listdir(ROOT)
        if os.path.isdir(os.path.join(ROOT, f))
    ]

    # Collect tasks (compute wrist offset once per subject)
    tasks = []  # each item: (static_file, dynamic_file, wrist_offset, subject, folder_export)

    for subject in subjects:
        if subject not in list_subjects:
            print(f"Subject {subject} is not in the list of subjects to process, skipping")
            continue

        subject_folder = os.path.join(ROOT, subject)
        print(f"Processing subject {subject} in folder {subject_folder}")

        # Identify dynamic trials
        c3d_files = [
            f for f in os.listdir(subject_folder)
            if f.endswith(".c3d")
            and not f.startswith("static")
            and "process" not in f.lower()
            and "ik" not in f.lower()
        ]

        static_file = os.path.join(subject_folder, f"{subject}_static.c3d")
        if not os.path.isfile(static_file):
            print(f"❌ Static file missing for {subject}: {static_file} — skipping subject.")
            continue

        # Compute wrist offset once per subject
        try:
            wrist_offset = compute_wrist_offset(static_file)
        except Exception as e:
            print(f"❌ Failed to compute wrist offset for {subject}: {e} — skipping subject.")
            continue
        
        try:           
            dist_AC = compute_AC_distance(static_file) / 1000 # convert mm to m
            print(f"Computed AC distance for {subject}: {dist_AC:.4f} m")
            print(f"final value  for {subject} for GH center estimation: {dist_AC*17/100:.4f} m")
        except Exception as e:
            print(f"❌ Failed to compute AC distance for {subject}: {e} — skipping subject.")
            continue
        # Queue each dynamic trial
        for c3d_file in c3d_files:
            dynamic_file = os.path.join(subject_folder, c3d_file)
            tasks.append((static_file, dynamic_file, dist_AC, wrist_offset, subject, folder_export ))

    # Run in parallel
    print(f"\nLaunching {len(tasks)} tasks on {N_JOBS} cores...\n")
    if tasks:
        with ProcessPoolExecutor(max_workers=N_JOBS) as executor:
            futures = [executor.submit(process_trial, *t) for t in tasks]

            for fut in as_completed(futures):
                try:
                    fut.result()
                except Exception as e:
                    print(f"❌ Error in a task: {e}")
    else:
        print("No tasks to run.")