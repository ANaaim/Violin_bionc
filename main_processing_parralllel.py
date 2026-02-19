import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from upper_limb_model import main


# -------- CONFIG -------- #
ROOT = "data_clean"                 # where subjects are listed
DATA_MODEL_ROOT = "data_clean"      # where c3d files actually are
list_subjects = ["ART08","BEL02","BOU10","DUG09","FOR05","LAN06","MAC01","ROS03","STR07"]
folder_export = "results"
N_JOBS = os.cpu_count() - 1 or 1
# ------------------------ #


def process_trial(static_file, dynamic_file, subject, folder_export):
    """Worker running a single trial."""
    print(f"[PROCESS] {subject} → {os.path.basename(dynamic_file)}")
    return main(static_file, dynamic_file, 240, folder_export, subject)


if __name__ == "__main__":

    # list of available subjects (from data_clean, as you specified)
    subjects = [
        f for f in os.listdir(ROOT)
        if os.path.isdir(os.path.join(ROOT, f))
    ]

    tasks = []  # list of (static, dynamic, subject)

    for subject in subjects:
        if subject not in list_subjects:
            print(f"Subject {subject} is not in the list of subjects to process, skipping")
            continue

        subject_folder = os.path.join(DATA_MODEL_ROOT, subject)
        print(f"Processing subject {subject} in folder {subject_folder}")

        # dynamic files
        c3d_files = [
            f for f in os.listdir(subject_folder)
            if f.endswith(".c3d")
            and not f.startswith("static")
            and "process" not in f.lower()
            and "ik" not in f.lower()
        ]

        static_file = os.path.join(subject_folder, f"{subject}_static.c3d")

        for c3d_file in c3d_files:
            dynamic_file = os.path.join(subject_folder, c3d_file)
            tasks.append((static_file, dynamic_file, subject))

    # -------- PARALLEL EXECUTION -------- #
    print(f"\nLaunching {len(tasks)} tasks on {N_JOBS} cores...\n")

    with ProcessPoolExecutor(max_workers=N_JOBS) as executor:
        futures = [
            executor.submit(process_trial, s, d, subj, folder_export)
            for s, d, subj in tasks
        ]

        for future in as_completed(futures):
            try:
                future.result()
            except Exception as e:
                print(f"❌ Error in a task: {e}")