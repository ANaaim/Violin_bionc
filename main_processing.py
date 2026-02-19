from upper_limb_model import main
from upper_limb_scapula import main_scapula,wrist_angle
import os
import ezc3d
import numpy as np
# All subject are in the folder data_model in each a folder 
# Extract all the subject folder
subjects = [f for f in os.listdir("data_clean") if os.path.isdir(os.path.join("data_clean", f))]

# and subject should be in this list
list_subjects = ["ART08","BEL02","BOU10","DUG09","FOR05","LAN06","MAC01","ROS03","STR07"]
list_subjects = ["FOR05"]
# In the folder with the name of the subject there should be a static trial named "static.c3d" and multiple dynamic trial
# To identify the dynamic trial, we will look for the c3d files that end with ".c3d" but do not start with "static" and do not contain
# "process" 

# folder to export the results 
folder_export = "results"

for subject in subjects:
    if subject not in list_subjects:
        print(f"Subject {subject} is not in the list of subjects to process, skipping")
        continue    
    subject_folder = os.path.join("data_clean", subject)
    print(f"Processing subject {subject} in folder {subject_folder}")
    c3d_files = [
        f for f in os.listdir(subject_folder)
        if f.endswith(".c3d")
        and not f.startswith("static")
        and "process" not in f.lower()
        and "ik" not in f.lower()
    ]

    static_file = os.path.join(subject_folder, f"{subject}_static.c3d")
    for c3d_file in c3d_files:
        dynamic_file = os.path.join('.',subject_folder, c3d_file)
        print(dynamic_file)
        print(f"Processing subject {subject} with dynamic trial {c3d_file}")
        c3d_data = ezc3d.c3d(static_file)
    
        wrist_angle_value = wrist_angle(c3d_data["data"]["points"][0:3, c3d_data.parameters["POINT"]["LABELS"]["value"].index("PrSM"), :], 
                                    c3d_data["data"]["points"][0:3, c3d_data.parameters["POINT"]["LABELS"]["value"].index("PrSL"), :], 
                                    c3d_data["data"]["points"][0:3, c3d_data.parameters["POINT"]["LABELS"]["value"].index("M3"), :], 
                                    c3d_data["data"]["points"][0:3, c3d_data.parameters["POINT"]["LABELS"]["value"].index("M5Pr"), :])
        print("tpps")
        main_scapula(static_file, dynamic_file,-np.mean(wrist_angle_value),240, folder_export, subject)