import os
from pathlib import Path

import ezc3d
import numpy as np
from bionc import InverseKinematics
from pyomeca import Markers
import time

"""
Test the inverse kinematics
"""

from bionc import (
    Axis,
    AxisTemplate,
    AxisFunctionTemplate,
    BiomechanicalModelTemplate,
    MarkerTemplate,
    Marker,
    SegmentTemplate,
    NaturalSegmentTemplate,
    C3dData,
    BiomechanicalModel,
    JointType,
    EulerSequence,
    TransformationMatrixUtil,
    TransformationMatrixType,
    NaturalAxis,
)
from bionc.bionc_numpy.enums import InitialGuessModeType
import ezc3d

def shoulder_RAB(CV7: np.ndarray, IJ: np.ndarray, T10: np.ndarray, RAC: np.ndarray ):
    """ "
    Calculation of the 3D coordinate of the shoulder joint center using the RAB regression (2017)

    Parameters
    ---------
    points_c3d : np.array
    points_ind_c3d : dict
    sexe : string

    Returns
    ---------
    R_SJC : np.array
    L_SJC : np.array
    """
    # Calcul distance inter SAT²
    dist_SAT = np.mean(np.linalg.norm(RAC - (CV7+IJ)/2, axis=0))/2

    rsjc_global = np.zeros((4, CV7.shape[1]))


    for i in range(CV7.shape[1]):
        XY_plane_1 = (IJ[:3, i] - T10[:3, i]) / np.linalg.norm(IJ[:3, i] - T10[:3, i])
        XY_plane_2 = (CV7[:3, i] - T10[:3, i]) / np.linalg.norm(CV7[:3, i] - T10[:3, i])
        X = (IJ[:3, i] - CV7[:3, i]) / np.linalg.norm(CV7[:3, i] - T10[:3, i])

        Z_thorax = np.cross(XY_plane_1, XY_plane_2) / np.linalg.norm(np.cross(XY_plane_1, XY_plane_2))
        Y = np.cross(Z_thorax, X) / np.linalg.norm(np.cross(Z_thorax, X))

        rsjc_global[:3, i] = RAC[:3, i] - 17 / 100 * dist_SAT * Y

    rsjc_global[-1, :] = 1


    return rsjc_global

def wrist_angle(PrSM: np.ndarray, PrSL: np.ndarray, M3: np.ndarray, M5Pr: np.ndarray):
    """
    Calculation of the wrist angle
    """

    # v1 = vector PrSL -> PrSM
    v1 = PrSL - PrSM                           # shape (3, N)

    # center between PrSM and PrSL
    mid = (PrSM + PrSL) / 2                    # shape (3, N)

    # v2 = normal to the plane (M3-mid, M5Pr-mid)
    v2 = np.cross(M3 - mid, M5Pr - mid, axis=0)   # shape (3, N)

    # Norme du cross(v1, v2) frame-by-frame
    cross_v1_v2 = np.cross(v1, v2, axis=0)
    norm_cross = np.linalg.norm(cross_v1_v2, axis=0)

    # Produit scalaire frame-by-frame
    dot = np.sum(v1 * v2, axis=0)

    # angle for each frame
    angle = np.arctan2(norm_cross, dot)

    return angle


def model_creation_markerbased(c3d_filename: str, wrist_angle_value: np.ndarray, is_static: bool) -> BiomechanicalModel:
    model = BiomechanicalModelTemplate()
    ## Hand
    Rmidwrist = lambda m, bio: MarkerTemplate.middle_of(m, bio, "PrSM", "PrSL")
    RmidRHM = lambda m, bio: MarkerTemplate.middle_of(m, bio, "M3", "M5Pr")
    # Lmidwrist = lambda m, bio: MarkerTemplate.middle_of(m, bio, "L_US", "L_RS")
    # LmidRHM = lambda m, bio: MarkerTemplate.middle_of(m, bio, "L_HM2", "L_HM5")

    model["RHAND"] = SegmentTemplate(
        natural_segment=NaturalSegmentTemplate(
            u_axis=AxisFunctionTemplate(
                function=lambda m, bio: MarkerTemplate.normal_to(m, bio, Rmidwrist(m, bio), "M3", "M5Pr")
            ),
            proximal_point=lambda m, bio: Rmidwrist(m, bio),
            distal_point=lambda m, bio: RmidRHM(m, bio),
            w_axis=AxisTemplate(start="M5Pr", end="M3"),
        ),
    )

    model["RHAND"].add_marker(MarkerTemplate(name="M5Pr", parent_name="RHAND", is_technical=True, is_anatomical=False))
    model["RHAND"].add_marker(MarkerTemplate(name="M3", parent_name="RHAND", is_technical=True, is_anatomical=False))
    model["RHAND"].add_marker(MarkerTemplate(name="M1Pr", parent_name="RHAND", is_technical=True, is_anatomical=False))

    # Forearm
    Rmidelbow = lambda m, bio: MarkerTemplate.middle_of(m, bio, "EpiL", "EpiM")

    model["RFOREARM"] = SegmentTemplate(
        natural_segment=NaturalSegmentTemplate(
            u_axis=AxisFunctionTemplate(
                function=lambda m, bio: MarkerTemplate.normal_to(m, bio, Rmidelbow(m, bio), "PrSM", "PrSL")
            ),
            proximal_point=lambda m, bio: Rmidelbow(m, bio),
            distal_point=lambda m, bio: Rmidwrist(m, bio),
            w_axis=AxisTemplate(start="PrSM", end="PrSL"),
        ),
    )

    model["RFOREARM"].add_marker(
        MarkerTemplate(name="PrSM", parent_name="RFOREARM", is_technical=True, is_anatomical=False)
    )
    model["RFOREARM"].add_marker(
        MarkerTemplate(name="PrSL", parent_name="RFOREARM", is_technical=True, is_anatomical=False)
    )


    # Upper arm
    right_shoulder_joint = lambda m, bio: shoulder_RAB(m["C7"], m["IJ"], m["T8"], m["Acr_ant"])


    model["RUPPERARM"] = SegmentTemplate(
        natural_segment=NaturalSegmentTemplate(
            u_axis=AxisFunctionTemplate(
                function=lambda m, bio: MarkerTemplate.normal_to(m, bio, right_shoulder_joint(m, bio), "EpiL", "EpiM")
            ),
            proximal_point=lambda m, bio: right_shoulder_joint(m, bio),
            distal_point=lambda m, bio: Rmidelbow(m, bio),
            w_axis=AxisTemplate(start="EpiM", end="EpiL"),
        ),
    )

    model["RUPPERARM"].add_marker(
        MarkerTemplate(name="EpiM", parent_name="RUPPERARM", is_technical=True, is_anatomical=False)
    )
    model["RUPPERARM"].add_marker(
        MarkerTemplate(name="EpiL", parent_name="RUPPERARM", is_technical=True, is_anatomical=False)
    )
    model["RUPPERARM"].add_marker(
        MarkerTemplate(name="Delt_Mid", parent_name="RUPPERARM", is_technical=True, is_anatomical=False)
    )

    # model["RUPPERARM"].add_marker(
    #     MarkerTemplate(name="Acr_ant", parent_name="RUPPERARM", is_technical=True, is_anatomical=False)
    # )

    model["RUPPERARM"].add_marker(
        MarkerTemplate(
            name="RIGHT_SHOULDER_CENTER_upperarm",
            function=right_shoulder_joint,
            parent_name="RUPPERARM",
            is_technical=False,
            is_anatomical=True,
        )
    )

    model["SCAPULA"] = SegmentTemplate(
        natural_segment=NaturalSegmentTemplate(
            u_axis=AxisFunctionTemplate(function=lambda m, bio: MarkerTemplate.normal_to(m, bio, "TS", "AA", "AI")),
            proximal_point="TS",
            # the knee joint computed from the medial femoral epicondyle and the lateral femoral epicondyle
            distal_point=lambda m, bio: right_shoulder_joint(m, bio),
            w_axis=AxisTemplate(start="TS", end="AA")),
        )
    model["SCAPULA"].add_marker(MarkerTemplate(name="TS", parent_name="SCAPULA", is_technical=True, is_anatomical=False))
    model["SCAPULA"].add_marker(MarkerTemplate(name="AA", parent_name="SCAPULA", is_technical=True, is_anatomical=False))
    model["SCAPULA"].add_marker(MarkerTemplate(name="Acr_ant", parent_name="SCAPULA", is_technical=True, is_anatomical=False))
    model["SCAPULA"].add_marker(MarkerTemplate(name="Acr_mid", parent_name="SCAPULA", is_technical=True, is_anatomical=False))    
    model["SCAPULA"].add_marker(
        MarkerTemplate(
            name="RIGHT_SHOULDER_CENTER_scapula",
            function=right_shoulder_joint,
            parent_name="SCAPULA",
            is_technical=False,
            is_anatomical=True,
        )
    )
    model["SCAPULA"].add_marker(MarkerTemplate(name="AI", parent_name="SCAPULA", is_technical=True, is_anatomical=False))
    
    # # Thorax
    model["THORAX"] = SegmentTemplate(
        natural_segment=NaturalSegmentTemplate(
            u_axis=AxisTemplate(start="C7", end="IJ"),
            proximal_point=lambda m, bio: MarkerTemplate.middle_of(m, bio, "C7", "IJ"),
            # the knee joint computed from the medial femoral epicondyle and the lateral femoral epicondyle
            distal_point=lambda m, bio: MarkerTemplate.middle_of(m, bio, "PX", "T8"),
            w_axis=AxisFunctionTemplate(function=lambda m, bio: MarkerTemplate.normal_to(m, bio, "C7", "T8", "IJ")),
        )
    )
    model["THORAX"].add_marker(MarkerTemplate(name="IJ", parent_name="THORAX", is_technical=True, is_anatomical=False))
    model["THORAX"].add_marker(MarkerTemplate(name="C7", parent_name="THORAX", is_technical=True, is_anatomical=False))
    model["THORAX"].add_marker(MarkerTemplate(name="T8", parent_name="THORAX", is_technical=True, is_anatomical=False))
    model["THORAX"].add_marker(MarkerTemplate(name="PX", parent_name="THORAX", is_technical=True, is_anatomical=False))
    model["THORAX"].add_marker(
        MarkerTemplate(
            name="RIGHT_SHOULDER_CENTER_thorax",
            function=right_shoulder_joint,
            parent_name="THORAX",
            is_technical=False,
            is_anatomical=True,
        )
    )
    # model["THORAX"].add_marker(
    #     MarkerTemplate(
    #         name="Acr_ant",
    #         parent_name="THORAX",
    #         is_technical=True,
    #         is_anatomical=True,
    #     )
    # )
    ## Joint
    model.add_joint(
        name="Rwrist",
        joint_type=JointType.UNIVERSAL,
        parent="RFOREARM",
        child="RHAND",
        parent_axis=NaturalAxis.W,
        child_axis=NaturalAxis.U,
        theta=wrist_angle_value,
        projection_basis=EulerSequence.ZXY,  # to either project joint torque or joint angle
        # we need to define the parent and child basis
        parent_basis=TransformationMatrixUtil(
            # defining the segment coordinate system
            plane=(NaturalAxis.W, NaturalAxis.U),  # the plane to define the cross product
            axis_to_keep=NaturalAxis.W,  # it means W = Z
        ).to_enum(),
        child_basis=TransformationMatrixType.Bvu,
    )


    model.add_joint(
        name="Relbow",
        joint_type=JointType.UNIVERSAL,
        parent="RUPPERARM",
        child="RFOREARM",
        parent_axis=NaturalAxis.W,
        child_axis=NaturalAxis.V,
        theta=np.pi/2,
        projection_basis=EulerSequence.ZXY,  # to either project joint torque or joint angle
        # we need to define the parent and child basis
        parent_basis=TransformationMatrixUtil(
            # defining the segment coordinate system
            plane=(NaturalAxis.W, NaturalAxis.U),  # the plane to define the cross product
            axis_to_keep=NaturalAxis.W,  # it means W = Z
        ).to_enum(),
        child_basis=TransformationMatrixType.Bvu,
    )


    model.add_joint(
        name="Rshoulder",
        joint_type=JointType.SPHERICAL,
        parent="SCAPULA",
        child="RUPPERARM",
        projection_basis=EulerSequence.YXY,  # to either project joint torque or joint angle
        # we need to define the parent and child basis
        parent_basis=TransformationMatrixUtil(
            # defining the segment coordinate system
            plane=(NaturalAxis.W, NaturalAxis.U),  # the plane to define the cross product
            axis_to_keep=NaturalAxis.W,  # it means W = Z
        ).to_enum(),
        child_basis=TransformationMatrixType.Bvu,
        parent_point="RIGHT_SHOULDER_CENTER_scapula",
        child_point="RIGHT_SHOULDER_CENTER_upperarm",
    )

    # model.add_joint(
    #     name="scapula_thorax",
    #     joint_type=JointType.GROUND_FREE,
    #     #parent="THORAX",
    #     child="SCAPULA",
    #     projection_basis=EulerSequence.YXY,  # to either project joint torque or joint angle
    #     # we need to define the parent and child basis
    #     parent_basis=TransformationMatrixUtil(
    #         # defining the segment coordinate system
    #         plane=(NaturalAxis.W, NaturalAxis.U),  # the plane to define the cross product
    #         axis_to_keep=NaturalAxis.W,  # it means W = Z
    #     ).to_enum(),
    #     child_basis=TransformationMatrixType.Bvu,
    # )


    c3d_data = C3dData(f"{c3d_filename}")

    c3d_data.ezc3d_data.data.points[0:3, :, :] = c3d_data.ezc3d_data.data.points[0:3, :, :] / 1000
    # Put the model together, print it and print it to a bioMod file
    natural_model = model.update(c3d_data)

    return natural_model


def main_scapula(filename_static: str = "test_bionc.c3d",filename: str = "test_bionc.c3d", wrist_angle_value: np.ndarray = None,
                  fq: int = 120 ,folder_export: str = "results", subject: str = "Subject_01"):
    # # create a c3d file with data
    # filename_static = "test_bionc.c3d"
    # filename = "test_bionc.c3d"
    # fq = 120
    # Create the model from a c3d file and markers as template
    model = model_creation_markerbased(filename_static,wrist_angle_value, is_static=False)

    model_no_AC = model_creation_markerbased(filename_static,wrist_angle_value, is_static=False)
    model_no_AC["THORAX"]._markers._markers[4].is_technical = False
    #model_no_AC["THORAX"]._markers._markers[5].is_technical = False
    #model_no_AC["SCAPULA"]._markers._markers[4].is_technical = False
    model_no_AC["SCAPULA"]._markers._markers[5].is_technical = False
    # load experimental markers
    markers_static = Markers.from_c3d(filename_static, usecols=model.marker_names_technical).to_numpy()[
        :3, :, :
    ]  /1000
    Qxp = model.Q_from_markers(markers_static)
    print(Qxp.shape)

    # from bionc.vizualization.pyorerun_interface import BioncModelNoMesh
    # from pyorerun import PhaseRerun

    # prr = PhaseRerun(t_span=np.linspace(0, 1, markers_static.shape[2]))
    # model_interface = BioncModelNoMesh(model)
    # markers = Markers(markers_static, model.marker_names_technical)
    # prr.add_animated_model(model_interface, Qxp, markers)
    # prr.rerun("static_fit")

    # dump the model in a pickle format
    model.save("./models/upper_limb_markerBased.nc")

    # on fait el model sur la premiere frame
    markers_first_frame_only = Markers.from_c3d(filename, usecols=model.marker_names_technical).to_numpy()[
        :3, :, 0:1
    ]  /1000
    # solution sur cette premiere frame
    ik_solver_first_frame = InverseKinematics(model, markers_first_frame_only, active_direct_frame_constraints=True)
    # lets get the solution
    Qopt_first_frame = ik_solver_first_frame.solve(method="ipopt")

    # prr = PhaseRerun(t_span=np.linspace(0, 1, markers_first_frame_only.shape[2]))
    # model_interface = BioncModelNoMesh(model)
    # markers = Markers(markers_first_frame_only, model.marker_names_technical)
    # prr.add_animated_model(model_interface, Qopt_first_frame, markers)
    # prr.rerun("ik_first_frame")

    # lets do it on all frame with the initial solution
    markers = Markers.from_c3d(filename, usecols=model_no_AC.marker_names_technical).to_numpy()[:3, :, :]  /1000

    # filter the markers with a low pass butterworth filter
    from scipy.signal import butter, filtfilt
    def butter_lowpass_filter(data, cutoff, fs, order):
        normal_cutoff = cutoff / (0.5 * fs)
        b, a = butter(order, normal_cutoff, btype='low', analog=False)
        y = filtfilt(b, a, data, axis=2)
        return y
    cutoff = 10  # desired cutoff frequency of the filter, Hz
    fs = fq  # sample rate, Hz
    order = 4  # order of the filter
    markers_filtered = butter_lowpass_filter(markers, cutoff, fs, order)


    ik_solver = InverseKinematics(model_no_AC, markers_filtered, active_direct_frame_constraints=True, use_sx=True)
    # tic0 = time.time()
    # Qopt_sqp = ik_solver.solve(method="sqpmethod")  # tend to be faster (with limited-memory hessian approximation)
    # toc0 = time.time()
    options = {
    "print_time": False,
    "ipopt": {
        "print_level": 0,
    }
    }
    


    # options = {
    #     "qpsol": "qrqp",      
    #     "verbose": False,
    #     "print_time": False,
    #     "verbose_init": False,
    #     "print_header": False,
    #     "print_iteration": False,
    #     "print_time": False,
    #     "print_status": False,
    #     "qpsol_options": {
    #         "print_iter": False,
    #         "print_header": False,
    #         "print_info": False,
    #     }
    # }



    #Qopt_sqp = ik_solver.solve(method="sqpmethod",initial_guess_mode=InitialGuessModeType.USER_PROVIDED_FIRST_FRAME_ONLY, Q_init=Qopt_first_frame,options=options)  # tend to find lower cost functions but may flip axis.
    Qopt_sqp = ik_solver.solve(
         method="ipopt", initial_guess_mode=InitialGuessModeType.USER_PROVIDED_FIRST_FRAME_ONLY, Q_init=Qopt_first_frame, options=options)  # tend to find lower cost functions but may flip axis.
    
    # import ezc3d
    # import snippet_ezc3d as snip
    # acq = ezc3d.c3d(filename)

    # from matplotlib import pyplot as plt
    from bionc import NaturalCoordinates

    # det = np.zeros((model.nb_segments, Qopt_sqp.shape[1]))
    # dict_point_to_add = dict()
    # Qi = NaturalCoordinates(Qopt_sqp)
    # for s in range(0, model.nb_segments):
    #     Q_seg = Qi[(s) * (12) : (s + 1) * 12, :]
    #     u = Q_seg[0:3, :] *10
    #     rp = Q_seg[3:6, :] #*1000
    #     rd = Q_seg[6:9, :] #*1000
    #     w = Q_seg[9:12, :] *10

    #     dict_point_to_add[f"u_{s}"] = rp + u
    #     dict_point_to_add[f"rp_{s}"] = rp
    #     dict_point_to_add[f"rd_{s}"] = rd
    #     dict_point_to_add[f"w_{s}"] = rd + w

    # snip.add_point_from_dictionary(acq, dict_point_to_add)
    # new_filename = filename[:-4] + "_process.c3d"
    #ezc3d.c3d.write(acq, filename)
    ik_solver.export_in_c3d(filename, unit="mm")
    # cut and paste the file which is filename_ik.c3d in the folder results/subject with the name filename_kinematics.c3d
    Path(os.path.join(folder_export, subject)).mkdir(parents=True, exist_ok=True)
    os.replace(filename[:-4] + "_ik.c3d", os.path.join(folder_export, subject, os.path.basename(filename)[:-4] + "ik.c3d"))
    
    # Export the information of the optimisation in a text file

    # Export angle
    Qi_temp = NaturalCoordinates(Qopt_sqp[:, 0])
    euler_temp = model.natural_coordinates_to_joint_angles(Qi_temp)
    euler_tot = np.zeros((euler_temp.shape[0], euler_temp.shape[1], Qopt_sqp.shape[1]))

    for ind_frame in range(Qopt_sqp.shape[1]):
        Qi = NaturalCoordinates(Qopt_sqp[:, ind_frame])
        euler_tot[:, :, ind_frame] = model.natural_coordinates_to_joint_angles(Qi)


    import pandas as pd

    # export the kinematics file in the folder + subject name : The original filename is something like "Subject_01/ART08_AA_B_1.c3d" and the exported file should be "results/Subject_01/ART08_AA_B_1_kinematics.xlsx"
    
    name_file = os.path.join(folder_export, subject, os.path.basename(filename)[:-4] + "_kinematics.xlsx")
    
    with pd.ExcelWriter(name_file, engine="openpyxl") as writer:
        for i, (joint_name, joint) in enumerate(model.joints.items()):
            # euler_tot shape assumption: (n_angles, n_joints, n_frames)
            # After .T  -> (n_frames, n_angles)
            df = pd.DataFrame(
                euler_tot[:, i, :].T,
                columns=[f"Angle {j}" for j in range(euler_tot.shape[0])]
            )
            df.to_excel(writer, sheet_name=str(joint_name)[:31], index=False)

    

    
    # for i in range(euler_tot.shape[0]):
    #     for j in range(euler_tot.shape[1]):
    #         plt.subplot(euler_tot.shape[0], euler_tot.shape[1], i * euler_tot.shape[1] + j + 1)
    #         plt.plot(euler_tot[i, j, :])
    #         plt.title(f"Segment {i} - Angle {j}")
    # plt.show()       
    # import pdb
    # pdb.set_trace() 
    # from bionc.vizualization.pyorerun_interface import BioncModelNoMesh
    # from pyorerun import PhaseRerun, PyoMarkers

    # model_interface = BioncModelNoMesh(model_no_AC)
    # calculate stop to get the correct time with fq + nb frame
    # time_final =  Qopt_sqp.shape[1] / fq
    # prr = PhaseRerun(t_span=np.linspace(0, time_final, Qopt_sqp.shape[1]))

    # pyomarkers = Markers.from_c3d(filename, usecols=model_no_AC.marker_names_technical).to_numpy()
    # Marker_pyorerun = Markers(pyomarkers, model_no_AC)
    # prr.add_animated_model(model_interface, Qopt_sqp, tracked_markers=Marker_pyorerun)
    # prr.rerun()
    # markers_xp = Markers.from_c3d(filename, usecols=model.marker_names_technical).to_numpy()
    #Qxp = model.Q_from_markers(markers_xp[:,:,0:2])

    # prr = PhaseRerun(t_span=np.linspace(0, 1, markers_xp.shape[2]))
    # model_interface = BioncModelNoMesh(model)
    # markers = Markers(markers_xp, model.marker_names_technical)
    # markers = PyoMarkers(markers_xp, marker_names=model.marker_names_technical)
    # prr.add_animated_model(model_interface, Qopt_sqp, markers)
    # prr.rerun()


if __name__ == "__main__":
    # read the c3d file and extract marker value
    c3d_data = ezc3d.c3d("test_bionc.c3d")
    
    wrist_angle_value = wrist_angle(c3d_data["data"]["points"][0:3, c3d_data.parameters["POINT"]["LABELS"]["value"].index("PrSM"), :], 
                                    c3d_data["data"]["points"][0:3, c3d_data.parameters["POINT"]["LABELS"]["value"].index("PrSL"), :], 
                                    c3d_data["data"]["points"][0:3, c3d_data.parameters["POINT"]["LABELS"]["value"].index("M3"), :], 
                                    c3d_data["data"]["points"][0:3, c3d_data.parameters["POINT"]["LABELS"]["value"].index("M5Pr"), :])
    print(np.mean(wrist_angle_value)*180/np.pi)
    
    # Generate model
    main_scapula("test_bionc.c3d", "test_bionc.c3d",np.mean(wrist_angle_value),240, "results", "Subject_01")
    #main("Subject_01/static.c3d", "Subject_01/ART08_AA_B_1.c3d", 120)