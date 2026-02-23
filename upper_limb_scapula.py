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


def distance_AC(CV7:np.ndarray, IJ:np.ndarray,RAC:np.ndarray):
    """ "
    Calculation of the distance between the acromion and the center of the shoulder joint

    Parameters
    ---------
    CV7 : np.ndarray contains the 3D coordinates of the C7 marker across frames, shape (3, N)
    IJ : np.ndarray contains the 3D coordinates of the IJ marker across frames, shape (3, N)
    RAC : np.ndarray contains the 3D coordinates of the acromion marker across frames, shape (3, N)

    Returns
    ---------
    dist_AC : float
    """
    # Calcul distance inter SAT²
    dist_SAT = np.mean(np.linalg.norm(RAC - (CV7+IJ)/2, axis=0))*2
    #print(f"Distance SAT: {dist_SAT}")
    dist_AC = dist_SAT
    
    return dist_AC

def shoulder_RAB(CV7: np.ndarray, IJ: np.ndarray, T10: np.ndarray, RAC: np.ndarray, dist_AC: float = None):
    """ "
    Calculation of the 3D coordinate of the shoulder joint center using the RAB regression (2017)

    Parameters
    ---------
    CV7 : np.ndarray contains the 3D coordinates of the C7 marker across frames, shape (3, N)
    IJ : np.ndarray contains the 3D coordinates of the IJ marker across frames, shape (3, N)
    T10 : np.ndarray contains the 3D coordinates of the T10 marker across frames, shape (3, N)
    RAC : np.ndarray contains the 3D coordinates of the acromion marker across frames, shape (3, N)
    dist_AC : float, optional
            The distance between the acromion and the center of the shoulder joint. If not provided, it will be computed using the distance_AC function.

    Returns
    ---------
    R_SJC : np.array
    L_SJC : np.array
    """
    # Calcul distance inter SAT²
    # dist_SAT = np.mean(np.linalg.norm(RAC - (CV7+IJ)/2, axis=0))*2
    # #print(f"Distance SAT: {dist_SAT}")
    rsjc_global = np.zeros((4, CV7.shape[1]))


    for i in range(CV7.shape[1]):
        XY_plane_1 = (IJ[:3, i] - T10[:3, i]) / np.linalg.norm(IJ[:3, i] - T10[:3, i])
        XY_plane_2 = (CV7[:3, i] - T10[:3, i]) / np.linalg.norm(CV7[:3, i] - T10[:3, i])
        X = (IJ[:3, i] - CV7[:3, i]) / np.linalg.norm(CV7[:3, i] - T10[:3, i])

        Z_thorax = np.cross(XY_plane_1, XY_plane_2) / np.linalg.norm(np.cross(XY_plane_1, XY_plane_2))
        Y = np.cross(Z_thorax, X) / np.linalg.norm(np.cross(Z_thorax, X))

        #rsjc_global[:3, i] = RAC[:3, i] - 17 / 100 * dist_SAT * Y
        #print(17 / 100 * dist_SAT * np.array([0,0,1]))
        rsjc_global[:3,i] = RAC[:3,i] - dist_AC * 17/100 * np.array([0,0,1])
        #rsjc_global[:3,i] = RAC[:3,i] - 0.04 * np.array([0,0,1])
        # if i == 0:
        #     print(f"Y: {Y}")
        #     print(f"Z_thorax: {Z_thorax}")
        #     print(f"X: {X}")
        #     print(f"rsjc_global[:3, i]: {rsjc_global[:3, i]}")
        #     print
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


def model_creation_markerbased(c3d_filename: str, dist_AC: float, wrist_angle_value: np.ndarray, is_3dof_elbow: bool, is_3_dof_wrist: bool, is_static: bool) -> BiomechanicalModel:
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
    right_shoulder_joint = lambda m, bio: shoulder_RAB(m["C7"], m["IJ"], m["T8"], m["Acr_ant"],dist_AC)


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
    model["RUPPERARM"].add_marker(
        MarkerTemplate(name="Delt_Ant", parent_name="RUPPERARM", is_technical=True, is_anatomical=False)
    )
    model["RUPPERARM"].add_marker(
        MarkerTemplate(name="Delt_Post", parent_name="RUPPERARM", is_technical=True, is_anatomical=False)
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
    if is_3_dof_wrist:
        model.add_joint(
            name="Rwrist",
            joint_type=JointType.SPHERICAL,
            parent="RFOREARM",
            child="RHAND",
            projection_basis=EulerSequence.ZXY,  # to either project joint torque or joint angle
            # we need to define the parent and child basis
            parent_basis=TransformationMatrixUtil(
                # defining the segment coordinate system
                plane=(NaturalAxis.W, NaturalAxis.U),  # the plane to define the cross product
                axis_to_keep=NaturalAxis.W,  # it means W = Z
            ).to_enum(),
            child_basis=TransformationMatrixType.Bvu,
        )
    else:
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

    if is_3dof_elbow:
        model.add_joint(
            name="Relbow",
            joint_type=JointType.SPHERICAL,
            parent="RUPPERARM",
            child="RFOREARM",
            projection_basis=EulerSequence.ZXY,  # to either project joint torque or joint angle
            # we need to define the parent and child basis
            parent_basis=TransformationMatrixUtil(
                # defining the segment coordinate system
                plane=(NaturalAxis.W, NaturalAxis.U),  # the plane to define the cross product
                axis_to_keep=NaturalAxis.W,  # it means W = Z
            ).to_enum(),
            child_basis=TransformationMatrixType.Bvu,
        )
    else:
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
            child_basis=TransformationMatrixType.Bvu,)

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


def main_scapula(filename_static: str = "test_bionc.c3d",filename: str = "test_bionc.c3d", dist_AC: float=0.04, wrist_angle_value: np.ndarray = None,
                  fq: int = 120 ,folder_export: str = "results", subject: str = "Subject_01"):
    # # create a c3d file with data
    # filename_static = "test_bionc.c3d"
    # filename = "test_bionc.c3d"
    # fq = 120
    init_model_wrist_3_dof = True
    init_model_elbow_3_dof = True
    export_init_model = False

    # Create the model from a c3d file and markers as template
    model = model_creation_markerbased(filename_static,dist_AC, wrist_angle_value,
                                       is_3dof_elbow=False, is_3_dof_wrist=False, is_static=False)
    model_3dof_elbow = model_creation_markerbased(filename_static, dist_AC, wrist_angle_value,
                                                  is_3dof_elbow=init_model_elbow_3_dof,is_3_dof_wrist=init_model_wrist_3_dof, is_static=False)
    
    model_no_AC = model_creation_markerbased(filename_static, dist_AC, wrist_angle_value,
                                              is_3dof_elbow=False, is_3_dof_wrist=False, is_static=False)
    model_no_AC_3dof_elbow = model_creation_markerbased(filename_static, dist_AC, wrist_angle_value,
                                                        is_3dof_elbow=init_model_elbow_3_dof, is_3_dof_wrist=init_model_wrist_3_dof, is_static=False)

    model_no_AC["THORAX"]._markers._markers[4].is_technical = False
    model_no_AC_3dof_elbow["THORAX"]._markers._markers[4].is_technical = False
    
    #model_no_AC["THORAX"]._markers._markers[5].is_technical = False
    #model_no_AC["SCAPULA"]._markers._markers[4].is_technical = False
    #model_no_AC["SCAPULA"]._markers._markers[5].is_technical = False
    # load experimental markers
    markers_static = Markers.from_c3d(filename_static, usecols=model.marker_names_technical).to_numpy()[
        :3, :, :
    ]  /1000
    Qxp = model.Q_from_markers(markers_static)
    Qxp_3dof_elbow = model_3dof_elbow.Q_from_markers(markers_static)
    print(Qxp.shape)
    print(Qxp_3dof_elbow.shape)

    # on fait el model sur la premiere frame
    # get the number of frame in the c3d file
    # lets filter the markers first 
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
    # lets do it on all frame with the initial solution
    markers = Markers.from_c3d(filename, usecols=model_no_AC.marker_names_technical).to_numpy()[:3, :, :]  /1000

    markers_filtered = butter_lowpass_filter(markers, cutoff, fs, order)
    
    c3d_data = ezc3d.c3d(filename)
    nb_frame = c3d_data["data"]["points"].shape[2]
    #print(f"Number of frames in the c3d file: {nb_frame}")
    # take the mid frame of the c3d file
    mid_frame = nb_frame // 2
    use_mid_frame = False
    if use_mid_frame:
        print(f"Using mid frame: {mid_frame}")
        markers_first_frame_only = markers_filtered[:, :, mid_frame:mid_frame+1]  / 1000
    else:
        markers_first_frame_only = markers_filtered[:, :, :1]  / 1000
    
    # solution sur cette premiere frame
    ik_solver_first_frame = InverseKinematics(model, markers_first_frame_only, active_direct_frame_constraints=True, use_sx=True)
    ik_solver_first_frame_3dof_elbow = InverseKinematics(model_3dof_elbow, markers_first_frame_only, active_direct_frame_constraints=True, use_sx=True)
    
    solver = "ipopt"  # "ipopt" or "sqpmethod"
    # lets get the solution
    #Qopt_first_frame = ik_solver_first_frame.solve(method=solver)
    #Qopt_first_frame = ik_solver_first_frame_3dof_elbow.solve(method=solver)
    
    # let's do it on all frame with the initial solution
    ik_solver = InverseKinematics(model_no_AC, markers_filtered, active_direct_frame_constraints=True, use_sx=True)
    ik_solver_3dof_elbow = InverseKinematics(model_no_AC_3dof_elbow, markers_filtered, active_direct_frame_constraints=True, use_sx=True)   
    if solver == "ipopt":
        options = {
        "print_time": False,
        "ipopt": {
            "print_level": 0,
            # "nlp_scaling_method": "gradient-based",
            # "nlp_scaling_max_gradient": 100,
            # "linear_solver": "mumps",
            # "mu_strategy": "adaptive",
            # "acceptable_tol": 1e-4,
            # "acceptable_iter": 5,
            # "max_soc": 4,
            # "watchdog_shortened_iter_trigger": 10
        }
        }
        
    elif solver == "sqpmethod":
        options = {
        "qpsol": "qrqp",      
        "verbose": False,
        "print_time": False,
        "verbose_init": False,
        "print_header": False,
        "print_iteration": False,
        "print_time": False,
        "print_status": False,
        "qpsol_options": {
            "print_iter": False,
            "print_header": False,
            "print_info": False,
        }}


    Qinit_3dof_elbow = ik_solver_first_frame_3dof_elbow.solve(method=solver)
                                            
    if export_init_model:
        Q_opt_sqp_3dof_elbow = ik_solver_3dof_elbow.solve(method=solver,initial_guess_mode=InitialGuessModeType.USER_PROVIDED_FIRST_FRAME_ONLY,
                                                          Q_init=Qinit_3dof_elbow, options=options)
        Qopt_sqp = Q_opt_sqp_3dof_elbow
        ik_solver_export = ik_solver_3dof_elbow
    else:
        Qopt_sqp = ik_solver.solve(
            method=solver, initial_guess_mode=InitialGuessModeType.USER_PROVIDED_FIRST_FRAME_ONLY, Q_init=Qinit_3dof_elbow, options=options) 
        # Qopt_sqp = ik_solver.solve(
        #     method=solver, initial_guess_mode=InitialGuessModeType.USER_PROVIDED, Q_init=Q_opt_sqp_3dof_elbow, options=options)
        ik_solver_export = ik_solver

    
    #Qopt_sqp = ik_solver.solve(method="sqpmethod",initial_guess_mode=InitialGuessModeType.USER_PROVIDED_FIRST_FRAME_ONLY, Q_init=Qopt_first_frame,options=options)  # tend to find lower cost functions but may flip axis.
    # Qopt_sqp = ik_solver.solve(
    #      method=solver, initial_guess_mode=InitialGuessModeType.USER_PROVIDED_FIRST_FRAME_ONLY, Q_init=Qopt_first_frame, options=options)  # tend to find lower cost functions but may flip axis.
    
    #Qopt_sqp = ik_solver.solve(method=solver,options=options)  # tend to find lower cost functions but may flip axis.
    
    optim_information = ik_solver_export.sol()
    print(optim_information["success"])

    ik_solver_export.export_in_c3d(filename, unit="mm")
    # cut and paste the file which is filename_ik.c3d in the folder results/subject with the name filename_kinematics.c3d
    Path(os.path.join(folder_export, subject)).mkdir(parents=True, exist_ok=True)
    os.replace(filename[:-4] + "_ik.c3d", os.path.join(folder_export, subject, os.path.basename(filename)[:-4] + "ik.c3d"))
    
    # Export the information of the optimisation in a text file
    from bionc import NaturalCoordinates
    # Export angle
    Qi_temp = NaturalCoordinates(Qopt_sqp[:, 0])
    euler_temp = model.natural_coordinates_to_joint_angles(Qi_temp)
    euler_tot = np.zeros((euler_temp.shape[0], euler_temp.shape[1], Qopt_sqp.shape[1]))

    for ind_frame in range(Qopt_sqp.shape[1]):
        Qi = NaturalCoordinates(Qopt_sqp[:, ind_frame])
        euler_tot[:, :, ind_frame] = model.natural_coordinates_to_joint_angles(Qi)


    import pandas as pd

    # export the kinematics file in the folder + subject name : The original filename is something like "Subject_01/ART08_AA_B_1.c3d" and the exported file should be "results/Subject_01/ART08_AA_B_1_kinematics.xlsx"
    # Also export in a the excel in an other sheet the information of the optimisation of success which is a list of boolean for each frame to know if the optimisation has converged or not. The sheet name should be "Optimization_Info" and the column name should be "Success"
    
    name_file = os.path.join(folder_export, subject, os.path.basename(filename)[:-4] + "_kinematics.xlsx")
    
    with pd.ExcelWriter(name_file, engine="openpyxl") as writer:
        # Write joint angle sheets
        for i, (joint_name, joint) in enumerate(model.joints.items()):
            df = pd.DataFrame(
                euler_tot[:, i, :].T,
                columns=[f"Angle {j}" for j in range(euler_tot.shape[0])]
            )
            df.to_excel(writer, sheet_name=str(joint_name)[:31], index=False)

        # ---- Export both Success and Total_Marker_Residuals on the SAME sheet ----
        df_optim = pd.DataFrame({
            "Success": optim_information["success"],
            "Total_Marker_Residuals": optim_information["total_marker_residuals"],
        })

        df_optim.to_excel(
            writer,
            sheet_name="Optimization_Info",
            index=False
        )
    


if __name__ == "__main__":
    # read the c3d file and extract marker value
    c3d_data = ezc3d.c3d("test_bionc.c3d")
    
    wrist_angle_value = wrist_angle(c3d_data["data"]["points"][0:3, c3d_data.parameters["POINT"]["LABELS"]["value"].index("PrSM"), :], 
                                    c3d_data["data"]["points"][0:3, c3d_data.parameters["POINT"]["LABELS"]["value"].index("PrSL"), :], 
                                    c3d_data["data"]["points"][0:3, c3d_data.parameters["POINT"]["LABELS"]["value"].index("M3"), :], 
                                    c3d_data["data"]["points"][0:3, c3d_data.parameters["POINT"]["LABELS"]["value"].index("M5Pr"), :])
    print(np.mean(wrist_angle_value)*180/np.pi)
    distance_AC = distance_AC(c3d_data["data"]["points"][0:3, c3d_data.parameters["POINT"]["LABELS"]["value"].index("C7"), :], 
                        c3d_data["data"]["points"][0:3, c3d_data.parameters["POINT"]["LABELS"]["value"].index("IJ"), :], 
                        c3d_data["data"]["points"][0:3, c3d_data.parameters["POINT"]["LABELS"]["value"].index("Acr_ant"), :]) /1000
    print(distance_AC)
    # Generate model
    main_scapula("test_bionc.c3d", "test_bionc.c3d", distance_AC, np.mean(wrist_angle_value),240, "results", "Subject_01")