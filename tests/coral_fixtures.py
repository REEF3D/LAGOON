"""A small turbine in OpenFAST's files and a stand-in for the CORAL program, for
the tests of the CORAL builder."""


def openfast_files(folder):
    """A small turbine in OpenFAST's files: the .fst, ElastoDyn, its tower and
    blade, SubDyn."""
    (folder / "t.fst").write_text(
        '"t_ElastoDyn.dat"    EDFile   - ElastoDyn\n"t_SubDyn.dat"   SubFile   - SubDyn\n'
        '"unused"    HydroFile   - HydroDyn\n"t_AeroDyn15.dat"   AeroFile   - AeroDyn\n'
        '"t_ServoDyn.dat"   ServoFile   - ServoDyn\n'
    )
    (folder / "rotor" / "Airfoils").mkdir(parents=True)
    (folder / "t_AeroDyn15.dat").write_text(
        "------- AERODYN\n2   NumAFfiles   - polars\n"
        '"rotor/Airfoils/af_00.dat"    AFNames   - names\n"rotor/Airfoils/af_01.dat"\n'
        '"rotor/t_AeroDyn_blade.dat"   ADBlFile(1)   - blade\n'
        "TwrElev TwrDiam TwrCd TwrTI TwrCb\n(m) (m) (-) (-) (-)\n"
        "10.0 5.0 0.5 0.1 0\n80.0 3.0 0.5 0.1 0\n"
    )
    (folder / "rotor" / "t_AeroDyn_blade.dat").write_text("AeroDyn blade\n")
    for k in range(2):
        (folder / "rotor" / "Airfoils" / f"af_{k:02d}.dat").write_text(f"polar {k}\n")
    (folder / "t_ServoDyn.dat").write_text('"t_DISCON.IN"   DLL_InFile   - DISCON\n')
    (folder / "t_DISCON.IN").write_text(
        "1.2       ! PC_RefSpd   - rad/s\n95.0     ! VS_GenEff  - %\n"
        "2.0e5     ! VS_Rgn2K   - K\n5.0e6   ! VS_RtPwr   - W\n"
        "0.1 0.2   ! PC_GS_angles\n-0.9 -0.5   ! PC_GS_KP\n-0.1 -0.05   ! PC_GS_KI\n"
    )
    (folder / "t_ElastoDyn.dat").write_text(
        "------- ELASTODYN\n3   NumBl   - blades\n50.0   TipRad   - tip\n2.0   HubRad   - hub\n"
        "0.0   PreCone(1)   - cone\n0.0  HubCM  - hub cm\n-5.0   OverHang   - overhang\n"
        "0.0   ShftTilt   - tilt\n-1.0   NacCMxn   - x\n0.0   NacCMyn   - y\n2.0   NacCMzn   - z\n"
        "2.5   Twr2Shft   - shaft\n80.0   TowerHt   - top\n10.0   TowerBsHt   - base\n"
        "40000   HubMass   - hub\n100000   HubIner   - J\n100000   NacMass   - nacelle\n"
        "2000000   NacYIner   - yaw\n5000   YawBrMass   - yaw bearing\n"
        '"t_blade.dat"   BldFile1   - blade\n"t_tower.dat"   TwrFile   - tower\n'
    )
    (folder / "t_tower.dat").write_text(
        "------- TOWER\n1.0   AdjTwMa   - mass\n1.0   AdjFASt   - stiffness\n"
        "---------------------- DISTRIBUTED TOWER PROPERTIES ----\n"
        "HtFract TMassDen TwFAStif TwSSStif\n(-) (kg/m) (Nm^2) (Nm^2)\n"
        "0.0 4000 4.0e11 4.0e11\n1.0 2000 1.0e11 1.0e11\n"
    )
    (folder / "t_blade.dat").write_text(
        "------- BLADE\n1.0   AdjBlMs   - mass\n"
        "---------------------- DISTRIBUTED BLADE PROPERTIES ----\n"
        "BlFract PitchAxis StrcTwst BMassDen FlpStff EdgStff\n(-) (-) (deg) (kg/m) (Nm^2) (Nm^2)\n"
        "0.0 0.5 0 400 1e9 1e9\n1.0 0.5 0 400 1e9 1e9\n"
    )
    (folder / "t_SubDyn.dat").write_text(
        "----------- SubDyn\n---- STRUCTURE JOINTS\n3   NJoints   - joints\n"
        "JointID X Y Z Type DX DY DZ Stiff\n(-) (m) (m) (m) (-) (-) (-) (-) (Nm/rad)\n"
        "1 0 0 -20 1 0 0 0 0\n2 0 0 0 1 0 0 0 0\n3 0 0 10 1 0 0 0 0\n"
        "---- MEMBERS\n2   NMembers   - members\nID J1 J2 P1 P2 Type Spin\n"
        "(-) (-) (-) (-) (-) (-) (deg)\n"
        "1 1 2 1 1 1c 0\n2 2 3 2 2 1c 0\n"
        "------------------ CIRCULAR BEAM CROSS-SECTION PROPERTIES ----\n"
        "2   NPropSets   - sections\nID E G rho D t\n(-) (N/m2) (N/m2) (kg/m3) (m) (m)\n"
        "1 2.1e11 8.1e10 7850 5.0 0.05\n2 2.1e11 8.1e10 7850 5.0 0.04\n"
        "---- JOINT ADDITIONAL CONCENTRATED MASSES\n1   NCmass   - masses\n"
        "ID M JXX JYY JZZ JXY JXZ JYZ X Y Z\n(-) (kg) (-) (-) (-) (-) (-) (-) (m) (m) (m)\n"
        "3 50000 0 0 0 0 0 0 0 0 0\n"
    )
    return folder / "t.fst"


def fake_coral(folder):
    """A program that answers like CORAL's check: the static equilibrium and two
    modes in modes.dat."""
    fake = folder / "CORAL"
    fake.write_text(
        "#!/bin/sh\n"
        'echo "static equilibrium: converged after 2 iterations"\n'
        "cat > modes.dat <<EOF\n# mode frequency period zeta Ex Ey Ez Erx Ery Erz dominant\n"
        "1 0.28 3.57 0 0.98 0 0 0 0.02 0 x\n2 0.281 3.56 0 0 0.99 0 0.01 0 0 y\nEOF\n"
    )
    fake.chmod(0o755)
    return fake


def openfast_jacket_files(folder):
    """The small turbine of :func:`openfast_files` on a four-legged jacket: legs from
    the seabed (z = -30 m, clamped) over a node at -10 m to the transition piece
    (10 m), crossing diagonals in the lower bay of every face ending at the legs'
    middle nodes; HydroDyn with marine growth from -20 to -5 m and the lower legs
    filled."""
    fst = openfast_files(folder)
    fst.write_text(
        fst.read_text().replace('"unused"    HydroFile', '"t_HydroDyn.dat"    HydroFile')
        + "50   WtrDpth   - depth\n"
    )
    ed = folder / "t_ElastoDyn.dat"
    ed.write_text(
        ed.read_text().replace("10.0   TowerBsHt", "12.0   TowerBsHt")
        + "500000   PtfmMass   - TP\n11.0   PtfmCMzt   - TP z\n"
        "4e6   PtfmRIner   - roll\n4e6   PtfmPIner   - pitch\n7e6   PtfmYIner   - yaw\n"
    )
    corner = [(6, 6), (-6, 6), (-6, -6), (6, -6)]
    joints = []
    for k, (x, y) in enumerate(corner):
        joints += [(1 + k, x, y, -30.0), (5 + k, x, y, 10.0), (9 + k, x, y, -10.0)]
    members = []
    for k in range(4):
        members += [(1 + k, 1 + k, 9 + k, 1), (5 + k, 9 + k, 5 + k, 1)]
        j = (k + 1) % 4
        members += [(9 + 2 * k, 1 + k, 9 + j, 2), (10 + 2 * k, 9 + k, 1 + j, 2)]
    jl = "".join(f"{i} {x} {y} {z} 1 0 0 0 0\n" for i, x, y, z in sorted(joints))
    ml = "".join(f"{i} {a} {b} {p} {p} 1c 0\n" for i, a, b, p in members)
    (folder / "t_SubDyn.dat").write_text(
        "----------- SubDyn\n2   NDiv   - elements\n6   Nmodes   - modes\n1   JDampings   - %\n"
        "---- STRUCTURE JOINTS\n12   NJoints   - joints\n"
        "JointID X Y Z Type DX DY DZ Stiff\n(-) (m) (m) (m) (-) (-) (-) (-) (Nm/rad)\n"
        + jl
        + "---- BASE REACTION JOINTS\n4   NReact   - reactions\n"
        "RJointID RctTDXss RctTDYss RctTDZss RctRDXss RctRDYss RctRDZss SSIfile\n"
        "(-) (flag) (flag) (flag) (flag) (flag) (flag) (string)\n"
        + "".join(f'{k} 1 1 1 1 1 1 ""\n' for k in range(1, 5))
        + "---- INTERFACE JOINTS\n4   NInterf   - interface\n"
        "IJointID TPID ItfTDXss ItfTDYss ItfTDZss ItfRDXss ItfRDYss ItfRDZss\n"
        "(-) (-) (flag) (flag) (flag) (flag) (flag) (flag)\n"
        + "".join(f"{k} 1 1 1 1 1 1 1\n" for k in range(5, 9))
        + "---- MEMBERS\n16   NMembers   - members\nID J1 J2 P1 P2 Type Spin\n"
        "(-) (-) (-) (-) (-) (-) (deg)\n"
        + ml
        + "------------------ CIRCULAR BEAM CROSS-SECTION PROPERTIES ----\n"
        "2   NPropSets   - sections\nID E G rho D t\n(-) (N/m2) (N/m2) (kg/m3) (m) (m)\n"
        "1 2.1e11 8.1e10 7850 1.2 0.05\n2 2.1e11 8.1e10 7850 0.8 0.02\n"
        "---- JOINT ADDITIONAL CONCENTRATED MASSES\n1   NCmass   - masses\n"
        "ID M JXX JYY JZZ JXY JXZ JYZ X Y Z\n(-) (kg) (-) (-) (-) (-) (-) (-) (m) (m) (m)\n"
        "5 10000 0 0 0 0 0 0 0 0 0\n"
    )
    (folder / "t_HydroDyn.dat").write_text(
        "------- HydroDyn\n---- MEMBER JOINTS\n12   NJoints   - joints\n"
        "JointID X Y Z AxID Ovrlp\n(-) (m) (m) (m) (-) (-)\n"
        + "".join(f"{i} {x} {y} {z} 1 0\n" for i, x, y, z in sorted(joints))
        + "-------- SIMPLE CYLINDRICAL-MEMBER HYDRODYNAMIC COEFFICIENTS (model 1) ----\n"
        "SimplCd SimplCdMG SimplCa SimplCaMG\n(-) (-) (-) (-)\n0.8 1.0 1.0 0.9\n"
        "---- MEMBERS\n16   NMembers   - members\n"
        "MemberID MJointID1 MJointID2 MPropSetID1 MPropSetID2 MSecGeom Spin MDivSize MCoefMod\n"
        "(-) (-) (-) (-) (-) (-) (deg) (m) (-)\n"
        + "".join(f"{i} {a} {b} {p} {p} 1 0 1.0 1\n" for i, a, b, p in members)
        + "---- FILLED MEMBERS\n1   NFillGroups   - groups\n"
        "FillNumM FillMList FillFSLoc FillDens\n(-) (-) (m) (kg/m^3)\n"
        "4 1 2 3 4 0.0 DEFAULT\n"
        "---- MARINE GROWTH\n2   NMGDepths   - depths\nMGDpth MGThck MGDens\n(m) (m) (kg/m^3)\n"
        "-20.0 0.05 1100\n-5.0 0.05 1100\n"
    )
    return fst
