#!/usr/bin/env python3

import os
import argparse
import pathlib
from pathlib import Path

import acts
import acts.mille
import acts.examples

from alignment_visualisation import (
    AlignmentResultSeries,
    drawAlignmentResult,
    PerformanceScenario,
    drawResiduals,
    drawTrackParameterResiduals,
    drawTrackParameterVsTruth,
)
import numpy as np

from acts.examples import (
    Sequencer,
)

from acts.examples.alignmentmillepede import (
    MillePedeAlignmentSandbox,
    ActsSolverFromMille,
    MillePedeSolverAlgorithm,
)
from acts.mille import (
    MillePedeSolverConfig,
    readMillePedeResult,
    MillePedeSteeringConfig,
)
from alignmentExampleUtils import (
    makeFixedModules,
    generateRandomisedShifts,
    getTelescopeDetector,
    addMisalignmentDeco,
    addTrackingSequence,
    addODDSequence,
    addAlignmentCorrections,
)
from acts.examples.odd import getOpenDataDetector, getOpenDataDetectorDirectory


# Add the alignment sandbox algorithm
def addAlignmentSandbox(
    s: Sequencer,
    trackingGeometry: acts.TrackingGeometry,
    magField: acts.MagneticFieldProvider,
    fixModules: set = set({}),
    modulesToAlign: set = set({}),
    inputMeasurements: str = "measurements",
    inputTracks: str = "ckf_tracks",
    logLevel: acts.logging.Level = acts.logging.INFO,
    milleOutput: str = "MilleBinary.root",
    discardUnconstrainedTrackPar: bool = True,
    outFileInternalSolving: str = "ActsInternalAlignment_Result.txt",
    outFileDecomposition: str = "ActsInternalAlignment_Eigenvals.txt",
):
    sandbox = MillePedeAlignmentSandbox(
        level=logLevel,
        milleOutput=milleOutput,
        inputMeasurements=inputMeasurements,
        inputTracks=inputTracks,
        trackingGeometry=trackingGeometry,
        magneticField=magField,
        fixModules=fixModules,
        modulesToAlign=modulesToAlign,
        discardUnconstrainedTrackPar=discardUnconstrainedTrackPar,
        outFileInternalSolving=(
            outFileInternalSolving if outFileInternalSolving is not None else ""
        ),
        outFileDecomposition=(
            outFileDecomposition if outFileDecomposition is not None else ""
        ),
    )
    s.addAlgorithm(sandbox)
    return s


def addMillePedeSolver(
    s: Sequencer,
    steerCfg: MillePedeSteeringConfig,
    solverCfg: MillePedeSolverConfig,
    logLevel: acts.logging.Level = acts.logging.INFO,
):
    solver = MillePedeSolverAlgorithm(
        level=logLevel, solverConfig=solverCfg, steeringConfig=steerCfg
    )
    s.addAlgorithm(solver)
    return s


def addSolverFromMille(
    s: Sequencer,
    trackingGeometry: acts.TrackingGeometry,
    magField: acts.MagneticFieldProvider,
    fixModules: set,
    logLevel: acts.logging.Level = acts.logging.INFO,
    milleInput: str = "MilleBinary.root",
    outFile: str = "ActsAlignmentViaMille.txt",
):

    solver = ActsSolverFromMille(
        level=logLevel,
        milleInput=milleInput,
        trackingGeometry=trackingGeometry,
        magneticField=magField,
        fixModules=fixModules,
        outFile=outFile,
    )
    s.addAlgorithm(solver)
    return s


def main():

    logger = acts.getDefaultLogger("MillePedeResultReader", acts.logging.INFO)

    parser = argparse.ArgumentParser(
        description="MillePede alignment demo with the Telescope Detector"
    )
    parser.add_argument(
        "--output",
        "-o",
        help="Output directory",
        type=pathlib.Path,
        default=pathlib.Path.cwd() / "mpali_output_odd",
    )
    parser.add_argument(
        "--events", "-n", help="Number of events", type=int, default=2000
    )
    parser.add_argument("--skip", "-s", help="Number of events", type=int, default=0)
    parser.add_argument(
        "--nLayers", "-l", type=int, default=10, help="Number of tracker layers"
    )
    parser.add_argument(
        "--fixLayers",
        "-f",
        type=int,
        default=[0, 5, 9],
        nargs="+",
        help="Tracker layers to fix (at least 3 for stable fit!)",
    )
    parser.add_argument(
        "--sigmaTranslation",
        "-t",
        type=float,
        default=50.0e-3,
        help="Sigma of the random module translations per d.o.f",
    )
    parser.add_argument(
        "--sigmaRotation",
        "-r",
        type=float,
        default=5.0e-4,
        help="Sigma of the random module rotations per d.o.f",
    )
    parser.add_argument(
        "--doParResiduals",
        default=True,
        type=bool,
        help="Draw 1D track parameter truth residuals",
    )
    parser.add_argument(
        "--doDiffParResiduals",
        default=False,
        type=bool,
        help="Draw 1D track parameter truth residuals",
    )
    parser.add_argument("--nthreads", default=8, type=int, help="Number of threads")
    parser.add_argument(
        "--validPlots",
        "-v",
        nargs="+",
        choices=["corrs", "res", "pars", "diffpars"],
        default=["corrs", "res", "pars", "diffpars"],
        help="Validation plots to produce. corrs: Alignment corrections. res: Unbiased hit residuals. pars: Track parameter validation. diffpars: Differential track parameter validation.",
    )
    args = parser.parse_args()

    needResiduals = (
        "pars" in args.validPlots
        or "diffpars" in args.validPlots
        or "res" in args.validPlots
    )
    # book the output dir
    outputDir = args.output
    os.makedirs(outputDir, exist_ok=True)

    # Set file locations for results
    milleBinaryName = outputDir / "MilleBinary.root"
    actsInternalSolution = outputDir / "ActsInternalAlignment.txt"
    actsViaMilleSolution = outputDir / "ActsViaMilleAlignment.txt"
    millePedeSolution = outputDir / "MillePedeAlignment.txt"

    # configure the solver and steering file for Millepede.
    # For this example, we use the defaults for everything and
    # only touch the file names
    solverCfg = MillePedeSolverConfig(
        steeringFile=str(outputDir / "mpsteer.txt"),
        workDir="mpTmp_odd",
        resFileName=str(millePedeSolution),
        redirectStdout=str(outputDir / "MillepedeAlignment.log"),
    )

    steerCfg = MillePedeSteeringConfig(
        inputFiles=[str(milleBinaryName)],
        strategy=acts.mille.MillePedeSolutionStrategy.FullLapack,
        nOMPthreads=16,
        entriesCut=(20, 20, 2),
    )

    ##### First (of 3 event loops):
    # Misaligned simulation, nominal geo in reco
    # Will write alignment fit inputs and solve

    # instantiate detector and field

    geoDir = getOpenDataDetectorDirectory()
    oddMaterialMap = "/home/goblirsc/Code/ACTS/MillePedeIntegration/install_acts/share/OpenDataDetector/data/odd-material-maps.root"
    oddMaterialDeco = acts.IMaterialDecorator.fromFile(oddMaterialMap)
    detector = getOpenDataDetector(
        odd_dir=geoDir, materialDecorator=oddMaterialDeco, misaligned=True
    )
    field = acts.ConstantBField(acts.Vector3(0.0, 0.0, 2.0 * acts.UnitConstants.T))
    trackingGeometry = detector.trackingGeometry()

    # pick out the inner pixels as the layers to mis-align
    volsToCollect = [16, 17, 18]  # 16/18: Pixel EC. 17: Pixel Barrel. For Gen-1 geo.

    pixels = [
        id
        for id in trackingGeometry.geoIdSurfaceMap().keys()
        if id.sensitive != 0 and id.volume in volsToCollect
    ]

    nLayers = len(pixels)
    # Volume indices borrowed from the colliderML doc linked on the ODD page.
    # bpix = 17
    # bss = 24
    # bls = 29
    # ecapix = 16
    # ecass = 23
    # ecals = 28
    # eccpix = 18
    # eccss = 25
    # eccls = 30
    # for id in allIDs:
    # print(id)

    # Add single particle generation, FATRAS, and reco
    # via CKF

    output_perfect = outputDir / "perfectGeo"
    s1 = Sequencer(
        events=args.events,
        skip=args.skip,
        numThreads=args.nthreads,
        # temporarily disabled due to "bug" in
        # space point grid
        trackFpes=False,
        outputDir=str(output_perfect),
    )
    addODDSequence(
        s1, field, detector, outputDirPerf=output_perfect, writePerf=needResiduals
    )

    s1.run()

    output_misaligned = outputDir / "misaligned"

    injectedMisalignments = generateRandomisedShifts(
        geoIds=pixels, amplitudeShift=50.0e-3, amplitudeRot=1.0e-4, fixedModules=()
    )

    s2 = Sequencer(
        events=args.events,
        skip=args.skip,
        numThreads=args.nthreads,
        # temporarily disabled due to "bug" in
        # space point grid
        trackFpes=False,
        outputDir=str(output_misaligned),
    )
    addMisalignmentDeco(detector, trackingGeometry, injectedMisalignments, s2)
    addODDSequence(
        s2, field, detector, outputDirPerf=output_misaligned, writePerf=needResiduals
    )
    addAlignmentSandbox(
        s2,
        trackingGeometry,
        field,
        modulesToAlign=set(pixels),
        milleOutput=str(milleBinaryName),
        outFileInternalSolving=None,
        outFileDecomposition=None,
    )
    addMillePedeSolver(
        s2,
        solverCfg=solverCfg,
        steerCfg=steerCfg,
    )
    s2.run()

    output_aligned = outputDir / "aligned"
    s3 = Sequencer(
        events=args.events,
        skip=args.skip,
        numThreads=args.nthreads,
        # temporarily disabled due to "bug" in
        # space point grid
        trackFpes=False,
        outputDir=str(output_aligned),
    )
    addMisalignmentDeco(detector, trackingGeometry, injectedMisalignments, s3)

    corrections = readMillePedeResult(str(millePedeSolution), logger)

    addAlignmentCorrections(
        s3, detector, trackingGeometry, corrections, pixels, signConvention=-1.0
    )

    addODDSequence(
        s3, field, detector, outputDirPerf=output_aligned, writePerf=needResiduals
    )

    s3.run()

    # # and solve within Millepede

    # # run first event loop
    # s.run()
    # Collect the results from all three loops and compare
    # tracking performance
    scenarios = [
        PerformanceScenario(
            "Before Alignment",
            output_misaligned,
            {"linewidth": 1.6, "color": "r", "histtype": "step"},
        ),
        PerformanceScenario(
            "After Alignment",
            output_aligned,
            {"linewidth": 1.6, "color": "k", "histtype": "step"},
        ),
        PerformanceScenario(
            "Ideal Geometry",
            output_perfect,
            {"linewidth": 1.0, "color": "0.85", "histtype": "stepfilled", "zorder": 0},
        ),
    ]
    extraText = ["Open Data Detector", f"{args.events} Tracks"]

    if "res" in args.validPlots:
        drawResiduals(
            scenarios,
            [
                (16, None, None),
                (17, None, None),
                (18, None, None),
            ],
            outputDir / "UnbiasedResiduals_PIX",
            extraText=extraText,
        )
        drawResiduals(
            scenarios,
            [
                (24, None, None),
                (29, None, None),
                (23, None, None),
                (28, None, None),
                (25, None, None),
                (30, None, None),
            ],
            outputDir / "UnbiasedResiduals_STRIP",
            extraText=extraText,
        )
    # perigee track parameters w.r.t. truth

    if "pars" in args.validPlots:
        drawTrackParameterResiduals(
            scenarios,
            plotDir=outputDir / "TrackParameterResiduals",
            extraText=extraText,
        )

    if "diffpars" in args.validPlots:
        drawTrackParameterVsTruth(
            scenarios,
            plotDir=outputDir / "TrackParameterVsTruth",
            extraText=extraText,
        )


if __name__ == "__main__":
    main()
