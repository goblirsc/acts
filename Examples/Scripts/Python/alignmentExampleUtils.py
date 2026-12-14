#!/usr/bin/env python3

import enum
from pathlib import Path

import acts
import acts.mille
import acts.examples
import numpy as np


from acts.examples import (
    TelescopeDetector,
    RandomNumbers,
    GaussianVertexGenerator,
)

from acts.examples.alignment import (
    AlignmentDecorator,
    GeoIdAlignmentStore,
    AlignmentGeneratorLocal6Dof,
)
from acts.examples.simulation import (
    MomentumConfig,
    EtaConfig,
    PhiConfig,
    ParticleConfig,
    ParticleSelectorConfig,
    addParticleGun,
    addGenParticleSelection,
    addFatras,
    addDigitization,
    addDigiParticleSelection,
)
from acts.examples.reconstruction import (
    addSeeding,
    CkfConfig,
    addCKFTracks,
    TrackSelectorConfig,
    SeedingAlgorithm,
    TrackSelectorConfig,
    addSeeding,
    SeedingAlgorithm,
    SeedFinderConfigArg,
    SeedFinderOptionsArg,
    SeedingAlgorithm,
    addAmbiguityResolution,
    AmbiguityResolutionConfig,
    CkfConfig,
    addCKFTracks,
    TrackSelectorConfig,
    addVertexFitting,
    VertexFinder,
)

from acts.examples.odd import getOpenDataDetector, getOpenDataDetectorDirectory

# Number of alignment degrees of freedom per module
# (tx, ty, tz, rx, ry, rz), each with its own Millepede label
nDofPerModule = 6


# Convert an acts.GeometryIdentifier or a (volume, layer, sensitive) tuple
# into an acts.GeometryIdentifier
def toGeoId(geoId):
    if isinstance(geoId, acts.GeometryIdentifier):
        return geoId
    volume, layer, sensitive = geoId
    return acts.GeometryIdentifier(volume=volume, layer=layer, sensitive=sensitive)


# Geometry identifier of the sensitive surface of a telescope layer.
# The "layer" field of the telescope moves in steps of 2 for each
# module (2,4,6,... for layer indices 0,1,2,...), everything is in volume 1.
def telescopeGeoId(layer):
    return acts.GeometryIdentifier(volume=1, layer=2 * layer + 2, sensitive=1)


# Geometry identifiers of the telescope layers. layers is either the
# number of layers (-> layer indices 0..layers-1) or a list of layer indices.
def telescopeGeoIds(layers):
    if isinstance(layers, int):
        layers = range(layers)
    return [telescopeGeoId(l) for l in layers]


# Map from geometry identifier value to the first Millepede label of
# each aligned module, following the numbering of the
# MillePedeAlignmentSandbox: the aligned modules are sorted by their
# geometry identifier, the fixed ones are skipped, and every remaining
# module receives nDofPerModule consecutive labels, starting at 1.
# geoIds: all modules passed to the alignment (alignable + fixed)
# fixedModules: the modules kept fixed in the fit
def alignmentStartLabels(geoIds, fixedModules=(), nDof=nDofPerModule):
    fixed = {toGeoId(g).value for g in fixedModules}
    values = sorted({toGeoId(g).value for g in geoIds} - fixed)
    return {v: nDof * i + 1 for i, v in enumerate(values)}


# helper class for a module misalignment injection.
# startIndex is the first Millepede label of the module
# (see alignmentStartLabels)
class moduleMisalignment:
    def __init__(self, geoID, startIndex):
        self.ID = toGeoId(geoID)
        self.startIndex = startIndex


class moduleLocal6Dof(moduleMisalignment):
    def __init__(self, geoID, shift, rot, startIndex):
        super().__init__(geoID, startIndex)
        self.shift = shift
        self.rot = rot
        self.indexShift = self.startIndex
        self.indexRot = self.startIndex + 3

    def addToGenerator(
        self,
        generatorMap: dict,
    ):
        leShift = AlignmentGeneratorLocal6Dof()
        leShift.shift = self.shift
        leShift.rot = self.rot
        generatorMap[self.ID] = leShift

    def addToInjectionMap(self, map: dict):
        for k in range(3):
            map[self.indexShift + k] = self.shift[k]
            map[self.indexRot + k] = self.rot[k]

    # Example for reading back an alignment result into a set of generators
    # to apply alignment corrections. The preferred approach would
    # be to directly populate an IoV map, but this also works.
    # The sign convention is used to adapt factors of "-1" between
    # the ACTS and Millepede sign conventions for the residuals.
    # Pass +1 for the ACTS solver and -1 for Millepede.
    def readBackFromResults(self, alignmentResults: list, signConvention=1.0):
        resDic = {par.label: par.val for par in alignmentResults}

        def getIfFound(dic, index, signConvention):
            try:
                return signConvention * dic[index]
            except KeyError:
                return 0.0

        self.shift = acts.Vector3(
            *(getIfFound(resDic, self.indexShift + k, signConvention) for k in range(3))
        )
        self.rot = acts.Vector3(
            *(getIfFound(resDic, self.indexRot + k, signConvention) for k in range(3))
        )


# Generate random 6-dof misalignments for the modules in geoIds
# (acts.GeometryIdentifier or (volume, layer, sensitive) tuples, e.g.
# from telescopeGeoIds). Fixed modules are not misaligned.
# Random values are drawn for all modules in the order given, so the
# shift of a module does not depend on which others are fixed.
# The Millepede labels assume that geoIds is the full set of modules
# passed to the alignment (see alignmentStartLabels).
def generateRandomisedShifts(
    geoIds: list,
    amplitudeShift=50.0e-3,
    amplitudeRot=1.0e-4,
    fixedModules=(),
    seed=42,
):
    geoIds = [toGeoId(g) for g in geoIds]
    startLabels = alignmentStartLabels(geoIds, fixedModules)
    rng = np.random.default_rng(seed=seed)
    shifts = rng.normal(0, amplitudeShift, size=3 * len(geoIds))
    rots = rng.normal(0, amplitudeRot, size=3 * len(geoIds))
    shifts = shifts.reshape((len(geoIds), 3))
    rots = rots.reshape((len(geoIds), 3))
    return [
        moduleLocal6Dof(
            geoID=g,
            shift=acts.Vector3(shifts[i]),
            rot=acts.Vector3(rots[i]),
            startIndex=startLabels[g.value],
        )
        for i, g in enumerate(geoIds)
        if g.value in startLabels
    ]


# Parse a set of Millepede-parameters generated in a
# prior alignment fit and convert them to alignment
# generators to emulate a run with updated alignment.
# geoIds / fixedModules: the modules passed to the alignment fit,
# as for generateRandomisedShifts
def addAlignmentCorrections(
    s,
    detector,
    trackingGeometry,
    correctionsFromFit: list,
    geoIds: list,
    fixedModules=(),
    signConvention=1.0,
):
    generators = {}
    startLabels = alignmentStartLabels(geoIds, fixedModules)
    for geoId in geoIds:
        geoId = toGeoId(geoId)
        if geoId.value not in startLabels:
            continue
        trans = acts.Vector3(0.0, 0.0, 0.0)
        rot = acts.Vector3(0.0, 0.0, 0.0)
        module = moduleLocal6Dof(geoId, trans, rot, startLabels[geoId.value])
        module.readBackFromResults(correctionsFromFit, signConvention)
        module.addToGenerator(generators)

    # now add some boilerplate code to make this happen
    alignDecoConfig = AlignmentDecorator.Config()
    dg = acts.GeometryContext.dangerouslyDefaultConstruct()
    alignDecoConfig.nominalStore = GeoIdAlignmentStore(
        trackingGeometry, acts.GeometryContext.dangerouslyDefaultConstruct()
    )
    alignDecoConfig.iovGenerators = [((0, 10000000), generators)]
    # While the misalignment is injected to the sim, we apply the
    # alignment correction to the reco, as it would be done
    # in real life.
    alignDecoConfig.target = AlignmentDecorator.Target.eReco
    alignDeco = AlignmentDecorator(alignDecoConfig, acts.logging.WARNING)

    s.addContextDecorator(alignDeco)


# Set of geometry identifiers of the modules to fix
# (acts.GeometryIdentifier or (volume, layer, sensitive) tuples),
# e.g. makeFixedModules(telescopeGeoIds(args.fixLayers))
def makeFixedModules(geoIds):
    return {toGeoId(g) for g in geoIds}


# Helper to instantiate a telescope detector.
# The square sensors are oriented in the global
# y-direction and cover the x-z plane.
# You can change the number of layers by resizing
# the "bounds", "stereos" and "positions" arrays accordingly.
#
# By default, will be digitised as 50 x 50 pixel grid.
#
# The "layer" field of the geo ID of this detector
# will move in steps of 2 for each module (2,4,6,..,18 for 9 layers).
# Everything is located in volume "1".
#
# In the alignment, at least 4 layers are expected (layer ID 8 will
# be fixed as the alignment reference).
def getTelescopeDetector(nLayers=10, spacing=30.0, size=200.0):
    bounds = [size, size]
    positions = [spacing * i for i in range(1, nLayers + 1)]
    stereos = [0] * len(positions)
    detector = TelescopeDetector(
        bounds=bounds, positions=positions, stereos=stereos, rotDirection=1
    )

    return detector


def addMisalignmentDeco(detector, trackingGeometry, misalignments, seq):
    # Instantiate the telescope detector - with alignment enabled
    decorators = detector.contextDecorators()
    generators = {}
    for m in misalignments:
        m.addToGenerator(generators)

    # now add some boilerplate code to make this happen
    alignDecoConfig = AlignmentDecorator.Config()
    dg = acts.GeometryContext.dangerouslyDefaultConstruct()
    alignDecoConfig.nominalStore = GeoIdAlignmentStore(
        trackingGeometry, acts.GeometryContext.dangerouslyDefaultConstruct()
    )
    alignDecoConfig.iovGenerators = [((0, 10000000), generators)]
    alignDecoConfig.target = AlignmentDecorator.Target.eSim
    alignDeco = AlignmentDecorator(alignDecoConfig, acts.logging.WARNING)

    seq.addContextDecorator(alignDeco)


def addTrackingSequence(s, field, detector, outputDirPerf=".", writePerf=True):
    u = acts.UnitConstants

    rnd = RandomNumbers(seed=42)

    trackingGeometry = detector.trackingGeometry()

    # Run particle gun and fire some muons at our telescope
    addParticleGun(
        s,
        MomentumConfig(
            10 * u.GeV,
            100 * u.GeV,
            transverse=True,
        ),
        EtaConfig(-0.3, 0.3),
        # aim roughly along +Y...
        PhiConfig(60 * u.degree, 120 * u.degree),
        ParticleConfig(1, acts.PdgParticle.eMuon, randomizeCharge=True),
        vtxGen=GaussianVertexGenerator(
            mean=acts.Vector4(0, 0, 0, 0),
            stddev=acts.Vector4(5.0 * u.mm, 0.0 * u.mm, 5.0 * u.mm, 0.0 * u.ns),
        ),
        multiplicity=1,
        rnd=rnd,
    )
    # fast sim
    addFatras(
        s,
        trackingGeometry,
        field,
        enableInteractions=True,
        outputDirRoot=None,
        outputDirCsv=None,
        outputDirObj=None,
        rnd=rnd,
    )

    # digitise with the default 50x50 pixel config
    srcdir = Path(__file__).resolve().parent.parent.parent.parent
    addDigitization(
        s,
        trackingGeometry,
        field,
        digiConfigFile=srcdir / "Examples/Configs/telescope-digi-smearing-config.json",
        outputDirRoot=None,
        outputDirCsv=None,
        rnd=rnd,
    )
    addDigiParticleSelection(
        s,
        ParticleSelectorConfig(
            measurements=(3, None),
            removeNeutral=True,
        ),
    )

    # Run grid seeder
    addSeeding(
        s,
        trackingGeometry,
        field,
        # Settings copied from existing snippet, slightly adapted
        seedFinderConfigArg=SeedFinderConfigArg(
            r=(20 * u.mm, 200 * u.mm),
            deltaR=(1 * u.mm, 300 * u.mm),
            collisionRegion=(-250 * u.mm, 250 * u.mm),
            z=(-100 * u.mm, 100 * u.mm),
            maxSeedsPerSpM=1,
            sigmaScattering=5,
            radLengthPerSeed=0.1,
            minPt=0.5 * u.GeV,
            impactMax=3 * u.mm,
        ),
        # why do we need to specify this here again? Not taken from event context?
        seedFinderOptionsArg=SeedFinderOptionsArg(bFieldInZ=2 * u.T),
        seedingAlgorithm=SeedingAlgorithm.GridTriplet,
        initialSigmas=[
            3 * u.mm,
            3 * u.mm,
            1 * u.degree,
            1 * u.degree,
            0 * u.e / u.GeV,
            1 * u.ns,
        ],
        initialSigmaQoverPt=0.1 * u.e / u.GeV,
        initialSigmaPtRel=0.1,
        initialVarInflation=[1.0] * 6,
        # This file should be adapted if you add layers and want to include
        # them in the seeding.
        geoSelectionConfigFile=srcdir
        / "Examples/Configs/telescope-seeding-config.json",
        outputDirRoot=None,
    )

    # Add CKF track finding
    addCKFTracks(
        s,
        trackingGeometry,
        field,
        TrackSelectorConfig(),
        CkfConfig(
            chi2CutOffMeasurement=150.0,
            chi2CutOffOutlier=250.0,
            numMeasurementsCutOff=50,
            seedDeduplication=(True),
            stayOnSeed=True,
        ),
        outputDirRoot=outputDirPerf,
        writePerformance=writePerf,
        writeTrackSummary=writePerf,
        writeTrackStates=writePerf,
    )


def addODDSequence(
    s,
    field,
    detector,
    outputDirPerf=".",
    writePerf=True,
    material_config=None,
    digi_config=None,
):

    rnd = acts.examples.RandomNumbers(seed=42)
    outputDir = outputDirPerf
    geoDir = getOpenDataDetectorDirectory()
    actsDir = Path(__file__).parent.parent.parent.parent
    # acts.examples.dump_args_calls()  # show python binding calls

    oddDigiConfig = (
        digi_config
        if digi_config
        else actsDir / "Examples/Configs/odd-digi-smearing-config.json"
    )

    oddSeedingSel = actsDir / "Examples/Configs/odd-seeding-config.json"

    trackingGeometry = detector.trackingGeometry()
    decorators = detector.contextDecorators()

    u = acts.UnitConstants
    if True:
        addParticleGun(
            s,
            MomentumConfig(
                10 * u.GeV,
                100 * u.GeV,
                transverse=True,
            ),
            EtaConfig(-3.0, 3.0),
            PhiConfig(0.0, 360.0 * u.degree),
            ParticleConfig(4, acts.PdgParticle.eMuon, randomizeCharge=True),
            vtxGen=acts.examples.GaussianDisplacedVertexPositionGenerator(
                rMean=50.0,
                rStdDev=50.0 * u.mm,
                zMean=2,
                zStdDev=55.5 * u.mm,
                tMean=0,
                tStdDev=1.0 * u.ns,
            ),
            multiplicity=10,
            rnd=rnd,
        )
    else:
        addPythia8(
            s,
            hardProcess=["Top:qqbar2ttbar=on"],
            npileup=0,
            vtxGen=acts.examples.GaussianDisplacedVertexPositionGenerator(
                rMean=50.0,
                rStdDev=50.0 * u.mm,
                zMean=2,
                zStdDev=55.5 * u.mm,
                tMean=0,
                tStdDev=5.0 * u.ns,
            ),
            rnd=rnd,
            outputDirRoot=None,
            outputDirCsv=None,
        )

    addGenParticleSelection(
        s,
        ParticleSelectorConfig(
            rho=(0.0, 24 * u.mm),
            absZ=(0.0, 1.0 * u.m),
            eta=(-3.0, 3.0),
            pt=(150 * u.MeV, None),
        ),
    )

    addFatras(
        s,
        trackingGeometry,
        field,
        enableInteractions=True,
        outputDirRoot=None,
        outputDirCsv=None,
        outputDirObj=None,
        rnd=rnd,
    )

    addDigitization(
        s,
        trackingGeometry,
        field,
        digiConfigFile=oddDigiConfig,
        outputDirRoot=None,
        outputDirCsv=None,
        rnd=rnd,
    )

    addDigiParticleSelection(
        s,
        ParticleSelectorConfig(
            pt=(1.0 * u.GeV, None),
            eta=(-3.0, 3.0),
            measurements=(9, None),
            removeNeutral=True,
        ),
    )

    addSeeding(
        s,
        trackingGeometry,
        field,
        initialSigmas=[
            1 * u.mm,
            1 * u.mm,
            1 * u.degree,
            1 * u.degree,
            0 * u.e / u.GeV,
            1 * u.ns,
        ],
        initialSigmaQoverPt=0.1 * u.e / u.GeV,
        initialSigmaPtRel=0.1,
        initialVarInflation=[1.0] * 6,
        particleHypothesis=acts.ParticleHypothesis.muon,
        geoSelectionConfigFile=oddSeedingSel,
        outputDirRoot=None,
        outputDirCsv=None,
        logLevel=acts.logging.INFO,
    )

    addCKFTracks(
        s,
        trackingGeometry,
        field,
        TrackSelectorConfig(
            pt=(1.0 * u.GeV if False else 0.0, None),
            absEta=(None, 3.0),
            loc0=(-4.0 * u.mm, 4.0 * u.mm),
            nMeasurementsMin=7,
            maxHoles=2,
            maxOutliers=2,
        ),
        CkfConfig(
            chi2CutOffMeasurement=15.0,
            chi2CutOffOutlier=25.0,
            numMeasurementsCutOff=2,
            seedDeduplication=True,
            stayOnSeed=True,
            pixelVolumes=[16, 17, 18],
            stripVolumes=[23, 24, 25],
            maxPixelHoles=1,
            maxStripHoles=2,
            constrainToVolumes=[
                2,  # beam pipe
                32,
                4,  # beam pip gap
                16,
                17,
                18,  # pixel
                20,  # PST
                23,
                24,
                25,  # short strip
                26,
                8,  # long strip gap
                28,
                29,
                30,  # long strip
            ],
        ),
        outputDirRoot=outputDir if writePerf else None,
        writePerformance=writePerf,
        writeTrackSummary=writePerf,
        writeTrackStates=writePerf,
        outputDirCsv=None,
        writeCovMat=True,
        logLevel=acts.logging.INFO,
    )

    addAmbiguityResolution(
        s,
        AmbiguityResolutionConfig(
            maximumSharedHits=3, maximumIterations=1000000, nMeasurementsMin=7
        ),
        outputDirRoot=outputDir if writePerf else None,
        outputDirCsv=None,
        writeCovMat=True,
    )

    addVertexFitting(
        s,
        field,
        vertexFinder=VertexFinder.AMVF,
        outputDirRoot=outputDir if writePerf else None,
        outputDirCsv=None,
    )
