import numpy as np
import matplotlib.pyplot as plt
from enum import IntEnum
import os
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
import awkward as ak
import uproot
from dataclasses import dataclass, field
from pathlib import Path


def plotAlignImpacts(
    labels,
    centralValues,
    sigmas,
    formatDicts,
    fname="align_impacts",
    scaleRot=True,
    title=None,
    xLim=None,
    extraText=None,
):
    """
    "Impacts plot" style comparison of the alignment corrections.

    Each row of the Y axis is a parameter (layer, coordinate).
    The X axis is the correction in mm,
    centred at zero.

    Parameters
    ----------
    labels: 1D array of parameter labels - defines the number nLabels of vertical entries
    centralValues: 2D array of shape (nSeries, nLabels) - central parameter values for each series
    sigmas: 2D array of shape (nSeries, nLabels) - parameter uncertainty values for each series
    formatDicts: 1D list of dicts, length nSeries - format and label settings for each series
    fname: file name to save the plot
    title: a title to plot
    xLim: an x-axis range limit

    Sign convention: the correction is drawn exactly as the fits return it.
    If truth is the INJECTED displacement, the expected correction is its
    opposite; pass -truth if you want to superimpose them.
    """
    nParams = len(labels)
    nSeries = len(formatDicts)
    assert centralValues.shape[0] == nSeries
    assert centralValues.shape[1] == nParams
    assert sigmas.shape[1] == nParams
    assert sigmas.shape[1] == nParams

    # inputs are in mm / radians - rescale to um / mrad here
    centralValues = centralValues * 1000.0
    sigmas = sigmas * 1000.0

    if scaleRot:
        # scale up rots for visualisation
        for ix in range(3, 6):
            for index in range(int(centralValues.shape[1] / 6)):
                centralValues[:, index * 6 + ix] *= 100
                sigmas[:, index * 6 + ix] *= 100
    # ---- figure: height proportional to the number of rows
    height = max(4.5, 0.34 * nParams + 1.4)
    fig, ax = plt.subplots(figsize=(7.5, height))

    # ---- zero line
    yPos = np.asarray(range(nParams), int) + 1
    ax.axvline(0.0, color="k", lw=1.1, zorder=2)
    offsetY = 0.3 / nSeries
    offsetSteps = nSeries - 1
    offsetStep = offsetSteps / 2
    for thing in range(nSeries):
        yPositions = yPos - offsetStep * offsetY
        means = centralValues[thing, :]
        errors = sigmas[thing, :]
        format = formatDicts[thing]
        hasErrs = np.count_nonzero(errors)
        if not hasErrs:
            ax.plot(means, yPositions, **format)
        else:
            ax.errorbar(means, yPositions, xerr=errors, **format)
        offsetStep -= 1

    # ---- axes
    ax.set_yticks(yPos)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_ylim(yPos[-1] + 0.6, yPos[0] - 0.6)  # row 0 at the top
    ax.set_xlabel("Alignment correction [um / mrad]", fontsize=14)
    ax.grid(axis="x", ls=":", color="0.8", zorder=0)

    ax.set_ylabel(
        "Alignment parameter", fontsize=14
    )  # ---- horizontal separators between modules (every 6 parameters)
    for y in range(6, nParams, 6):
        ax.axhline(
            y + 0.5,
            color="0.5",
            linestyle="--",
            linewidth=0.8,
            alpha=0.4,
            zorder=1,
        )

    ax.set_axisbelow(True)

    if xLim is not None:
        ax.set_xlim(*xLim)

    if title:
        ax.set_title(title, fontsize=11)
    ax.legend(
        loc="lower left",
        bbox_to_anchor=(0.54, 1.001),
        ncol=2,
        frameon=False,
        fontsize=11,
        framealpha=0.95,
    )
    if extraText is not None:
        ax.text(
            0.00,
            1.01,
            "\n".join(extraText),
            transform=ax.transAxes,
            fontsize=11,
            ha="left",
            verticalalignment="bottom",
        )
    if scaleRot:
        ax.text(
            0.02,
            0.01,
            "Rotations magnified by\nfactor 100",
            transform=ax.transAxes,
            fontsize=10,
            ha="left",
            fontweight="bold",
            fontstyle="italic",
            verticalalignment="bottom",
        )
    fig.subplots_adjust(top=0.88)
    fig.savefig(str(fname) + ".png", dpi=150, bbox_inches="tight")
    fig.savefig(str(fname) + ".pdf", bbox_inches="tight")
    return fig, ax


# translate the Millepede-style 1-indexed doF
# labels to descriptive strings, following
# the (tx,ty,tz,rx,ry,rz) rigid body convention.
# the (-indexed) elements of fixedModules
# are assumed to be missing in the label list
# and will be accounted for (e.g. if 0 and 2 are
# marked as fixed,
# the assigned numbers in the labels will be 1,3,4,...
def telescopeDofLabels(numericalLabels, fixedModules=[]):
    alphaNumLabels = []

    moduleIds = []
    nOffset = 0
    for l in numericalLabels:
        theId = int((l - 1) / 6)
        if theId not in moduleIds:
            currentID = theId + nOffset
            if currentID in fixedModules:
                nOffset += 1
                currentID += 1
            moduleIds += [theId]
        subx = int((l - 1) % 6)
        pars = ["tx", "ty", "tz", "rx", "ry", "rz"]
        alphaNumLabels += [f"Module {currentID} {pars[subx]}"]
    return alphaNumLabels


# Geometry identifier handling for the hit-level plots.
# A geometry identifier can be given either as an acts.GeometryIdentifier
# (or anything else with .volume / .layer / .sensitive attributes), or
# as a (volume, layer, sensitive) tuple. In the tuple form, a component
# set to None acts as a wildcard, e.g. (1, 2, None) selects all sensitive
# surfaces of layer 2 in volume 1.
# See Core/include/Acts/Geometry/GeometryIdentifier.hpp for the definition.
def _geoIdTuple(geoId):
    if all(hasattr(geoId, a) for a in ("volume", "layer", "sensitive")):
        return (int(geoId.volume), int(geoId.layer), int(geoId.sensitive))
    vol, lay, sen = geoId
    return tuple(None if x is None else int(x) for x in (vol, lay, sen))


def geoIdString(geoId):
    vol, lay, sen = _geoIdTuple(geoId)
    fmt = lambda x: "*" if x is None else str(x)
    return f"vol={fmt(vol)}|lay={fmt(lay)}|sen={fmt(sen)}"


# Above this many identifiers, plot titles only show their total
# number instead of listing them (we may select thousands of modules)
maxGeoIdsInTitle = 4


# Plot title describing a selection of geometry identifiers: the
# individual identifiers if there are at most maxIds of them, otherwise
# just the total number of modules
def geoIdTitle(geoIds, maxIds=None):
    maxIds = maxGeoIdsInTitle if maxIds is None else maxIds
    if len(geoIds) <= maxIds:
        return ", ".join(geoIdString(g) for g in geoIds)
    return f"{len(geoIds)} modules"


def _geoIdFileTag(geoId):
    vol, lay, sen = _geoIdTuple(geoId)
    fmt = lambda x: "any" if x is None else str(x)
    return f"vol{fmt(vol)}_lay{fmt(lay)}_sen{fmt(sen)}"


# Read unbiased hit residuals (measurement - unbiased track prediction, in mm)
# from a RootTrackStatesWriter ntuple, for hits on any of the given
# geometry identifiers (see _geoIdTuple for the accepted forms).
def readUnbiasedHitResiduals(fname, geoIds, tree="trackstates"):
    geoIds = [_geoIdTuple(g) for g in geoIds]
    assert len(geoIds) > 0, "need at least one geometry identifier to select hits"
    ntuple = uproot.open(fname)[tree].arrays(
        [
            "volume_id",
            "layer_id",
            "module_id",
            "unbiased",
            "l_x_hit",
            "l_y_hit",
            "eLOC0_ubs",
            "eLOC1_ubs",
        ]
    )
    # work on flat per-hit arrays - we flatten the selected residuals anyway
    flat = {b: ak.to_numpy(ak.flatten(ntuple[b])) for b in ntuple.fields}
    # construct the surface mask, to select all surfaces we wish to include:
    # a hit is kept if it matches any of the identifiers
    surfaceMask = _geoIdMask(
        flat["volume_id"], flat["layer_id"], flat["module_id"], geoIds
    )
    # add a requirement for an unbiased track fit to be stored
    selection = flat["unbiased"].astype(bool) & surfaceMask
    # now calculate the residuals for the selection we specified
    out = {}
    for coord, (meas, pred) in {
        "loc0": ("l_x_hit", "eLOC0_ubs"),
        "loc1": ("l_y_hit", "eLOC1_ubs"),
    }.items():
        r = (flat[meas][selection] - flat[pred][selection]).astype(float)
        out[coord] = r[np.isfinite(r)]
    return out


# Bit layout of the (volume, layer, sensitive) fields in the packed key,
# following Acts::GeometryIdentifier (volume / layer / sensitive masks)
_geoIdShifts = (56, 36, 8)


# Boolean mask of the hits (flat volume / layer / sensitive arrays) that
# match any of the (volume, layer, sensitive) tuples in geoIds.
# Each hit and identifier is packed into one integer key, so that the
# matching is a single np.isin per wildcard pattern rather than one pass
# over all hits per identifier. Wildcard (None) fields are left out of
# the key; identifiers are grouped by which fields they leave out.
def _geoIdMask(volume, layer, sensitive, geoIds):
    fields = [np.asarray(x, dtype=np.uint64) for x in (volume, layer, sensitive)]
    patterns = {}
    for geoId in geoIds:
        used = tuple(v is not None for v in geoId)
        patterns.setdefault(used, []).append(geoId)
    mask = np.zeros(len(fields[0]), dtype=bool)
    for used, ids in patterns.items():
        if not any(used):  # full wildcard: all hits
            return np.ones(len(fields[0]), dtype=bool)
        hitKeys = np.zeros(len(fields[0]), dtype=np.uint64)
        idKeys = np.zeros(len(ids), dtype=np.uint64)
        for i, (isUsed, shift) in enumerate(zip(used, _geoIdShifts)):
            if not isUsed:
                continue
            hitKeys |= fields[i] << np.uint64(shift)
            idKeys |= np.array([g[i] for g in ids], dtype=np.uint64) << np.uint64(shift)
        mask |= np.isin(hitKeys, idKeys)
    return mask


# Superimpose the unbiased hit residual distributions of several
# trackstates ntuples (e.g. before / after alignment).
# files, formats: lists of equal length. Formats should at least include
# 'label' (for the legend), plus any desired formatting args.
# geoIds: geometry identifiers of the surfaces to include, as
#         acts.GeometryIdentifier or (volume, layer, sensitive) tuples
#         (None = wildcard). For the telescope, use
#         alignmentExampleUtils.telescopeGeoIds().
# ranges: optional {"loc0": (lo, hi), "loc1": (lo, hi)} in um
# title: optional plot title, defaults to geoIdTitle(geoIds), i.e. a listing
#        of the identifiers, or only their number if there are more than
#        maxGeoIdsInTitle of them
def plotUnbiasedResiduals(
    files,
    formats,
    geoIds,
    fname="UnbiasedResiduals",
    nBins=100,
    ranges=None,
    extraText=None,
    title=None,
):
    assert len(files) == len(formats)
    geoIds = list(geoIds)
    data = [readUnbiasedHitResiduals(str(f), geoIds) for f in files]
    if title is None:
        title = geoIdTitle(geoIds)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, coord in zip(axes, ["loc0", "loc1"]):
        samples = [d[coord] * 1.0e3 for d in data]  # mm -> um

        # x axis ranges
        if ranges is not None and coord in ranges:
            lo, hi = ranges[coord]
        else:
            lo, hi = _symmetricRange(samples)

        _drawHistOverlay(ax, samples, formats, lo, hi, nBins, "um")
        ax.set_xlabel(f"Unbiased residual {coord} (meas - track) [um]", fontsize=13)
        ax.set_ylabel("Hits / bin", fontsize=13)
        ax.set_title(title, fontsize=11, loc="right")
    _finaliseFigure(fig, fname, extraText)
    return data


# symmetric default x range: 99th percentile of |x| of the first
# (reference) sample, falling back to all samples if it is empty
def _symmetricRange(samples):
    ref = samples[0] if len(samples[0]) else np.concatenate(samples)
    half = np.percentile(np.abs(ref), 99) if len(ref) else 1.0
    return -half, half


# Overlay one histogram per sample on ax, with mean / RMS added to the
# legend label. formats: list of dicts with at least 'label', all other
# keys are passed on to ax.hist.
def _drawHistOverlay(ax, samples, formats, lo, hi, nBins, unit):
    bins = np.linspace(lo, hi, nBins + 1)
    # draw the contributions one by one
    for r, fmt in zip(samples, formats):
        # We require at least a legend label
        assert "label" in fmt.keys()
        # get mean and RMS for added printout
        mean = np.mean(r) if len(r) else np.nan
        rms = np.std(r) if len(r) else np.nan
        ax.hist(
            np.clip(r, lo, hi),  # fold over/underflow into edge bins
            bins=bins,
            # modify label on the fly to add mean/RMS
            **{k: v for k, v in fmt.items() if k != "label"},
            label=f"{fmt['label']}: $\\mu$ = {mean:.1f} {unit}, RMS = {rms:.1f} {unit}",
        )
    ax.axvline(0.0, color="0.5", lw=0.8, ls="--", zorder=0)
    ax.set_xlim(lo, hi)
    ax.grid(ls=":", color="0.8", zorder=0)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", frameon=False, fontsize=8.5)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.3)


def _finaliseFigure(fig, fname, extraText):
    if extraText is not None:
        fig.text(0.01, 1.0, "\n".join(extraText), fontsize=11, ha="left", va="bottom")
    fig.tight_layout()
    fig.savefig(str(fname) + ".png", dpi=150, bbox_inches="tight")
    fig.savefig(str(fname) + ".pdf", bbox_inches="tight")
    plt.close(fig)


# Perigee track parameters stored by the RootTrackSummaryWriter.
# key -> (residual branch, pull branch, truth key, display scale, unit, label)
# Residuals are (fit - truth). q/p is shown relative to |q/p_true|.
trackParameterInfo = {
    "d0": ("res_eLOC0_fit", "pull_eLOC0_fit", "d0", 1.0e3, "um", "d0"),
    "z0": ("res_eLOC1_fit", "pull_eLOC1_fit", "z0", 1.0e3, "um", "z0"),
    "phi": ("res_ePHI_fit", "pull_ePHI_fit", "phi", 1.0e3, "mrad", "$\\phi$"),
    "theta": ("res_eTHETA_fit", "pull_eTHETA_fit", "theta", 1.0e3, "mrad", "$\\theta$"),
    "qop": ("res_eQOP_fit", "pull_eQOP_fit", "p", 1.0e2, "%", "$\\Delta$(q/p) / |q/p|"),
}

# truth key -> (branch, axis label incl. unit)
truthVariableInfo = {
    "d0": ("t_d0", "true d0 [mm]"),
    "z0": ("t_z0", "true z0 [mm]"),
    "phi": ("t_phi", "true $\\phi$ [rad]"),
    "theta": ("t_theta", "true $\\theta$ [rad]"),
    "eta": ("t_eta", "true $\\eta$"),
    "p": ("t_p", "true p [GeV]"),
    "pT": ("t_pT", "true p$_T$ [GeV]"),
}


# Read the per-track perigee residuals, pulls and truth parameters
# from a RootTrackSummaryWriter ntuple. Residuals are in native units
# (mm / rad), the q/p residual is relative to |q/p_true|.
# Only tracks with fitted parameters and a truth match (finite residuals)
# are kept
def readTrackParameterResiduals(fname, tree="tracksummary"):
    branches = ["hasFittedParams", "t_charge"]
    branches += [v[0] for v in trackParameterInfo.values()]
    branches += [v[1] for v in trackParameterInfo.values()]
    branches += [v[0] for v in truthVariableInfo.values()]
    ntuple = uproot.open(fname)[tree].arrays(list(dict.fromkeys(branches)))
    # one entry per event -> flatten to one entry per track
    flat = {b: ak.to_numpy(ak.flatten(ntuple[b])).astype(float) for b in ntuple.fields}

    res = {k: flat[v[0]].copy() for k, v in trackParameterInfo.items()}
    # relative q/p residual. Normalise to |q/p_true| rather than q/p_true:
    # a charge-independent q/p offset (e.g. a sagitta-type weak mode) then
    # stays a coherent shift instead of flipping sign with the charge.
    res["qop"] /= np.abs(flat["t_charge"] / flat["t_p"])
    pull = {k: flat[v[1]] for k, v in trackParameterInfo.items()}
    truth = {k: flat[v[0]] for k, v in truthVariableInfo.items()}

    selection = flat["hasFittedParams"].astype(bool)
    for r in res.values():
        selection &= np.isfinite(r)
    return {
        "res": {k: v[selection] for k, v in res.items()},
        "pull": {k: v[selection] for k, v in pull.items()},
        "truth": {k: v[selection] for k, v in truth.items()},
    }


# Superimpose the residual (fit - truth) distribution of one perigee track
# parameter for several track summary ntuples (e.g. before / after alignment).
# files, formats: as for plotUnbiasedResiduals.
# param: key of trackParameterInfo
# xRange: optional (lo, hi) in display units
def plotTrackParameterResidual(
    files,
    formats,
    param,
    fname=None,
    nBins=100,
    xRange=None,
    extraText=None,
    data=None,
):
    assert len(files) == len(formats)
    _, _, _, scale, unit, label = trackParameterInfo[param]
    if data is None:
        data = [readTrackParameterResiduals(str(f)) for f in files]
    samples = [d["res"][param] * scale for d in data]

    lo, hi = xRange if xRange is not None else _symmetricRange(samples)
    fig, ax = plt.subplots(figsize=(7, 5))
    _drawHistOverlay(ax, samples, formats, lo, hi, nBins, unit)
    ax.set_xlabel(f"Residual {label} (fit - truth) [{unit}]", fontsize=13)
    ax.set_ylabel("Tracks / bin", fontsize=13)
    ax.set_title("Perigee parameters", fontsize=11, loc="right")
    _finaliseFigure(fig, fname or f"TrackParameterResidual_{param}", extraText)
    return data


# Only these format keys carry over from the histogram formats to errorbars
_errorbarKeys = ("label", "color", "marker", "markersize", "alpha")


# Draw the mean, width (RMS) or pull width of the residual of one perigee
# track parameter, as a function of a true track parameter, for several
# track summary ntuples.
# quantity: "mean", "width" or "pullWidth"
# xVar: key of truthVariableInfo
# xRange: optional (lo, hi) of the truth variable, defaults to the
#         1st - 99th percentile of the first sample
# Bins with fewer than minEntries tracks are skipped.
def plotTrackParameterVsTruth(
    files,
    formats,
    param,
    xVar,
    quantity,
    fname=None,
    nBinsX=10,
    xRange=None,
    minEntries=10,
    extraText=None,
    data=None,
):
    assert len(files) == len(formats)
    assert quantity in ("mean", "width", "pullWidth")
    _, _, _, scale, unit, label = trackParameterInfo[param]
    if data is None:
        data = [readTrackParameterResiduals(str(f)) for f in files]

    if xRange is None:
        xRef = data[0]["truth"][xVar]
        xRange = np.percentile(xRef, [1, 99]) if len(xRef) else (0.0, 1.0)
    edges = np.linspace(xRange[0], xRange[1], nBinsX + 1)
    centres = 0.5 * (edges[1:] + edges[:-1])
    halfWidth = 0.5 * (edges[1:] - edges[:-1])

    fig, ax = plt.subplots(figsize=(7, 5))
    nSamples = len(data)
    for i, (d, fmt) in enumerate(zip(data, formats)):
        assert "label" in fmt.keys()
        if quantity == "pullWidth":
            y = d["pull"][param]
        else:
            y = d["res"][param] * scale
        x = d["truth"][xVar]
        idx = np.digitize(x, edges) - 1
        val = np.full(nBinsX, np.nan)
        err = np.full(nBinsX, np.nan)
        for b in range(nBinsX):
            yb = y[(idx == b) & np.isfinite(y)]
            n = len(yb)
            if n < minEntries:
                continue
            if quantity == "mean":
                val[b] = np.mean(yb)
                err[b] = np.std(yb) / np.sqrt(n)
            else:
                val[b] = np.std(yb)
                err[b] = val[b] / np.sqrt(2 * n)
        style = {k: v for k, v in fmt.items() if k in _errorbarKeys}
        style.setdefault("marker", "o")
        style.setdefault("markersize", 4)
        # small horizontal offsets so overlapping points stay visible
        shift = (i - 0.5 * (nSamples - 1)) * 0.15 * halfWidth
        ax.errorbar(
            centres + shift, val, xerr=halfWidth, yerr=err, linestyle="none", **style
        )

    if quantity == "mean":
        ax.axhline(0.0, color="0.5", lw=0.8, ls="--", zorder=0)
        ax.set_ylabel(f"Mean residual {label} [{unit}]", fontsize=13)
    elif quantity == "width":
        ax.set_ylabel(f"RMS residual {label} [{unit}]", fontsize=13)
        ax.set_ylim(0, ax.get_ylim()[1] * 1.3)
    else:
        ax.axhline(1.0, color="0.5", lw=0.8, ls="--", zorder=0)
        ax.set_ylabel(f"Pull width {label}", fontsize=13)
        ax.set_ylim(0, max(2.0, ax.get_ylim()[1] * 1.3))
    ax.set_xlabel(truthVariableInfo[xVar][1], fontsize=13)
    ax.set_xlim(edges[0], edges[-1])
    ax.grid(ls=":", color="0.8", zorder=0)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", frameon=False, fontsize=8.5)
    ax.set_title("Perigee parameters", fontsize=11, loc="right")
    _finaliseFigure(
        fig, fname or f"TrackParameter_{quantity}_{param}_vs_{xVar}", extraText
    )
    return data


# One reconstruction scenario to compare in the performance plots
# (e.g. "before alignment"). directory is the outputDirPerf of its tracking
# sequence, containing the track states / track summary ntuples.
# fmt holds the matplotlib formatting args (the label is added from label).
@dataclass
class PerformanceScenario:
    label: str
    directory: Path
    fmt: dict = field(default_factory=dict)

    def trackStatesFile(self, name="trackstates_ckf.root"):
        return Path(self.directory) / name

    def trackSummaryFile(self, name="tracksummary_ckf.root"):
        return Path(self.directory) / name

    def format(self):
        return {**self.fmt, "label": self.label}


# plotting for unbiased residuals: one plot per geometry identifier
# (doSingleSurfaces) and / or one with all of them combined
# (doCombinedSurfaces), in plotDir.
# geoIds: as for plotUnbiasedResiduals, e.g.
#         alignmentExampleUtils.telescopeGeoIds(nLayers)
def drawResiduals(
    scenarios,
    geoIds,
    plotDir=Path("UnbiasedResiduals"),
    doSingleSurfaces=True,
    doCombinedSurfaces=True,
    extraText=None,
):
    os.makedirs(plotDir, exist_ok=True)
    geoIds = list(geoIds)
    files = [sc.trackStatesFile() for sc in scenarios]
    formats = [sc.format() for sc in scenarios]
    if doSingleSurfaces:
        for geoId in geoIds:
            plotUnbiasedResiduals(
                files,
                formats,
                geoIds=[geoId],
                fname=Path(plotDir) / _geoIdFileTag(geoId),
                extraText=extraText,
            )
    if doCombinedSurfaces:
        plotUnbiasedResiduals(
            files,
            formats,
            geoIds=geoIds,
            fname=Path(plotDir) / "allSurfaces",
            extraText=extraText,
        )


# plotting for the perigee track parameter residuals w.r.t. truth:
# one residual histogram per parameter in plotDir
def drawTrackParameterResiduals(
    scenarios,
    plotDir=Path("TrackParameterResiduals"),
    extraText=None,
):
    os.makedirs(plotDir, exist_ok=True)
    files = [sc.trackSummaryFile() for sc in scenarios]
    formats = [sc.format() for sc in scenarios]
    data = [readTrackParameterResiduals(str(f)) for f in files]
    for param in trackParameterInfo:
        plotTrackParameterResidual(
            files,
            formats,
            param,
            fname=Path(plotDir) / f"residual_{param}",
            extraText=extraText,
            data=data,
        )


# plotting for the perigee track parameter performance as a function
# of the true track parameters: one plot per (quantity, parameter, truth
# variable), in plotDir/<quantity>/<param>_vs_<xVar>
def drawTrackParameterVsTruth(
    scenarios,
    plotDir=Path("TrackParameterVsTruth"),
    xVars=("d0", "z0", "phi", "eta", "p"),
    nBinsX=10,
    extraText=None,
):
    files = [sc.trackSummaryFile() for sc in scenarios]
    formats = [sc.format() for sc in scenarios]
    data = [readTrackParameterResiduals(str(f)) for f in files]
    for quantity in ("mean", "width", "pullWidth"):
        os.makedirs(Path(plotDir) / quantity, exist_ok=True)
        for param in trackParameterInfo:
            for xVar in xVars:
                plotTrackParameterVsTruth(
                    files,
                    formats,
                    param,
                    xVar,
                    quantity,
                    fname=Path(plotDir) / quantity / f"{param}_vs_{xVar}",
                    nBinsX=nBinsX,
                    extraText=extraText,
                    data=data,
                )


# One series of alignment parameters to show in the alignment result
# ("impacts") plot, e.g. a solver result or the injected misalignment.
# values / sigmas: Millepede label -> value / uncertainty (mm / rad).
# Series without uncertainties are drawn as plain markers.
# fmt holds the matplotlib formatting args (the label is added from label).
@dataclass
class AlignmentResultSeries:
    label: str
    values: dict
    sigmas: dict = field(default_factory=dict)
    fmt: dict = field(default_factory=dict)

    # build from a readMillePedeResult output.
    # sign: use -1 for Millepede-II, which uses the opposite sign convention
    @classmethod
    def fromMillepede(cls, label, params, fmt=None, sign=1.0):
        return cls(
            label,
            {p.label: sign * p.val for p in params},
            {p.label: p.sigma for p in params},
            dict(fmt or {}),
        )

    def format(self):
        return {**self.fmt, "label": self.label}


# Remove the components of the parameter vector `values` (label -> value)
# along the directions blinded by the equality constraints
# (each with .labelsAndWeights), i.e. project it into the sub-space
# permitted by the constraints. Returns a new label -> value dict.
def projectOutConstraints(values, constraints):
    if len(constraints) == 0:
        return dict(values)
    labels = set(values.keys())
    for constraint in constraints:
        labels.update(label for label, _ in constraint.labelsAndWeights)
    labels = sorted(labels)
    index = {label: i for i, label in enumerate(labels)}
    vec = np.array([values.get(label, 0.0) for label in labels], dtype=float)
    # matrix of the blind directions (constraints as columns)
    blindSpace = np.zeros(shape=(len(labels), len(constraints)), dtype=float)
    for i, constraint in enumerate(constraints):
        for label, weight in constraint.labelsAndWeights:
            blindSpace[index[label], i] = weight
    vec = vec - blindSpace @ np.linalg.solve(
        blindSpace.T @ blindSpace, blindSpace.T @ vec
    )
    return {label: vec[i] for i, label in enumerate(labels)}


# Draw an alignment result ("impacts") plot comparing several
# AlignmentResultSeries, drawn in the order given.
# The label axis is the sorted union of all series' labels; series
# missing a label are drawn at zero there.
# fixedLayers: telescope layers excluded from the fit, used to
# name the parameters (see telescopeDofLabels).
def drawAlignmentResult(
    series,
    fixedLayers=None,
    fname="AlignmentResults",
    title=None,
    xLim=None,
    extraText=None,
):
    labels = sorted(set().union(*(s.values.keys() for s in series)))
    central = np.zeros(shape=(len(series), len(labels)), dtype=float)
    sigma = np.zeros(shape=(len(series), len(labels)), dtype=float)
    for i, s in enumerate(series):
        central[i] = [s.values.get(label, 0.0) for label in labels]
        sig = np.array([s.sigmas.get(label, 0.0) for label in labels], dtype=float)
        # only keep meaningful uncertainties
        sigma[i] = np.where(np.isfinite(sig) & (sig > 0), sig, 0.0)
    plotAlignImpacts(
        telescopeDofLabels(np.array(labels, dtype=float), fixedLayers or []),
        central,
        sigma,
        [s.format() for s in series],
        fname,
        title=title,
        xLim=xLim,
        extraText=extraText,
    )


if __name__ == "__main__":

    labels = np.array([1, 2, 3, 4], int)
    centralValues = np.zeros(dtype=float, shape=(3, len(labels)))
    sigmas = np.zeros(dtype=float, shape=(3, len(labels)))
    centralValues[0] = [-0.11, 0.1, 0.0, 0.09]
    centralValues[1] = [-0.12, 0.08, 0.0, 0.11]
    centralValues[2] = [-0.1, 0.1, 0.0, 0.1]
    sigmas[0] = [0.015, 0.015, 0.015, 0.015]
    sigmas[1] = [0.015, 0.015, 0.015, 0.015]
    formatDicts = [
        {"label": "Series 1", "fmt": "o", "color": "k", "markersize": 5},
        {"label": "Series 2", "fmt": "o", "color": "blue", "markersize": 5},
        {
            "label": "Truth",
            "marker": "s",
            "markeredgecolor": "#f31d1d",
            "markerfacecolor": "none",
            "linestyle": "none",
            "markersize": 11,
            "markeredgewidth": 1.6,
        },
    ]

    plotAlignImpacts(
        labels,
        centralValues,
        sigmas,
        formatDicts,
        fname="testImpacts",
        title=None,
        xLim=None,
    )
