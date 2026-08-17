"""
NAROO Pipeline, Redesign
"""

import sys
import pathlib
import argparse
import numpy as np
from scipy.signal import medfilt, savgol_filter
from scipy.signal import convolve as sp_convolve
from scipy.ndimage import gaussian_filter1d, median_filter as _medfilt1d
from scipy.interpolate import UnivariateSpline

from Redesign.geometry_process  import GeometryProcess
from Redesign.waves_calibration import waves_calibration
from Redesign.utils             import utils as _utils, BALMER_LINES_AIR_A


def parse_args():
    p = argparse.ArgumentParser(description='NAROO redesign pipeline')
    p.add_argument('filename',           help='Plate FITS file')
    p.add_argument('-w', '--wavelength', required=True,
                   help='Catalog of known iron (Fe) reference-lamp line wavelengths, '
                        'used for wavelength calibration (e.g. OHP_Fe.calib)')
    p.add_argument('-i', '--eta',        default=None,
                   help='ETA step-wedge plate (.fits), or an already-built '
                        'calibration file (saved with Python\'s "shelve" module)')
    p.add_argument('--force-eta',        action='store_true',
                   help='Force reprocessing the ETA plate even if a shelve file exists')
    p.add_argument('-o', '--output',     default=None,
                   help='Output FITS file (1D spectrum)')
    p.add_argument('-v', '--verbose',    action='store_true')
    p.add_argument('--extract-frac', type=float, default=0.5, metavar='F',
                   help='Keep image rows where the star\'s brightness is at least '
                        'F times the peak brightness (default: 0.5, i.e. half the peak)')
    p.add_argument('--ymin', type=int, default=None, metavar='Y',
                   help='Minimum y row of the stellar spectrum (overrides auto detection)')
    p.add_argument('--ymax', type=int, default=None, metavar='Y',
                   help='Maximum y row of the stellar spectrum (overrides auto detection)')
    p.add_argument('--xmin', type=int, default=None, metavar='X',
                   help='Minimum x column of the spectrum (overrides auto detection)')
    p.add_argument('--xmax', type=int, default=None, metavar='X',
                   help='Maximum x column of the spectrum (overrides auto detection)')
    p.add_argument('--normaliser',   action='store_true',
                   help='Normalize against the continuum (the smooth overall brightness '
                        'trend, ignoring spectral lines) so it ends up flat at 1.0. '
                        'Default: keep the raw, non-normalized brightness values')
    p.add_argument('--cont-window', type=float, default=50.0, metavar='W',
                   help='Width, in Angstroms, of the smooth curve fitted to estimate '
                        'the continuum (default: 50)')
    p.add_argument('--sg-window', type=int, default=11, metavar='W',
                   help='Width, in pixels, of the smoothing filter used to reduce '
                        'noise (a Savitzky-Golay filter, default: 11; 0 = disabled)')
    p.add_argument('--sg-order', type=int, default=3, metavar='K',
                   help='Degree of the polynomial curve used by that same smoothing '
                        'filter (default: 3)')
    p.add_argument('--calib-min', type=float, default=3300.0, metavar='A',
                   help="Blue bound of the calibration catalog in A (default: 3300)")
    p.add_argument('--calib-max', type=float, default=5100.0, metavar='A',
                   help="Red bound of the calibration catalog in A (default: 5100)")
    p.add_argument('--expected-peaks', type=int, default=90, metavar='N',
                   help="Expected number of lines on a healthy lamp band, to "
                        "distinguish a real lamp from a plate defect (default: "
                        "90, calibrated for an Fe lamp; adjust for another "
                        "lamp, e.g. ~15-20 for Hg)")
    p.add_argument('--normaliser-max', type=float, default=3.0, metavar='F',
                   help='Ceiling of the flux normalized to the continuum (default: 3.0). '
                        'A ceiling too low (e.g. 1.5) would clip a real '
                        "emission line (Be stars); raise if needed, or "
                        "set a very large value to effectively disable it.")
    p.add_argument('--no-curvature-correction', action='store_true',
                   help="Disable using a locally-measured tilt angle when reading "
                        "out the star's brightness. By default, if the plate's tilt "
                        "is measurably different depending on the row (y position), "
                        "the readout uses the angle measured specifically near the "
                        "star's own position, instead of the single overall angle "
                        "measured from the lamp bands (which is usually close, but "
                        "can be off by a few tenths of a degree right where the star "
                        "is). This only affects how the star's brightness is read "
                        "out, the plate's rotation and border detection are "
                        "unchanged either way.")
    p.add_argument('--max-tilt-disagreement', type=float, default=1.0, metavar='DEG',
                   help="Fall back to the global angle if the local angle "
                        "differs from it by more than this, in degrees "
                        "(default: 1.0, generous relative to the real "
                        "observed curvature, ~0.2-0.3 deg, but strict relative "
                        "to a plausible measurement failure).")
    p.add_argument('--mask-fe-lines', action='store_true',
                   help="Mask and interpolate the stellar spectrum within "
                        "+/-0.5 A of each Fe catalog line (assumes "
                        "contamination by the calibration lamp). Disabled by "
                        "default: iron also produces real stellar ABSORPTION "
                        "lines, and this step would erase them without "
                        "distinction if they coincide in wavelength with a "
                        "catalog line. Enable only if lamp->star contamination "
                        "is confirmed on this setup.")

    ########## Historical BeSS metadata (missing from the NAROO header) ##########
    # BeSS is the public database of stellar spectra this pipeline's output
    # is meant for. The metadata already present in the NAROO file header
    # only describes the scan itself (DATE = the date the plate was
    # digitized, INSTRUME = the scanner used), not the original
    # astronomical observation, which actually happened decades earlier
    # (1960s-80s). That information only exists in paper logbooks from the
    # time (see Task 3, Neiner & Chauville), which this pipeline has no
    # access to. Rather than guess, we accept this data as optional
    # command-line arguments, so a person can fill it in by hand once they
    # have matched this plate to its logbook entry.
    p.add_argument('--date-obs', default=None, metavar='ISO',
                   help="Real exposure start date/time (YYYY-MM-DDTHH:MM:SS), "
                        "from the paper logbook, NOT the NAROO scan date "
                        "present in the raw header. Required for BeSS.")
    p.add_argument('--exptime', type=float, default=None, metavar='SEC',
                   help="Total exposure time in seconds, from the paper logbook. "
                        "Required for BeSS (with --date-obs).")
    p.add_argument('--observer', default=None, metavar='NAMES',
                   help="Observer(s), comma-separated if several. "
                        "Required for BeSS.")
    p.add_argument('--bss-inst', default=None, metavar='STR',
                   help="Unique identifier of the historical instrumentation "
                        "(e.g. 'OHP 193cm Coude'). Alternative to --telescope/"
                        "--instrume/--detnam below.")
    p.add_argument('--telescope', default=None, metavar='STR',
                   help="Historical telescope (e.g. 'OHP 193cm'), if used "
                        "instead of --bss-inst.")
    p.add_argument('--instrume', default=None, metavar='STR',
                   help="Historical spectrograph (e.g. 'Coude'), if used "
                        "instead of --bss-inst.")
    p.add_argument('--detnam', default=None, metavar='STR',
                   help="Historical detector (photographic plate, emulsion), "
                        "if used instead of --bss-inst.")
    p.add_argument('--bss-site', default=None, metavar='STR',
                   help="Historical observation site (e.g. 'OHP 193', 'OHP 152'). "
                        "Required for BeSS.")
    p.add_argument('--save-plot', default=None, metavar='PNG',
                   help="Save the final plot to this file instead of "
                        "displaying it. Also used automatically (default "
                        "name) if no interactive graphical backend is "
                        "available, otherwise plt.show() silently does nothing.")
    return p.parse_args()


def main():
    args = parse_args()

    if args.verbose:
        print(f'Loading: {args.filename}')

    ########## Loading + orientation correction ##########
    gp = GeometryProcess(args.filename)
    gp.load_data()
    # Keep a reference to the not-yet-rotated image data for the tilted
    # star extraction further down (not a copy, rotate() returns a brand
    # new array instead of modifying the old one in place, so this
    # reference stays valid). Nothing between here and the rotation step
    # below modifies this array in place.
    original_data = gp.get_data()

    if args.verbose:
        print(f'  OBS_ID     : {gp.obs_id}')
        print(f'  Object     : {gp.object_name}')
        print(f'  Date       : {gp.obs_date}')
        print(f'  Pixel size : {gp.xpixsz} um')
        print(f'  Orientation: {gp.orientation}')
        print(f'  Shape      : {gp.get_data().shape}')

    ########## Plate clipping ##########
    if args.verbose:
        print('Clipping the plate...')
    _, _, _, border = gp.plate_clipping()

    if args.verbose:
        print(f'  Border x : [{border["x"]["min"]}, {border["x"]["max"]}]  '
              f'({border["x"]["max"]-border["x"]["min"]} px)  '
              f'y : [{border["y"]["min"]}, {border["y"]["max"]}]  '
              f'({border["y"]["max"]-border["y"]["min"]} px)')

    ########## Measuring the local angle (y-dependent curvature) ##########
    # This must run BEFORE lamp_tilt_correction: both functions need to
    # measure their angle on the same not-yet-rotated image, because
    # sample_inclined_band (used later) expects an angle measured in that
    # same original, unrotated frame of reference. See
    # GeometryProcess.measure_local_tilt for more on why the order matters.
    local_angle, tilt_diag = gp.measure_local_tilt(
        border, ymin=args.ymin, ymax=args.ymax, xmin=args.xmin, xmax=args.xmax,
        expected_peaks=args.expected_peaks, verbose=args.verbose,
    )

    ########## Rotation correction ##########
    if args.verbose:
        print('Rotation correction...')
    _, angle = gp.lamp_tilt_correction(border, verbose=args.verbose,
                                        expected_peaks=args.expected_peaks)
    if args.verbose:
        print(f'  corrected angle: {np.degrees(angle):.4f} deg')

    # Angle actually used below to read out the star's spectrum
    # (sample_inclined_band): we prefer the locally measured angle when it
    # was measured reliably and is close enough to the overall (global)
    # angle, since both are measurements of the same physical tilt, they
    # should roughly agree. Everything else in the pipeline (the rotation
    # already applied to the image, isolating the spectrum and lamp bands,
    # the Fe wavelength calibration) still uses the global angle; only
    # this one extraction step can use the local angle instead.
    extraction_angle = angle
    curvature_applied = False
    if local_angle is not None and not args.no_curvature_correction:
        disagreement_deg = abs(np.degrees(local_angle - angle))
        if disagreement_deg <= args.max_tilt_disagreement:
            extraction_angle = local_angle
            curvature_applied = True
        elif args.verbose:
            print(f'  Local correction discarded: disagreement {disagreement_deg:.4f} deg '
                  f'with the global angle (threshold {args.max_tilt_disagreement} deg)')
    if args.verbose:
        print(f'  Lamp tilt (global)   : {np.degrees(angle):+.4f} deg')
        if local_angle is not None:
            applied = 'applied' if curvature_applied else 'not applied'
            print(f'  Local tilt (star)    : {np.degrees(local_angle):+.4f} deg  '
                  f'-- correction {applied}')
        elif tilt_diag.get('reason'):
            print(f'  Local tilt (star)    : not measured ({tilt_diag["reason"]})')

    ########## Isolating the spectrum and the lamps ##########
    if args.verbose:
        print('Isolating the spectrum...')
        if args.ymin is None:
            print('  Automatic y detection (peak width)...')
    _, spectrum = gp.isolation_spectrum(border, ymin=args.ymin, ymax=args.ymax,
                                          xmin=args.xmin, xmax=args.xmax)
    if args.verbose:
        print(f'  y window : [{spectrum["y"]["min"]}, {spectrum["y"]["max"]}]  '
              f'({spectrum["y"]["max"] - spectrum["y"]["min"]} px)'
              + ('' if args.ymin is None else '  [manual]'))

    # Validation: if the detected x range is < 15% of the plate, it is an artifact
    border_w   = border['x']['max'] - border['x']['min']
    spectrum_w = spectrum['x']['max'] - spectrum['x']['min']
    if spectrum_w < max(5000, 0.15 * border_w):
        if args.verbose:
            print(f'  Warning: x detection too narrow ({spectrum_w} px out of {border_w} px) '
                  f'-- falling back to the full border')
        spectrum['x'] = {'min': border['x']['min'] + 100,
                         'max': border['x']['max'] - 100}

    if args.verbose:
        print('Isolating the calibration lamps...')
    _, calibrations = gp.isolation_lamp_of_calibration(spectrum, border,
                                                        expected_peaks=args.expected_peaks)

    data = gp.get_data()

    ########## Bias subtraction ##########
    if args.verbose:
        print('Bias subtraction...')
    # We use the median rather than the mean here. This matches how the
    # background level ("bias") is computed on the ETA calibration side
    # (see IntensityCalibration.build), and unlike a mean, the median
    # won't be thrown off by a single scratch or speck of dust in the band.
    bias_top  = np.median(
        data[max(0, calibrations['top']['y']['min'] - 200) : calibrations['top']['y']['min'],
             calibrations['top']['x']['min'] : calibrations['top']['x']['max']],
        axis=0
    )
    bias_down = np.median(
        data[calibrations['down']['y']['max'] : calibrations['down']['y']['max'] + 200,
             calibrations['down']['x']['min'] : calibrations['down']['x']['max']],
        axis=0
    )
    # We don't simply average the top and bottom background bands, because
    # that isn't safe if one of them gets contaminated, for example, a
    # halo of stray light or a point defect leaking into what is supposed
    # to be a clean, empty background area. We saw this happen on plate
    # ETA-6.0 (the same reasoning applies in IntensityCalibration.build):
    # averaging in a contaminated band can over-subtract the real signal
    # by half, across more than a thousand columns. Contamination can
    # only push a band's brightness reading UP, never below the true
    # background level, so taking the column-by-column MINIMUM of the two
    # bands is still a valid measurement of the true background, and it
    # automatically ignores whichever band is contaminated at each column.
    mean_bias = sp_convolve(
        np.min([bias_top, bias_down], axis=0), np.ones(50), 'same'
    ) / 50
    # This subtraction still needs to happen on the ROTATED array: the
    # lamp brightness profile used later for the Fe wavelength calibration
    # reads `data` again after this subtraction, so it depends on this
    # step having run. Don't remove this line just because the star
    # extraction below reads from original_data instead, both paths
    # need their own bias subtraction.
    data[:, spectrum['x']['min'] : spectrum['x']['max']] -= mean_bias
    gp.set_data(data)

    ########## 1D spectrum extraction (tilted, no 2D rotation) ##########
    # The geometry-detection steps above work fine on the rotated array,
    # because all they need is sharp edges to find. Reading out the
    # actual star brightness (flux) is different: we read it directly
    # from original_data (which was never rotated or resampled) along the
    # tilted line given by extraction_angle. This avoids the smoothing
    # that image rotation introduces (rotating an image means blending
    # neighboring pixel values together, which softens the picture
    # slightly, a rotation method called "bilinear"). That smoothing
    # would blur out the depth of absorption lines, which matters a lot
    # for data being submitted to BeSS (the public spectroscopic database
    # this pipeline's output is meant for). See the comment on
    # sample_inclined_band for how this pixel-by-pixel mapping, and its
    # oob_mask (out-of-bounds mask), actually works.
    y_min    = spectrum['y']['min']
    y_max    = spectrum['y']['max']
    n_rows   = y_max - y_min

    data_spec, oob_mask = gp.sample_inclined_band(
        original_data, extraction_angle,
        spectrum['x']['min'], spectrum['x']['max'], y_min, y_max,
    )
    # Same background (bias) values as above, but now applied to the
    # tilted band of pixels we just extracted. This is not a double
    # subtraction, the earlier subtraction corrected the ROTATED array
    # (which the lamp profile depends on), while this one corrects the
    # TILTED band (which the star's flux depends on). These are two
    # different arrays, each needing its own correction.
    data_spec -= mean_bias[np.newaxis, :]

    ########## Removing 2D scratches ##########
    from scipy.signal import medfilt2d
    data_spec = medfilt2d(data_spec, kernel_size=5)

    # Mask 1, exclude the calibration lamp bands
    lamp_mask = np.ones(n_rows, dtype=bool)
    for cal in calibrations.values():
        ov_start = max(0,      cal['y']['min'] - y_min)
        ov_end   = min(n_rows, cal['y']['max'] - y_min)
        if ov_start < ov_end:
            lamp_mask[ov_start:ov_end] = False

    # Mask 2, keep only the "core" of the star's spatial profile: rows
    # where the brightness profile across the star (perpendicular to the
    # spectrum) is at least extract_frac times the peak brightness.
    # (PSF = point spread function: how a single point of light spreads
    # out over several pixels because of the optics.)
    spatial  = gaussian_filter1d(np.mean(data_spec, axis=1), sigma=2)
    peak_val = spatial.max()
    if peak_val > 0:
        psf_mask = spatial >= args.extract_frac * peak_val
    else:
        psf_mask = np.ones(n_rows, dtype=bool)

    row_mask  = lamp_mask & psf_mask
    good_rows = int(row_mask.sum())

    if good_rows < 3:
        row_mask  = psf_mask if psf_mask.sum() >= 3 else np.ones(n_rows, dtype=bool)
        good_rows = int(row_mask.sum())
        if args.verbose:
            print('  Warning: PSF+lamp mask too restrictive, falling back without the lamp mask')

    mean_data = np.mean(data_spec[row_mask], axis=0)
    if args.verbose:
        print(f'  Extraction: {good_rows}/{n_rows} y rows kept '
              f'(PSF >={args.extract_frac:.0%} of peak: {int(psf_mask.sum())} px, '
              f'lamp excluded: {int(lamp_mask.sum())} px)')

    ########## Stellar trace quality (halo / plate defect) ##########
    # A part of the star's trace that suddenly becomes a lot wider and
    # brighter is not real starlight, it's a sign of a problem. We saw
    # this on plate GB1312, at its blue edge: the profile across the star
    # (perpendicular to the spectrum direction) jumped from about 4
    # pixels wide / ~5800 counts of brightness (normal) to about 67
    # pixels wide / ~22900 counts right at the edge, a 4x jump in
    # brightness and a 16x jump in width. The background level (bias)
    # stayed flat at that same spot, so this isn't an artifact of bad
    # background subtraction; it's a real defect on the photographic
    # plate itself (fog or a halo of stray light from the original
    # exposure). We measure the profile's width and peak brightness for
    # each block of columns, and flag any block whose values stray too
    # far from the overall (global) median.
    n_chunks_q = max(1, min(300, data_spec.shape[1] // 30))
    chunk_edges_q = np.linspace(0, data_spec.shape[1], n_chunks_q + 1).astype(int)
    chunk_width = np.zeros(n_chunks_q)
    chunk_peak  = np.zeros(n_chunks_q)
    for k in range(n_chunks_q):
        cs, ce = chunk_edges_q[k], chunk_edges_q[k + 1]
        if ce <= cs:
            continue
        local_spatial = gaussian_filter1d(np.mean(data_spec[:, cs:ce], axis=1), sigma=2)
        pk = local_spatial.max()
        chunk_peak[k] = pk
        chunk_width[k] = np.sum(local_spatial >= args.extract_frac * pk) if pk > 0 else 0

    valid_chunks = chunk_peak > 0

    # Instead of using a fixed cutoff ratio hand-tuned on plate GB1312
    # (1.4x for width, 2x for brightness), we use a statistical method
    # called sigma-clipping: a block is flagged as abnormal if it's more
    # than k times the MAD (median absolute deviation, a robust measure
    # of how spread-out typical values are, similar in spirit to a
    # standard deviation but much less thrown off by a few extreme
    # outliers) away from the median. We also refine the median and MAD
    # by repeating the calculation a few times, each time dropping the
    # blocks already flagged as bad, so that a whole degraded region
    # doesn't drag down its own "what's normal" reference by being
    # included in it. This way, each individual plate is judged against
    # its own noise level, instead of assuming every plate behaves like
    # GB1312.
    def _sigma_clip_ref(values, valid_mask, k=4.0, n_iter=3, min_sigma_frac=0.05):
        mask = valid_mask.copy()
        for _ in range(n_iter):
            if mask.sum() < 3:
                break
            med  = float(np.median(values[mask]))
            mad  = float(np.median(np.abs(values[mask] - med)))
            sigma = max(mad * 1.4826, min_sigma_frac * max(med, 1e-9))
            new_mask = mask & (values <= med + k * sigma)
            if new_mask.sum() == mask.sum():
                break
            mask = new_mask
        if not mask.any():
            mask = valid_mask
        med  = float(np.median(values[mask]))
        mad  = float(np.median(np.abs(values[mask] - med)))
        sigma = max(mad * 1.4826, min_sigma_frac * max(med, 1e-9))
        return med, sigma

    k_flag = 4.0
    med_width, sigma_width = _sigma_clip_ref(chunk_width, valid_chunks, k=k_flag)
    med_peak,  sigma_peak  = _sigma_clip_ref(chunk_peak,  valid_chunks, k=k_flag)
    quality_bad_chunk = valid_chunks & (
        (chunk_width > med_width + k_flag * sigma_width) |
        (chunk_peak  > med_peak  + k_flag * sigma_peak)
    )
    # A halo or vignetting (a gradual darkening/blurring toward the edge
    # of the image, caused by the optics) degrades the image gradually
    # rather than with a sharp, clean edge. Because of this, a single
    # block in the middle of an otherwise-bad zone can dip back under
    # the threshold just from ordinary measurement noise, even though
    # it's still part of the same defect, and that would cut short the
    # edge trimming done below. To fix this, we patch over short "good"
    # gaps (fewer than 10 blocks) that are surrounded by bad ones on
    # both sides. This is the same trick used for the ETA calibration
    # columns in IntensityCalibration.apply.
    if quality_bad_chunk.any() and not quality_bad_chunk.all():
        good_runs = _utils().consecutive(np.where(~quality_bad_chunk)[0])
        for run in good_runs:
            if len(run) < 10:
                quality_bad_chunk[run] = True
    quality_bad_col = np.zeros(data_spec.shape[1], dtype=bool)
    for k in np.where(quality_bad_chunk)[0]:
        cs, ce = chunk_edges_q[k], chunk_edges_q[k + 1]
        quality_bad_col[cs:ce] = True

    # Columns where the tilted extraction ran past the edge of the source
    # image are folded into this same "bad quality" flag, so they get
    # trimmed by the same logic below instead of needing a separate code
    # path.
    quality_bad_col |= oob_mask

    if args.verbose and quality_bad_col.any():
        print(f'  Trace quality: {int(quality_bad_col.sum())} columns flagged '
              f'abnormal (width or peak > median+{k_flag:.0f}*MAD, sigma-clipping, '
              f'likely plate defect)')

    ########## Wavelength calibration (Fe) ##########
    if args.verbose:
        print('Wavelength calibration (Fe)...')

    wc = waves_calibration()

    lamp_profile_top = np.mean(
        data[calibrations['top']['y']['min'] : calibrations['top']['y']['max'],
             calibrations['top']['x']['min'] : calibrations['top']['x']['max']],
        axis=0
    )
    lamp_profile_down = np.mean(
        data[calibrations['down']['y']['min'] : calibrations['down']['y']['max'],
             calibrations['down']['x']['min'] : calibrations['down']['x']['max']],
        axis=0
    )
    # Both the top and bottom calibration bands see light from the same
    # Fe (iron) lamp, and lamp_tilt_correction has already aligned them
    # along the x axis (so the same spectral line falls on the same
    # column in both bands). Averaging the two bands together therefore
    # gives a cleaner signal relative to the random noise (a better
    # "signal-to-noise ratio") for detecting line peaks, compared to
    # relying on just one band as before.
    if len(lamp_profile_top) == len(lamp_profile_down):
        lamp_profile = (lamp_profile_top + lamp_profile_down) / 2.0
        if args.verbose:
            print('  Lamp profile: average of both bands (top+bottom)')
    else:
        lamp_profile = lamp_profile_top
        if args.verbose:
            print('  Lamp profile: bands of different sizes, top band only')

    # Diagnostic: verify that lamp_profile and mean_data are on the same pixel axis
    print(f'  [Diag] lamp x: [{calibrations["top"]["x"]["min"]}, {calibrations["top"]["x"]["max"]}]'
          f'  => {len(lamp_profile)} px')
    print(f'  [Diag] spectrum x: [{spectrum["x"]["min"]}, {spectrum["x"]["max"]}]'
          f'  => {len(mean_data)} px')
    if len(lamp_profile) != len(mean_data):
        # BUG FIX : this code used to just print a warning about the
        # mismatch and then keep going anyway. That let the wavelengths
        # array (whose length equals len(lamp_profile)) and the
        # mean_data/quality_bad_col arrays (whose length equals the
        # spectrum's pixel width) end up with different lengths. Later, a
        # step that applies a boolean mask (selecting elements based on
        # True/False values) would then crash with a confusing,
        # hard-to-trace IndexError, instead of failing right here, at the
        # exact point where the problem was actually detected and already
        # understood.
        print(f'  [Diag] *** MISMATCH: {abs(len(lamp_profile) - len(mean_data))} pixel offset! ***')
        print('ERROR: lamp profile and spectrum have different pixel-axis lengths, '
              'the wavelength calibration would be misaligned with the flux. '
              'This points to a geometry-detection issue upstream (isolation_spectrum/'
              'isolation_lamp_of_calibration); rerun with -v for more detail.')
        sys.exit(1)
    else:
        print(f'  [Diag] identical lengths ({len(mean_data)} px): pixel axis consistent')

    try:
        wavelengths, rms, n_peaks, use_rev, wl_lo, wl_hi = wc.fe_calibration(
            lamp_profile,
            args.wavelength,
            xpixsz_um=gp.xpixsz,
            calib_min_A=args.calib_min,
            calib_max_A=args.calib_max,
            verbose=args.verbose,
            bss_inst=args.bss_inst,
        )
        if use_rev:
            mean_data       = mean_data[::-1]
            lamp_profile    = lamp_profile[::-1]
            quality_bad_col = quality_bad_col[::-1]
            if args.verbose:
                print('  Scan direction: red->blue (data reversed)')

        # Verification plot: calibrated lamp vs catalog lines
        if args.verbose:
            try:
                import matplotlib.pyplot as _plt
                _cat = np.loadtxt(args.wavelength, usecols=0, comments='#')
                _cat = _cat[(_cat >= args.calib_min) & (_cat <= args.calib_max)]
                _lamp_n = (lamp_profile - lamp_profile.min()) / (lamp_profile.max() - lamp_profile.min() + 1e-10)
                _wl_m   = (wavelengths >= args.calib_min) & (wavelengths <= args.calib_max)
                _fig, _ax = _plt.subplots(figsize=(16, 4))
                _ax.plot(wavelengths[_wl_m], _lamp_n[_wl_m],
                         color='steelblue', lw=0.5, label='measured Fe lamp')
                for _lam in _cat:
                    _ax.axvline(_lam, color='red', alpha=0.25, lw=0.6)
                _ax.set_xlabel('Wavelength (A)')
                _ax.set_ylabel('Norm. intensity')
                _ax.set_title('Calibration check: lamp profile (blue) vs Fe catalog (red)')
                _ax.legend(fontsize=8)
                _plt.tight_layout()
                _plt.savefig('diag_lamp_calib.png', dpi=150)
                _plt.close()
                print('  [Diag] Calibrated lamp plot saved: diag_lamp_calib.png')
            except Exception as _e:
                print(f'  [Diag] Plot error: {_e}')

        if args.verbose or rms > 5.0:
            print(f'  Calibration RMS = {rms:.2f} A ({n_peaks} peaks)')
            print(f'  Range after refinement: {wavelengths[0]:.1f}-{wavelengths[-1]:.1f} A')
        if rms > 10.0:
            print('WARNING: RMS > 10 A, unreliable calibration.')

        # ANTI-ALIASING, option 4: an independent check, done after
        # the fact, against the star's own Balmer lines (hydrogen
        # absorption lines that essentially all stars show, used here as
        # a sanity check on the wavelength scale). This check catches
        # something the Fe line fit's own quality numbers (RMS error,
        # i.e. root-mean-square error, how far off the fit typically
        # is; number of matched lines; correlation of line intensities)
        # never do: it's possible for the wavelength fit to be
        # "aliased", meaning it matched the catalog lines to the wrong
        # set of lamp lines, in a way that still scores well on every one
        # of those usual checks, while actually shifting the whole
        # wavelength axis by some fixed amount. This check only prints a
        # warning, it never blocks the pipeline, see
        # verify_against_balmer()'s docstring for why.
        n_conf, n_check, med_off, std_off, balmer_offsets = wc.verify_against_balmer(wavelengths, mean_data)
        if n_check > 0:
            if args.verbose:
                # BUG FIX : printing the Balmer line labels using
                # Greek letters (like Hβ, Hγ...) directly used to crash
                # this entire try block when run on a Windows console
                # using an older, non-Unicode (non-UTF-8) text encoding.
                # That crash (a UnicodeEncodeError, meaning a character
                # couldn't be represented in the console's encoding) was
                # then caught by the "except" block further down and
                # mistakenly treated as "the Fe calibration failed",
                # aborting a calibration that was actually fine.
                # Reporting by wavelength number instead avoids the
                # problem entirely, since plain numbers are always safe
                # to print (ASCII-safe), and arguably this is clearer
                # anyway since it points directly at the physical line
                # position.
                detail = ', '.join(f'{BALMER_LINES_AIR_A[k]:.0f}A={v:+.1f}A'
                                    for k, v in balmer_offsets.items())
                print(f'  [Diag] Balmer cross-check: {n_conf}/{n_check} lines confirmed'
                      + (f'  ({detail})' if detail else ''))
            # BUG FIX : checking only the median offset used to miss
            # a known case of a wrongly-aliased fit. In that case the
            # individual offsets were [-5.2, -1.4, +6.9, +12.4] Angstrom,
            # their median was only about 2.8 A, which is under the
            # naive 5 A warning threshold, but their spread (standard
            # deviation) was about 6.9 A, versus only about 1.3 A for a
            # confirmed genuine fit. So now we also check the spread of
            # the offsets, not just their median level, see
            # verify_against_balmer()'s docstring for the full reasoning.
            std_gate = std_off is not None and std_off > 3.0
            if n_conf == 0:
                print(f'  Warning: none of the {n_check} Balmer line(s) expected in this range show '
                      f'a confirming absorption dip, worth double-checking this calibration is not '
                      f'an alias (cf. session notes on Fe-lamp aliasing).')
            elif (med_off is not None and abs(med_off) > 5.0) or std_gate:
                print(f'  Warning: Balmer cross-check offsets are {med_off:+.1f} A median, '
                      f'{std_off:.1f} A spread ({n_conf}/{n_check} lines confirmed), a real '
                      f'calibration shifts every line by about the same amount, so this much '
                      f'scatter or level is a sign this may be an alias, not a genuine fit.')
    except Exception as e:
        # BUG FIX : this code used to fall back to a placeholder axis
        # made of plain pixel index numbers (wavelengths = arange(N),
        # i.e. 0, 1, 2, 3...) and just continue running. That produced an
        # output FITS file with header values CRVAL1=0 and CDELT1=1,
        # which looks like a real (if oddly simple) wavelength
        # calibration rather than a failed one, misleading to anyone
        # using the file later. This is the same kind of problem the
        # ETA-failure handling further down already guards against (see
        # its comment). So now we stop the program outright here, rather
        # than silently producing a spectrum that isn't actually
        # wavelength-calibrated at all.
        print(f'ERROR: Fe wavelength calibration failed ({e})')
        print('Stopping: without a wavelength calibration the output would have a '
              'meaningless pixel-index axis indistinguishable from a real one. '
              'Check the lamp profile, the Fe catalog file, or widen --calib-min/--calib-max.')
        sys.exit(1)

    ########## Targeted cleanup of Fe lines (catalog +/-0.5 A), optional ##########
    # Off by default: this option assumes light from the calibration
    # lamp is leaking into the star's own spectrum, which we haven't
    # actually confirmed happens. Also, iron shows up naturally as real
    # absorption lines in many stars, at the same wavelengths as the
    # calibration catalog, so this cleanup could remove genuine stellar
    # features too.
    if args.mask_fe_lines:
        hw_A      = 0.5
        peaks_all = np.loadtxt(args.wavelength, usecols=0, comments='#')
        peaks_in_range = peaks_all[
            (peaks_all >= wavelengths[0] - hw_A) & (peaks_all <= wavelengths[-1] + hw_A)
        ]

        if len(peaks_in_range) > 0:
            bad_fe = np.zeros(len(mean_data), dtype=bool)
            for lam in peaks_in_range:
                bad_fe |= np.abs(wavelengths - lam) <= hw_A
            n_bad = int(bad_fe.sum())
            if n_bad > 0:
                idx  = np.arange(len(mean_data))
                good = ~bad_fe
                if good.sum() > 10:
                    mean_data = np.interp(idx, idx[good], mean_data[good])
                if args.verbose:
                    print(f'  Fe cleanup: {len(peaks_in_range)} lines, '
                          f'{n_bad} pixels masked (+/-{hw_A} A)')

    ########## Correcting residual 1D scratches ##########
    local_med = medfilt(mean_data, kernel_size=51)
    resid     = mean_data - local_med
    sigma     = np.std(resid)
    bad       = np.abs(resid) > 3.0 * sigma
    if bad.sum() > 0:
        idx       = np.arange(len(mean_data))
        mean_data = np.interp(idx, idx[~bad], mean_data[~bad])
        if args.verbose:
            print(f'  {bad.sum()} scratch pixels corrected (1D interpolation)')

    ########## ETA intensity calibration (optional) ##########
    # Per-pixel reliability from the ETA intensity calibration only means
    # anything once the -i / --eta option is actually used (it depends on
    # whether each pixel's raw brightness value falls inside the range
    # covered by the ETA calibration plate's step-wedge, a strip with
    # patches of known, increasing density used as a reference ladder for
    # converting brightness to intensity). In raw mode (no -i given)
    # there is no ETA calibration involved at all, so every pixel is
    # simply marked as reliable.
    reliable_mask = np.ones(len(mean_data), dtype=bool)
    if args.eta is not None:
        from Redesign.intensity_calibration import IntensityCalibration
        try:
            # We avoid pathlib.Path.suffix / with_suffix here: if the
            # base file name itself contains a dot (e.g.
            # "ETA-3.1_corrected_v1"), pathlib only recognizes the text
            # after the LAST dot as the extension, and would cut the
            # name off in the wrong place.
            eta_arg = args.eta
            is_fits = eta_arg.lower().endswith(('.fits', '.fit'))
            shelve_base = eta_arg[:eta_arg.rfind('.')] if is_fits else eta_arg

            shelve_exists = any(
                pathlib.Path(shelve_base + ext).exists()
                for ext in ('.db', '.dir', '.bak')
            )

            if shelve_exists and not args.force_eta:
                eta_cal = IntensityCalibration.from_file(shelve_base)
                if args.verbose:
                    print(f'  ETA: existing calibration loaded ({shelve_base})')
            elif is_fits:
                if args.verbose:
                    print(f'  ETA: processing {eta_arg} ...')
                eta_cal = IntensityCalibration(eta_arg, calib_file=args.wavelength)
                eta_cal.build(xpixsz_um=gp.xpixsz, verbose=args.verbose,
                              calib_min_A=args.calib_min, calib_max_A=args.calib_max,
                              expected_peaks=args.expected_peaks)
                eta_cal.save(shelve_base)
                if args.verbose:
                    print(f'  ETA: calibration saved ({shelve_base})')
            else:
                eta_cal = IntensityCalibration.from_file(eta_arg)
                if args.verbose:
                    print(f'  ETA: calibration loaded ({eta_arg})')

            mean_data, reliable_mask = eta_cal.apply(mean_data, wavelengths)
            if args.verbose:
                n_unrel = int((~reliable_mask).sum())
                print('  ETA correction applied.')
                if n_unrel > 0:
                    print(f'  Warning: {n_unrel}/{len(reliable_mask)} px outside the range '
                          f'measured by the ETA staircase (extrapolated), marked unreliable '
                          f'in the output FITS ETA_RELIABLE extension.')
        except Exception as e:
            # If the user explicitly asked for ETA calibration with -i,
            # we should not silently fall back to an uncalibrated (raw)
            # spectrum on failure, the output would still look like a
            # perfectly valid result (same general shape) while actually
            # having the wrong brightness values. It is better to stop
            # the program here with a clear error than to hand back
            # something misleading.
            print(f'ERROR: ETA calibration impossible ({e})')
            print("Stopping: the flux would not be intensity-calibrated if we continued. "
                  "Rerun without -i for a raw spectrum treated as such, "
                  "or fix the cause above (e.g. insufficient RAM: "
                  "pre-compute with Redesign/build_eta.py in a separate process).")
            sys.exit(1)

    ########## Preparing the axis and the flux ##########
    # We limit the wavelength range to wl_lo/wl_hi, the span actually
    # covered by the Fe calibration lines we identified, rather than
    # some arbitrary fixed window. Outside that span, we would just be
    # extrapolating the calibration curve (a polynomial fit) into
    # territory where we have no catalog lines to check it against.
    x_A   = wavelengths
    valid = (x_A >= wl_lo) & (x_A <= wl_hi)
    if valid.sum() > 100:
        x_A     = x_A[valid]
        flux    = mean_data[valid]
        qbad    = quality_bad_col[valid]
        reliable_mask = reliable_mask[valid]
    else:
        flux = mean_data.copy()
        qbad = quality_bad_col.copy()

    trim = max(1, int(0.02 * len(flux)))
    x_A     = x_A[trim:-trim]
    flux    = flux[trim:-trim]
    qbad    = qbad[trim:-trim]
    reliable_mask = reliable_mask[trim:-trim]

    # We trim the edges of the spectrum if they were flagged as degraded
    # earlier (halo or plate defect, see the detection logic above): a
    # bad edge produces a brightness trend that isn't real starlight
    # (this was confirmed on plate GB1312's blue edge), so we remove it
    # rather than present it as valid calibrated data. We only trim from
    # the edges, because cutting out a section from the middle would
    # break the spectrum's evenly-spaced wavelength grid; if a bad zone
    # happens to survive somewhere in the middle, it just stays flagged
    # instead of being removed.
    lo_bad = 0
    while lo_bad < len(qbad) and qbad[lo_bad]:
        lo_bad += 1
    hi_bad = 0
    while hi_bad < len(qbad) - lo_bad and qbad[len(qbad) - 1 - hi_bad]:
        hi_bad += 1
    if lo_bad > 0 or hi_bad > 0:
        if args.verbose:
            print(f'  Trace quality: edge discarded because degraded '
                  f'({lo_bad} px on the {x_A[0]:.0f} A side, {hi_bad} px on the {x_A[-1]:.0f} A side) '
                  f'-- abnormal spatial profile (likely plate halo/vignetting)')
        hi_end = len(x_A) - hi_bad
        x_A     = x_A[lo_bad:hi_end]
        flux    = flux[lo_bad:hi_end]
        qbad    = qbad[lo_bad:hi_end]
        reliable_mask = reliable_mask[lo_bad:hi_end]
    if qbad.any() and args.verbose:
        print(f'  Warning: {int(qbad.sum())} px in the middle of the spectrum remain '
              f'flagged "abnormal trace" (reduced reliability, not removed to '
              f'preserve a uniform grid).')

    # IntensityCalibration.apply() already returns flux on a normal
    # (linear) brightness scale, internally it is computed as a
    # logarithm and then converted back with an exponential, see the
    # comment inside apply() for details. Physically, flux (light
    # intensity) can never be negative, so clamping it to zero or above
    # here is valid whether or not ETA calibration was applied.
    flux = np.clip(flux, 0.0, None)
    flux = np.nan_to_num(flux, nan=0.0, posinf=0.0, neginf=0.0)

    # A light smoothing pass, used only to help find the continuum's
    # local peaks (maxima) below, not applied to the final output. We
    # use a fixed smoothing width (sigma, the standard deviation of the
    # Gaussian smoothing kernel) of 3 pixels, which is enough to
    # suppress noise from the photographic film's grain, instead of a
    # width scaled to px_per_A (about 9 pixels), which would smooth too
    # aggressively and wipe out real absorption/emission lines. The
    # continuum-normalization step below divides the RAW (unsmoothed)
    # flux by this continuum curve, so the grain noise itself is left
    # intact for the Savitzky-Golay (SG) filter to clean up afterward.
    n_px      = len(flux)
    wl_range  = x_A[-1] - x_A[0] if n_px > 1 else 100.0
    px_per_A  = n_px / (wl_range + 1e-10)
    flux_lisse = gaussian_filter1d(flux, sigma=3)

    ########## Continuum normalization ##########
    if not args.normaliser:
        # Raw flux (default): centered on the median for readability
        med_val   = np.median(flux[np.isfinite(flux)])
        flux_plot = flux / (med_val + 1e-10)
        y_label   = 'Raw flux (median=1)'
        title_sfx = ' [raw, no continuum normalization]'
    else:
        # Continuum normalization using a smooth curve (a spline) fit
        # through local peaks. Within each window of width cont_window,
        # we find the highest flux value (the continuum, the star's
        # smooth overall brightness level, ignoring lines, sits above
        # the absorption lines that dip below it), then fit a cubic
        # spline (a smooth curve built from piecewise cubic polynomials,
        # commonly used because it passes exactly through the chosen
        # points while staying smooth in between) through those peak
        # points. Dividing the flux by this curve flattens out
        # variations caused by the instrument itself (uneven sensitivity
        # across wavelength, etc.) and sets the star's true continuum
        # level to 1.0.
        #
        # One catch: an emission line (some hot "Be" stars have lines
        # that rise above the continuum instead of dipping below it,
        # unlike normal absorption lines) can fool this method. Our 50
        # Angstrom window is wide enough to contain an entire Balmer
        # hydrogen line profile (roughly 20-30 A wide), so the local
        # peak inside that window could land on the emission line itself
        # rather than on the real continuum next to it. We saw this
        # happen on plate GB1303, where the anchor point near the
        # H-beta/H-delta lines nearly reproduced the emission peak's own
        # height instead of the true continuum. To avoid this, we
        # exclude the known Balmer line positions from the peak search,
        # so each anchor point lands on the actual flat continuum beside
        # the line instead of on the line itself.
        window_A  = args.cont_window
        window_px = max(3, int(round(window_A * px_per_A)))
        n_win     = max(5, len(flux_lisse) // window_px)
        edges     = np.round(np.linspace(0, len(flux_lisse), n_win + 1)).astype(int)

        LINE_EXCLUDE_HALF_A = 15.0
        line_mask = np.zeros(len(x_A), dtype=bool)
        for lam0 in BALMER_LINES_AIR_A.values():
            line_mask |= (x_A >= lam0 - LINE_EXCLUDE_HALF_A) & (x_A <= lam0 + LINE_EXCLUDE_HALF_A)

        cont_x, cont_y = [], []
        for i in range(n_win):
            lo, hi = edges[i], edges[i+1]
            if hi <= lo:
                continue
            seg      = flux_lisse[lo:hi]
            seg_mask = line_mask[lo:hi]
            if seg_mask.all():
                # This window sits entirely on a Balmer line, skip it,
                # the spline will interpolate from the neighbors.
                continue
            candidate = np.where(seg_mask, -np.inf, seg)
            k = lo + int(np.argmax(candidate))
            cont_x.append(float(x_A[k]))
            cont_y.append(float(flux_lisse[k]))

        cont_x = np.array(cont_x)
        cont_y = np.array(cont_y)

        try:
            spl       = UnivariateSpline(cont_x, cont_y, k=3, s=0, ext=3)
            continuum = np.maximum(spl(x_A), 1e-10)
        except Exception:
            continuum = np.full_like(flux_lisse, max(float(np.percentile(flux_lisse, 99)), 1e-10))

        # We normalize the RAW flux here, not the smoothed flux_lisse,
        # we want the later Savitzky-Golay (SG) filter to work on the
        # real film grain noise, not on a signal that has already been
        # flattened out by the earlier Gaussian smoothing.
        flux_plot = np.clip(flux / continuum, 0.0, args.normaliser_max)
        y_label   = 'Normalized intensity'
        title_sfx = ''
        if args.verbose:
            print(f'  Spline normalization: {n_win} windows of {window_A:.0f} A '
                  f'({window_px} px/window)')

    ########## Grain + spike cleanup (Savitzky-Golay) ##########
    if args.sg_window > 0:
        # Odd window, at least sg_order+2 pixels, at most len/4
        w = args.sg_window | 1                        # make it odd
        w = max(w, args.sg_order + 2)
        w = min(w, (len(flux_plot) // 4) | 1)

        if w >= args.sg_order + 1:
            # Pass 1, spike rejection: any pixel more than 4 times the
            # local MAD (median absolute deviation, a robust measure
            # of typical scatter, see the note near the sigma-clipping
            # code above) away from the local median gets replaced with
            # that local median value, before we smooth the spectrum.
            # This catches thin, 1-2 pixel wide scratches before they
            # can bleed into their neighboring pixels during the SG
            # smoothing step below.
            #
            # LOCAL MAD : using a single, global MAD value (one
            # number for the whole spectrum) badly fails to catch spikes
            # in regions where the film's grain noise ends up amplified
            # more than elsewhere. We confirmed this on plates
            # GB1303/ETA-6.0 in the 4100-4340 A range, right where the
            # ETA intensity calibration sits close to the top edge of
            # the range actually measured by the ETA calibration plate's
            # step-wedge (a reference strip with patches of known
            # density used to convert brightness to true intensity). In
            # that spot, the calibration curve in apply() has a steeper
            # local slope, so a small raw grain speck turns into a much
            # bigger swing in the final flux value than the same speck
            # would in a normal, well-covered region. A single global
            # noise estimate (sigma), dominated by the quieter parts of
            # the spectrum, let those local spikes through untouched:
            # only 3 pixels got flagged there, versus 373 in raw/pre-ETA
            # mode on the very same plate. Instead, we estimate the MAD
            # in a window around each individual pixel, the same idea
            # used by IntensityCalibration.apply()'s local_ref_all, so
            # the spike threshold tracks the spectrum's own noise level
            # as it changes with wavelength, rather than assuming that
            # noise is the same everywhere.
            flux_med       = _medfilt1d(flux_plot, size=w)
            resid          = np.abs(flux_plot - flux_med)
            local_mad_win  = max(51, int(round(30.0 * px_per_A)))
            local_mad_win  = min(local_mad_win, (len(flux_plot) // 4) | 1)
            local_mad      = _medfilt1d(resid, size=local_mad_win)
            sigma_sp       = np.maximum(local_mad * 1.4826, 0.003)
            spikes         = resid > 4.0 * sigma_sp
            n_sp           = int(spikes.sum())
            if n_sp > 0:
                flux_plot = flux_plot.copy()
                flux_plot[spikes] = flux_med[spikes]

            # Pass 2, Savitzky-Golay smoothing: this is a smoothing
            # method that fits a small polynomial over a sliding window
            # of nearby points (better at preserving the shape of real
            # features than a plain moving average). It smooths out
            # photographic grain noise (which spans about 2-3 pixels)
            # while leaving real absorption/emission lines (which span
            # 10 pixels or more) essentially untouched.
            flux_plot = savgol_filter(flux_plot, window_length=w, polyorder=args.sg_order)
            # This upper ceiling on the flux only makes sense in
            # normalized mode (where the continuum sits at 1.0), and it
            # is configurable via --normaliser-max rather than fixed at
            # a hardcoded 1.5, because a hot "Be" star's emission lines
            # can genuinely rise higher than that, and too low a ceiling
            # would cut off real signal. In raw mode, the flux is only
            # divided by its own overall median, so it can legitimately
            # run well past any fixed value in some places (since the
            # median gets pulled down by weaker regions elsewhere in the
            # spectrum), so no ceiling is applied there.
            clip_hi   = args.normaliser_max if args.normaliser else None
            flux_plot = np.clip(flux_plot, 0.0, clip_hi)

            if args.verbose:
                print(f'  SG: window={w} px / order={args.sg_order}, '
                      f'{n_sp} spike(s) removed before smoothing')

    ########## Saving ##########
    if args.output:
        normaliser_desc = (
            f'spline continuum, window {args.cont_window:.0f} A' if args.normaliser else None
        )
        gp.save_spectrum(
            x_A, flux_plot, args.output, reliable_mask=reliable_mask,
            normaliser_desc=normaliser_desc,
            date_obs=args.date_obs, exptime=args.exptime, observer=args.observer,
            bss_inst=args.bss_inst, telescope=args.telescope,
            instrume=args.instrume, detnam=args.detnam, bss_site=args.bss_site,
        )
        if args.verbose:
            print(f'Spectrum saved: {args.output}')

    ########## Plotting ##########
    import matplotlib
    import matplotlib.pyplot as plt

    obj_name = gp.get_header().get('OBJECT', pathlib.Path(args.filename).stem)
    balmer = {k: v for k, v in BALMER_LINES_AIR_A.items() if k in ('Hβ', 'Hγ', 'Hδ', 'Hε', 'Hζ')}

    fig, ax = plt.subplots(figsize=(13, 5))
    # We split the plotted line by reliable_mask instead of drawing it
    # in one uniform color: any pixel that was ETA-calibrated but falls
    # outside the range actually measured by the ETA step-wedge gets its
    # value extrapolated (estimated by extending the calibration curve
    # beyond the data it was built from), and that extrapolation can run
    # away with values that have no real relation to the star's actual
    # signal. We confirmed this on plates GB1303/ETA-6.0: the flux
    # climbed to 2.5 times the continuum with no physical explanation,
    # entirely within the unreliable, extrapolated stretch, and in a
    # single flat color, that would look exactly like real, trustworthy
    # calibrated flux. reliable_mask is already computed regardless of
    # mode (it's all True when -i isn't used), so this check costs
    # nothing extra in raw mode, the second colored segment and its
    # legend entry only appear when there is actually something to warn
    # about.
    has_unreliable = (~reliable_mask).any()
    if has_unreliable:
        flux_reliable   = np.where(reliable_mask, flux_plot, np.nan)
        flux_unreliable = np.where(reliable_mask, np.nan, flux_plot)
        ax.plot(x_A, flux_reliable, color='midnightblue', linewidth=0.8,
                label='smoothed (ETA-reliable)')
        ax.plot(x_A, flux_unreliable, color='crimson', linewidth=0.8,
                label='smoothed (ETA extrapolated, not reliable)')
    else:
        ax.plot(x_A, flux_plot, color='midnightblue', linewidth=0.8, label='smoothed')
    ax.axhline(1.0, color='red', linestyle='--', alpha=0.5)

    y_top = float(np.nanpercentile(flux_plot, 98)) * 1.05
    for label, lam in balmer.items():
        if x_A[0] <= lam <= x_A[-1]:
            ax.axvline(lam, color='green', linestyle=':', linewidth=0.8, alpha=0.7)
            ax.text(lam, y_top, label, fontsize=8, color='green', ha='center')

    ax.set_xlabel('Wavelength (A)')
    ax.set_ylabel(y_label)
    ax.set_title(f'Spectrum, {obj_name}{title_sfx}', fontweight='bold')
    ax.legend(fontsize=8)
    plt.tight_layout()

    # Matplotlib needs a "backend", the underlying system it uses to
    # actually display a plot window. With a non-interactive backend
    # (commonly "Agg", matplotlib's usual fallback when the graphical
    # toolkits tkinter or Qt aren't installed), calling plt.show() simply
    # does nothing at all: no window appears, and no error is raised
    # either. So in that situation (or whenever --save-plot is
    # explicitly given), we save the plot to a file instead, rather than
    # letting the user think the pipeline silently failed to produce a
    # plot.
    non_interactive_backends = ('agg', 'pdf', 'ps', 'svg', 'cairo', 'template')
    backend_interactive = matplotlib.get_backend().lower() not in non_interactive_backends
    if args.save_plot or not backend_interactive:
        out_path = args.save_plot or f'spectre_{pathlib.Path(args.filename).stem}.png'
        fig.savefig(out_path, dpi=150)
        if not backend_interactive and not args.save_plot:
            print(f"Warning: graphical backend '{matplotlib.get_backend()}' is not "
                  f"interactive (no window possible), plot saved to "
                  f"{out_path} instead.")
        else:
            print(f'Plot saved: {out_path}')
    else:
        plt.show()


if __name__ == '__main__':
    main()
