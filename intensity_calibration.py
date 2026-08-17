"""
Intensity calibration via the ETA plate (NAROO calibration step-wedge).

A step-wedge is a small reference strip with a staircase of squares
that get progressively darker, each square exposed to a known amount
of light. Comparing how dark each square looks on the plate against
how much light it actually received is what lets us turn "how dark a
pixel looks" into "how much light actually hit it" anywhere else on
the plate.

The ETA plate's staircase is a series of steps of increasing optical
density D, density is basically "how opaque/dark that step is", the
number a densitometer instrument would read off it. Hurter and
Driffield were the two scientists who first showed that plotting D
against log(H) (the log of the amount of light the film received,
called the exposure H) gives a smooth S-shaped curve for any given
film. That curve, often just called the "H&D curve", is exactly the
tool we need: once we know its shape for this plate, we can take a
measured density and read off the light level that produced it.

This code never measures D itself: the exact per-step density of this
specific ETA plate was never recorded anywhere. Instead, each step is
given a fixed, known log(H) value based on its physical position on
the wedge (steps are spaced 0.2 apart in log(H), see DLOGI below), and
build() reads each step's raw scanned brightness (gray level) at that
known log(H) position. So turning measured gray levels into relative
light intensity means working out the D <-> log(H) relationship "in
reverse", without ever knowing D in real physical density units. (An
older version instead guessed each step's log(H) position by ranking
the steps by their measured brightness; that rank-based method is
still used as a fallback in apply() when loading a calibration file
saved before this fixed-spacing approach existed.)

Usage:
    from Redesign.intensity_calibration import IntensityCalibration

    cal = IntensityCalibration('eta_plate.fits', calib_file='OHP_Fe.calib')
    cal.build(verbose=True)
    cal.save('eta_calibration')          # shelve save

    cal2 = IntensityCalibration.from_file('eta_calibration')
    calibrated_flux, reliable = cal2.apply(flux_1d, wavelengths)
"""

import shelve
import pathlib
import warnings
import numpy as np
from scipy.signal import convolve as sp_convolve
from scipy.signal import correlate as sp_correlate
from scipy.ndimage import gaussian_filter1d
from scipy.ndimage import median_filter as _median_filter1d
from scipy.interpolate import PchipInterpolator
from scipy.optimize    import curve_fit

from Redesign.geometry_process  import GeometryProcess
from Redesign.waves_calibration import waves_calibration
from Redesign.utils             import utils as _utils


class IntensityCalibration:

    # Fixed physical spacing between steps on the ETA step-wedge:
    # each step is 0.2 higher in log(I) (log of light intensity) than
    # the next, per Jacques' reference measurements on plate W6849
    # (the same wedge design is used on every ETA-numbered plate).
    DLOGI = 0.2

    # Expected width of a physical paper label glued onto the plate, as
    # a FRACTION of the wedge zone's own width, not a fixed number of
    # pixels, so the same rule works on any plate no matter its scan
    # resolution or physical size. This range was calibrated from the
    # one label we've actually measured, with some margin on both sides
    # so a label that's a bit smaller or bigger on a different plate
    # still matches. _mask_label_regions() uses this as a size/shape
    # template: a bright blob whose width falls in this range (relative
    # to THAT plate's own wedge) is treated as "the label" and excluded;
    # a bright blob of a very different relative size (a scratch, an
    # overexposed streak, a speck of dust, or the wedge's own bright
    # band) is left alone, since we know those aren't labels.
    LABEL_WIDTH_FRAC = (0.015, 0.08)  # (min, max) as a fraction of wedge width

    # Margin trimmed off the plate's own physical border (found by
    # plate_clipping()) to define the wedge study zone, as a FRACTION of
    # the border's width/height, not a fixed pixel count, so the same
    # rule scales to any plate regardless of its scan resolution or
    # physical size. Older code instead lined up x with the
    # auto-detected width of the star spectrum and y with the gap
    # between the two iron (Fe) calibration lamp bands, which cut off a
    # lot of real wedge material on the sides and stopped right at the
    # bands instead of leaving a bit of background margin. These
    # fractions were calibrated against a manually marked reference box
    # on plate ETA-6.0 (detected border x:[1505,19488] y:[1384,5543] vs
    # the hand-marked target x:[1540,19000] y:[1600,5300]), the y
    # margin matches to within about 35 px at 5%; the x margin is less
    # sensitive to the exact value, a small trim is enough to clear the
    # plate edge without losing wedge width.
    WEDGE_ZONE_MARGIN_X_FRAC = 0.01
    WEDGE_ZONE_MARGIN_Y_FRAC = 0.05

    @classmethod
    def _wedge_zone_from_border(cls, border):
        """Works out the ETA wedge study zone directly from the plate's own
        detected physical border, shrunk inward by a small margin,
        instead of lining up with the auto-detected spectrum width /
        calibration lamp bands, which are tuned for isolating the star's
        light trace and would cut off too much of the wedge's own width
        and background margin."""
        border_w = border['x']['max'] - border['x']['min']
        border_h = border['y']['max'] - border['y']['min']
        margin_x = int(round(cls.WEDGE_ZONE_MARGIN_X_FRAC * border_w))
        margin_y = int(round(cls.WEDGE_ZONE_MARGIN_Y_FRAC * border_h))
        return {
            'x_min': border['x']['min'] + margin_x,
            'x_max': border['x']['max'] - margin_x,
            'y_top': border['y']['min'] + margin_y,
            'y_bot': border['y']['max'] - margin_y,
        }

    @classmethod
    def _mask_label_regions(cls, data, y_top, y_bot, x_min, x_max, verbose=False):
        """
        Finds the column ranges, roughly LABEL_WIDTH_FRAC wide (relative
        to THIS plate's own wedge width), that are covered by a physical
        paper label glued onto the plate inside the wedge zone, and sets
        those columns (the full row range) to NaN ("not a number", i.e.
        marked as missing data) so they can't contaminate bias
        subtraction, background/fog-level measurement, or step
        sampling. This check is gated on both width and brightness, not
        brightness alone: something bright but a very different
        relative width is a different kind of defect (a calibration
        tick mark, a scratch, an overexposed streak) and is deliberately
        left alone.

        A single global brightness threshold doesn't work here: the
        label isn't any brighter than the wedge's own bright band, so it
        would merge into one connected blob the size of the whole plate
        and nothing would survive a size filter. Looking for connected
        groups of pixels in the *local* anomaly (i.e. how much a pixel
        differs from its row's typical value) doesn't work either: that
        does separate the label's brightness from the wedge's, but the
        label is handwritten paper, so the pen strokes break the bright
        paper background into thousands of small disconnected pieces,
        none close to the label's real size.

        What works instead: for each column, compute the fraction of
        pixels that look anomalous (this collapses the pen-stroke
        fragmentation into one number per column), smooth that sequence
        of numbers, and look for a stretch of neighboring columns that
        are all consistently elevated. The label's own edges (where it
        starts and stops) tend to show up as two nearby bumps rather
        than one solid block, because the smoothing window used for the
        rolling baseline is about as wide as the label itself, so the
        baseline gets pulled up in the label's middle too, so nearby
        bumps are merged together before applying the width check.

        The NaN gaps this leaves behind are handled downstream the same
        way any other missing data already is: step/background sampling
        simply filters NaN values out of each measurement window
        (using astropy's sigma-clipped statistics, which drops extreme
        outliers before averaging), and extent detection fills small
        gaps by interpolation (see _column_extent).
        """
        from scipy.ndimage import median_filter as _ndi_median_filter
        from scipy.ndimage import uniform_filter1d
        wedge = data[y_top:y_bot, x_min:x_max]
        wedge_width = x_max - x_min
        w_lo = int(round(cls.LABEL_WIDTH_FRAC[0] * wedge_width))
        w_hi = int(round(cls.LABEL_WIDTH_FRAC[1] * wedge_width))
        # A typical/mid-range width in pixels, used only to size the
        # algorithm's own internal windows below (how wide the baseline
        # and merge windows should be), NOT used for the accept/reject
        # test itself, which compares directly against w_lo/w_hi.
        ref_w = max(3, int(round(np.sqrt(w_lo * w_hi))) if w_lo > 0 else w_hi)

        ds = 10  # column downsample factor, keeps the rolling median cheap
        wedge_ds  = wedge[:, ::ds]
        win_ds    = max(3, int(round(ref_w / ds)))
        baseline_ds = _ndi_median_filter(wedge_ds, size=(1, win_ds), mode='nearest')
        baseline    = np.repeat(baseline_ds, ds, axis=1)[:, : wedge.shape[1]]
        residual    = wedge - baseline

        finite = residual[np.isfinite(residual)]
        if len(finite) < 100:
            return data
        med = np.median(finite)
        mad = np.median(np.abs(finite - med)) * 1.4826
        with np.errstate(invalid='ignore'):
            bright_frac = np.nanmean(residual > (med + 3 * mad), axis=0)
        frac_smooth = uniform_filter1d(bright_frac, size=101, mode='nearest')

        fmed = np.median(frac_smooth)
        fmad = np.median(np.abs(frac_smooth - fmed)) * 1.4826
        flagged = frac_smooth > max(fmed + 6 * fmad, 0.1)
        idx = np.where(flagged)[0]
        if len(idx) == 0:
            if verbose:
                print('  No label-like region detected.')
            return data

        # Contiguous runs, merging ones close enough to be the same
        # label's two edges rather than two separate features.
        gap_tol = int(0.6 * ref_w)
        runs, start, prev = [], idx[0], idx[0]
        for i in idx[1:]:
            if i - prev > gap_tol:
                runs.append((start, prev))
                start = i
            prev = i
        runs.append((start, prev))

        n_masked = 0
        for c0, c1 in runs:
            w = c1 - c0 + 1
            if not (w_lo <= w <= w_hi):
                continue
            abs_x0, abs_x1 = x_min + c0, x_min + c1 + 1
            data[y_top:y_bot, abs_x0:abs_x1] = np.nan
            n_masked += 1
            if verbose:
                print(f'  Label-like region masked: x {abs_x0}-{abs_x1} '
                      f'(full wedge rows y {y_top}-{y_bot}), width {w} px')
        if verbose and n_masked == 0:
            print(f'  No label-like region detected (candidate runs: {runs}, none matched width).')
        return data

    def __init__(self, eta_filename=None, calib_file=None):
        self.eta_filename = eta_filename
        self.calib_file   = calib_file

        self.stairs      = None   # (n_steps, n_cols, 2)  [:,  :, 0] = intensity
        self.wavelengths = None   # wavelength array per column
        self.curve_model = None   # function family build() picks, see _select_curve_model
        self._logI_by_step = None  # fixed log(I) value per step, in physical step order (see DLOGI)
        self._step_curves  = None  # per-step (density minus background) vs wavelength fits, see _build_step_curves
        self._d0_per_col   = None  # background/fog level subtracted per column (raw units, before subtraction), see build()
        self._built      = False

    ########## Build from the ETA plate ##########

    def build(self, xpixsz_um=6.5, verbose=False,
              calib_min_A=3300.0, calib_max_A=5100.0, expected_peaks=90):
        """
        Processes the ETA plate and extracts the intensity staircase
        (the step-wedge readings). Returns self, so calls can be chained
        (e.g. `IntensityCalibration(...).build().save(...)`).

        calib_min_A/calib_max_A: wavelength bounds (in Angstrom, A) of
        the reference line catalog used for wavelength calibration,
        must match the bounds used for the star plate.
        expected_peaks: expected number of spectral lines on a healthy
        calibration lamp band (see
        GeometryProcess.isolation_lamp_of_calibration); adjust this if
        the calibration lamp isn't an iron (Fe) lamp.
        """
        if self.eta_filename is None:
            raise ValueError('No ETA file provided.')

        if verbose:
            print(f'Loading ETA: {self.eta_filename}')

        ########## Geometry ##########
        gp = GeometryProcess(self.eta_filename)
        gp.load_data()

        if verbose:
            print(f'  Shape: {gp.get_data().shape}  |  Orientation: {gp.orientation}')

        _, _, _, border = gp.plate_clipping()
        _, angle        = gp.lamp_tilt_correction(border, verbose=verbose,
                                                    expected_peaks=expected_peaks)

        if verbose:
            print(f'  Corrected angle: {np.degrees(angle):.4f} deg')

        _, spectrum      = gp.isolation_spectrum(border)
        _, calibrations  = gp.isolation_lamp_of_calibration(spectrum, border,
                                                             expected_peaks=expected_peaks)

        data = gp.get_data()

        ########## ETA staircase zone ##########
        zone  = self._wedge_zone_from_border(border)
        y_top, y_bot = zone['y_top'], zone['y_bot']
        x_min, x_max = zone['x_min'], zone['x_max']
        size_x = x_max - x_min
        size_y = y_bot - y_top

        if size_y < 5 or size_x < 5:
            raise ValueError('ETA zone too small, check the file.')

        ########## Bias subtraction ##########
        # "Bias" here is the small constant background signal level the
        # scanner itself adds even where no light hit the film, it
        # needs to be measured and subtracted before anything else.
        # We measure it over x_min:x_max (the wedge zone found from the
        # plate's border), not the narrower spectrum/calibration-band
        # x-range, the wedge zone can now extend past those, and every
        # column we subtract below needs its own bias estimate.
        bias_top  = np.median(
            data[max(0, calibrations['top']['y']['min'] - 200) : calibrations['top']['y']['min'],
                 x_min : x_max],
            axis=0
        )
        bias_down = np.median(
            data[calibrations['down']['y']['max'] : calibrations['down']['y']['max'] + 200,
                 x_min : x_max],
            axis=0
        )
        # We don't simply average the top and bottom bands, because that
        # isn't safe if one of them gets contaminated, e.g. a halo,
        # scratch, or reflection leaking into what should be pure
        # background. Averaging would let that contamination leak into
        # the final bias value. Since contamination can only push a
        # band's reading UP, never below the true background, taking the
        # column-by-column MINIMUM of the two bands is still a genuine,
        # trustworthy measurement, it automatically drops whichever
        # band happens to be contaminated at each column.
        mean_bias = sp_convolve(
            np.min([bias_top, bias_down], axis=0), np.ones(50) / 50, 'same'
        )
        data[:, x_min : x_max] -= mean_bias
        gp.set_data(data)

        data = self._mask_label_regions(data, y_top, y_bot, x_min, x_max, verbose=verbose)
        gp.set_data(data)

        # We deliberately do NOT clip raw pixels to >= 0 here: grain
        # noise (random pixel-to-pixel fluctuation from the film itself)
        # around a faint true signal level is legitimately negative on
        # roughly half of the pixels, purely by chance. Flooring each
        # PIXEL at 0 before averaging would cut off that negative half
        # and bias every downstream mean/median upward. The physical
        # rule "intensity can't be negative" still holds, but it should
        # only be applied to the final combined per-step/per-zone value
        # (see the sampling loop below and _window_stats), not to
        # individual pixels before they get combined.

        ########## Sampling of the gradient: fixed step width, adaptive count ##########
        # Reading straight down a column of the raw image gives one
        # smooth, steadily-changing curve (a "gradient"): dark zone,
        # then a steep rise, then a gradual decline down to background
        # level, and exactly where that decline starts drifts smoothly
        # from column to column. What should stay fixed across the plate
        # is the real physical SIZE of one step (the same width in real
        # terms everywhere), not the step COUNT, if we forced every
        # column to be cut into exactly N equal slices regardless of how
        # much real signal it has, the step width would stretch or
        # shrink to fit, and the last few "steps" of a column could end
        # up sampling flat background noise instead of a real step. So
        # instead we first detect how far the real signal extends in
        # each column, then sample that at one fixed pixel width used
        # for the whole plate, a column with a slightly shorter usable
        # range (because of edge effects or a local defect) simply ends
        # up with fewer steps, which is expected, not an error.
        n_rows_avail = y_bot - y_top

        # We use nanmean (which ignores NaN/missing values) rather than
        # a plain mean: a masked label region (see _mask_label_regions)
        # leaves a whole band of columns set to NaN, a plain mean would
        # let a single NaN column poison every row's average (turning
        # the ENTIRE profile into NaN); nanmean simply excludes it.
        profile = np.nanmean(data[y_top:y_bot, x_min:x_max], axis=1)
        grad    = np.convolve(np.gradient(profile), np.ones(50), 'same')
        rise_global = int(np.argmax(grad))

        # Find the position of the rise for each block of columns (fast,
        # and not thrown off by grain noise), then fill in the values for
        # the columns in between by interpolation, same idea as the
        # earlier curvature correction elsewhere in this codebase, but
        # here we only track this one landmark (where the gradient
        # starts rising) instead of following all 18 easily-confused
        # step edges.
        n_chunks = min(60, max(1, size_x // 150))
        rise_per_col = np.full(size_x, float(rise_global))
        if n_chunks > 2:
            chunk_edges = np.linspace(0, size_x, n_chunks + 1).astype(int)
            centers, rises = [], []
            search_hi = min(n_rows_avail, rise_global + 400)
            for k in range(n_chunks):
                cs, ce = chunk_edges[k], chunk_edges[k + 1]
                if ce - cs < 5:
                    continue
                with np.errstate(invalid='ignore'), warnings.catch_warnings():
                    warnings.filterwarnings('ignore', message='Mean of empty slice')
                    local_profile = np.nanmean(data[y_top:y_bot, x_min + cs : x_min + ce], axis=1)
                if not np.isfinite(local_profile).any():
                    continue  # this whole block of columns is inside a masked label
                              # region, skip it, np.interp fills the gap using its
                              # valid neighbors instead
                local_grad = np.convolve(np.gradient(local_profile), np.ones(50), 'same')
                rises.append(int(np.argmax(local_grad[:search_hi])))
                centers.append((cs + ce) / 2.0)
            if len(centers) >= 3:
                rise_per_col = np.interp(np.arange(size_x), centers, rises)

        margin = 30  # avoids the transition zone itself (steep slope)
        wedge_start_per_col = np.clip(rise_per_col + margin, 0, n_rows_avail - 10)

        if verbose:
            print(f'  Gradient rise: start ~{int(np.median(wedge_start_per_col))} px '
                  f'(drift {wedge_start_per_col.min():.0f}-{wedge_start_per_col.max():.0f} px)')

        from astropy.stats import sigma_clipped_stats

        # This number is used as a calibration anchor for the step
        # WIDTH, not as a fixed per-column step count: this plate's
        # design is known to have 18 physical steps, and we use that
        # fact to convert "median real signal extent" (in pixels) into
        # "the width of one physical step, in pixels". The number of
        # steps actually sampled per column afterwards is just whatever
        # fits into that column's own extent, it is not forced back to
        # exactly 18.
        NOMINAL_N_STEPS = 18

        def _column_extent(seg_smooth):
            """Finds the last index (counting from the rise) where the
            smoothed profile is still above the background floor level.
            We take the LAST such index rather than the first
            below-threshold one so that a dip that briefly drops low and
            then recovers, in the middle of the decline, doesn't cut the
            real extent short too early.

            The background reference level is picked by VALUE (the
            lowest ~3% of pixel values in the column), not by POSITION
            (e.g. "the last N pixels"): a column's true background
            doesn't reliably sit in exactly the last N pixels, a real,
            still-declining plateau can bleed into a fixed trailing
            window, which would inflate the spread estimate (MAD, the
            median absolute deviation, a robust way to measure how
            spread out values are that isn't thrown off by outliers) and
            push the threshold above real signal, misreading it as
            background and cutting the real extent short. True
            background pixels dominate the low end of the value
            distribution wherever they actually sit, so picking by value
            avoids this problem regardless of where they are."""
            near_bg = seg_smooth[seg_smooth <= np.percentile(seg_smooth, 3)]
            bg_level = np.median(near_bg)
            bg_mad   = np.median(np.abs(near_bg - bg_level)) * 1.4826
            peak     = np.max(seg_smooth[:50]) if len(seg_smooth) > 50 else np.max(seg_smooth)
            threshold = bg_level + max(5 * bg_mad, 0.02 * (peak - bg_level))
            above = seg_smooth > threshold
            return int(np.max(np.where(above)[0])) + 1 if above.any() else len(seg_smooth)

        extents = np.full(size_x, np.nan)
        for x in range(size_x):
            ws  = int(round(wedge_start_per_col[x]))
            seg = data[y_top + ws : y_bot, x_min + x].astype(np.float64)
            if len(seg) < 30:
                continue
            # A masked label region (see _mask_label_regions) can leave a
            # gap of NaN values in the middle of seg, we fill that gap
            # by interpolation just for extent detection here (which
            # only needs a reasonably smooth shape to find where the
            # decline ends), not for the actual step sampling below,
            # which keeps filtering NaN out of its own measurement
            # windows and only uses real (not made-up) pixels.
            nan_mask = ~np.isfinite(seg)
            if nan_mask.any():
                valid_idx = np.where(~nan_mask)[0]
                if len(valid_idx) < 30:
                    continue  # too much of this column is masked to say anything
                seg = seg.copy()
                seg[nan_mask] = np.interp(np.where(nan_mask)[0], valid_idx, seg[valid_idx])
            extents[x] = _column_extent(_median_filter1d(seg, size=15))

        valid_ext = np.isfinite(extents)
        if valid_ext.sum() < 5:
            raise ValueError('ETA staircase: could not measure a usable signal extent on enough columns.')
        step_width_px = max(5, int(round(np.median(extents[valid_ext]) / NOMINAL_N_STEPS)))

        n_steps_per_col = np.zeros(size_x, dtype=int)
        n_steps_per_col[valid_ext] = (extents[valid_ext] / step_width_px).astype(int)
        n_max = int(n_steps_per_col.max())
        if n_max < 2:
            raise ValueError('ETA staircase: fewer than 2 steps fit the detected signal extent, check the plate.')

        if verbose:
            print(f'  Signal extent: median {np.median(extents[valid_ext]):.0f} px '
                  f'(range {extents[valid_ext].min():.0f}-{extents[valid_ext].max():.0f} px)')
            print(f'  Step width: {step_width_px} px (calibrated from a {NOMINAL_N_STEPS}-step anchor) '
                  f'-> {int(n_steps_per_col[valid_ext].min())}-{n_max} steps per column '
                  f'(sigma-clipped mean per step window)')

        stairs = np.full((n_max, size_x, 2), np.nan)
        for x in range(size_x):
            n_k = n_steps_per_col[x]
            if n_k < 1:
                continue
            ws  = int(round(wedge_start_per_col[x]))
            seg = data[y_top + ws : y_bot, x_min + x].astype(np.float64)
            for k in range(n_k):
                lo, hi = k * step_width_px, min((k + 1) * step_width_px, len(seg))
                if hi - lo < step_width_px // 2:
                    break  # leftover shorter than half a step: not a full sample, drop it
                window = seg[lo:hi]
                window = window[np.isfinite(window)]
                if len(window) < 5:
                    continue
                # Sigma clipping means: repeatedly compute the mean/median
                # and standard deviation, drop points that are more than
                # a set number of standard deviations away, and repeat.
                # Here we run it directly on the raw pixels of each
                # step's own window (3 standard deviations, up to 5
                # rounds) to reject grain-noise and cosmic-ray outliers,
                # instead of relying indirectly on a 15-pixel median
                # filter plus reading a single pixel, and it now
                # averages over a whole physical step's worth of pixels
                # rather than just one.
                _, med, _ = sigma_clipped_stats(window, sigma=3.0, maxiters=5)
                # Measured intensity (the scanner reading after bias
                # subtraction) cannot physically be negative, a
                # clipped median that lands below 0 is just
                # bias-subtraction noise on a nearly-empty step, not a
                # real reading. We floor it at 0 instead of letting a
                # negative "intensity" propagate into later steps (the
                # background/fog level D0, the H&D curve fits).
                stairs[k, x, 0] = max(med, 0.0)
                stairs[k, x, 1] = ws + (lo + hi) / 2.0

        n_samples = n_max  # kept for the fog-subtraction block below

        # "Fog" (labeled D0) is the base darkness level the film has
        # even where it received no light at all, every measurement
        # includes it, so it has to be subtracted out to get the real
        # signal. We compute one D0 value per column, read from the
        # actual background pixels (the ones before the first step and
        # after the last sampled step), using the same sigma-clipped
        # median statistic used for the steps themselves (see the
        # matching helper in _window_stats below). We do NOT use the
        # minimum of the sampled STEPS for this: the "lowest sampled
        # step" is only a good stand-in for true background when a
        # column's detected signal extent reaches all the way down to
        # background, which isn't always the case. Same safeguard as the
        # bias subtraction earlier in this file: take the minimum of
        # BOTH zones (before the rise and after the decline), not just
        # one, contamination can only push a zone's reading up, never
        # below the true background, so whichever zone is clean wins.
        step_vals  = stairs[:, :, 0]

        def _background_zone(profile, lo, hi):
            w = profile[max(0, int(lo)) : min(len(profile), int(hi))]
            w = w[np.isfinite(w)]
            if len(w) < 5:
                return np.nan
            _, med, _ = sigma_clipped_stats(w, sigma=3.0, maxiters=5)
            return max(float(med), 0.0)

        d0_per_col = np.full(size_x, np.nan)
        for x in range(size_x):
            n_k = n_steps_per_col[x]
            if n_k < 1:
                continue
            ws = int(round(wedge_start_per_col[x]))
            # Uses the whole y_top:y_bot range (NOT relative to ws like
            # the sampling loop's `seg` above), the pre-rise zone is
            # everything before the rise, which by definition sits
            # before ws.
            full_profile = data[y_top : y_bot, x_min + x].astype(np.float64)
            pre_bg  = _background_zone(full_profile, 0, ws)
            post_bg = _background_zone(full_profile, ws + n_k * step_width_px, len(full_profile))
            zone_bg = np.nanmin([pre_bg, post_bg]) if (np.isfinite(pre_bg) or np.isfinite(post_bg)) else np.nan
            if np.isfinite(zone_bg):
                d0_per_col[x] = zone_bg
            else:
                # Neither background zone had enough pixels (the signal
                # extent covers roughly the whole segment), fall back
                # to the darkest sampled step instead, same as the older
                # method did.
                col_steps = step_vals[:, x]
                if np.isfinite(col_steps).any():
                    d0_per_col[x] = np.nanmin(col_steps)

        valid_d0 = np.isfinite(d0_per_col)
        if valid_d0.sum() >= 5:
            # Same rule as before: each column subtracts ONLY its own D0
            # value, never borrowing from neighboring columns. A column
            # with no valid step at all gets D0=0 (i.e. no subtraction
            # is applied).
            d0_col = np.where(valid_d0, d0_per_col, 0.0)
            stairs[:, :, 0] -= d0_col[None, :]
            if verbose:
                print(f'  ETA track fog (D0 = min of pre-rise/post-decline background, per-column): '
                      f'median={np.median(d0_col[valid_d0]):.1f} '
                      f'(min={d0_col[valid_d0].min():.1f}, max={d0_col[valid_d0].max():.1f})')
        else:
            d0_col = np.zeros(size_x)
        # We keep this (in raw units, the value that was actually
        # subtracted) so diagnostic plots can display it later,
        # self.stairs only holds (density minus D0) from here on, so
        # without saving this separately the D0 value that was used
        # could no longer be recovered.
        self._d0_per_col = d0_col

        ########## Wavelength calibration ##########
        if self.calib_file is not None:
            lamp_profile = np.mean(
                data[calibrations['top']['y']['min'] : calibrations['top']['y']['max'],
                     x_min : x_max],
                axis=0
            )
            try:
                wc = waves_calibration()
                wl, rms, n_pk, use_rev_eta, _wl_lo, _wl_hi = wc.fe_calibration(
                    lamp_profile, self.calib_file,
                    xpixsz_um=xpixsz_um,
                    calib_min_A=calib_min_A, calib_max_A=calib_max_A,
                    verbose=verbose,
                )
                if use_rev_eta:
                    wl = wl[::-1]
                self.wavelengths = wl
                if verbose:
                    print(f'  Wavelength calibration: RMS={rms:.2f} A  ({n_pk} lines)  '
                          f'Range {wl[0]:.0f}-{wl[-1]:.0f} A')
            except Exception as e:
                if verbose:
                    print(f'  Wavelength calibration skipped: {e}')
                self.wavelengths = np.arange(size_x, dtype=float)
        else:
            self.wavelengths = np.arange(size_x, dtype=float)

        self.stairs = stairs
        self._built = True

        # Assigns each step a fixed, known log(I) value (see DLOGI)
        # based on its physical position: step index 0 is the one
        # sampled right after the rise (the brightest step), and
        # increasing index moves toward y_bot / background (the darkest
        # steps), see the "Sampling of the gradient" block above. This
        # replaces the older approach of labeling steps by their
        # measured brightness RANK (sorting steps by median intensity):
        # since we now know the fixed spacing between steps, there's no
        # need to guess the step order from noisy measured brightness
        # anymore, and using the real fixed physical order is required
        # for the per-step-vs-wavelength fit below to make sense at all
        # (step i must refer to the same physical exposure level in
        # every column).
        self._logI_by_step = self.DLOGI * (n_samples - 1 - np.arange(n_samples))

        # Fits, for each exposure step, how its measured (density minus
        # D0) value varies with WAVELENGTH across the whole plate. This
        # is "Jacques' page-3 method" (named after the reference
        # document that describes it): for one FIXED exposure level
        # (one step), the measured response as a function of wavelength
        # is a smooth curve across the whole plate (shaped by the lamp's
        # spectrum combined with the film's sensitivity by wavelength),
        # not just noise. Fitting this directly, using every column
        # instead of a narrow +/-20-column neighborhood, is what gives
        # continuity across wavelength, the older per-column fit that
        # only pooled nearby columns had no such continuity beyond that
        # narrow window.
        self._step_curves = self._build_step_curves(verbose=verbose)

        # We pick which fitting function to use (linear / quadratic /
        # cubic / PCHIP, a smooth spline that passes through every
        # point) by cross-validation (testing how well a fit predicts
        # points it wasn't trained on) rather than fixing one function
        # in advance, each ETA plate has its own version of the
        # density-to-intensity curve (film, development, and exposure
        # conditions all differ), so nothing guarantees that a function
        # that worked well for one plate will suit the next. See
        # _select_curve_model.
        self.curve_model, cv_report = self._select_curve_model(verbose=verbose)

        if verbose:
            print(f'  ETA built: {stairs.shape[0]} steps x {size_x} columns')
            cv_str = ', '.join(f'{m}={e:.4f}' for m, e in
                                sorted(cv_report.items(), key=lambda kv: kv[1]))
            print(f'  Fitting function chosen: {self.curve_model}  '
                  f'(cross-validation RMSE: {cv_str})')

        return self

    ########## Per-step (D-D0) vs wavelength fits (Jacques' method) ##########

    # Regular wavelength bin width used by Jacques' page-3 method (both
    # the fit here and its diagnostic plot in plot_step_curves): a FIXED
    # bin width in Angstrom (a unit of wavelength) rather than a fixed
    # bin COUNT, so the binning resolution represents the same physical
    # wavelength range on every plate, regardless of how wide that
    # plate's calibrated wavelength range happens to be.
    STEP_CURVE_BIN_A = 150.0

    def _build_step_curves(self, bin_width_A=None, min_per_bin=3, verbose=False):
        """
        For each exposure step (each fixed log(I) value, see the
        DLOGI class constant above, the fixed 0.2 spacing between
        steps), fits how its measured value, density minus D0, where
        D0 is the background/fog brightness level subtracted earlier,
        varies with WAVELENGTH across the whole plate. This is "Jacques'
        page-3 method" (named after the reference document that
        describes it): group the step's values into wavelength bins
        (taking the median per bin averages out grain noise, the random
        speckle naturally present in scanned photographic film, the
        same purpose column-pooling served before), then fit a single
        PCHIP curve (piecewise cubic spline, smooth and won't overshoot)
        per step over those regularly-spaced bins (see STEP_CURVE_BIN_A),
        using every column instead of a narrow +/-20-column window.

        Returns a list of length n_steps, where each entry is either
        None (too few valid bins for that step to fit) or a curve tuple
        as produced by _fit_wavelength_curve.
        """
        bin_width_A = bin_width_A or self.STEP_CURVE_BIN_A
        I_all = self.stairs[:, :, 0]
        n_steps, n_cols = I_all.shape
        wl = self.wavelengths
        if wl is None or len(wl) != n_cols:
            if verbose:
                print('  Step/wavelength curves skipped: no wavelength axis')
            return [None] * n_steps

        wl_lo, wl_hi = np.nanmin(wl), np.nanmax(wl)
        if not np.isfinite(wl_lo) or not np.isfinite(wl_hi) or wl_hi <= wl_lo:
            return [None] * n_steps
        n_bins    = max(1, int(round((wl_hi - wl_lo) / bin_width_A)))
        bin_edges = np.linspace(wl_lo, wl_hi, n_bins + 1)
        bin_idx   = np.clip(np.digitize(wl, bin_edges) - 1, 0, n_bins - 1)

        step_curves = []
        n_ok = 0
        for i in range(n_steps):
            vals  = I_all[i]
            valid = np.isfinite(vals)
            bc_list, bv_list = [], []
            for b in range(n_bins):
                sel = valid & (bin_idx == b)
                if sel.sum() >= min_per_bin:
                    bc_list.append(0.5 * (bin_edges[b] + bin_edges[b + 1]))
                    bv_list.append(float(np.median(vals[sel])))
            curve = None
            if len(bc_list) >= 4:
                curve = self._fit_wavelength_curve(np.array(bc_list), np.array(bv_list))
            if curve is not None:
                n_ok += 1
            step_curves.append(curve)

        if verbose:
            print(f'  Step/wavelength curves: {n_ok}/{n_steps} steps fitted '
                  f'({n_bins} bins of {bin_width_A:.0f} A, >= {min_per_bin} columns/bin)')
        return step_curves

    @staticmethod
    def _fit_wavelength_curve(wl_k, val_k):
        """
        Fits a PCHIP curve (piecewise cubic spline that stays smooth and
        doesn't overshoot) of one step's value, density minus D0, the
        background/fog brightness level subtracted earlier, as a
        function of wavelength. This is NOT assumed to be monotonic
        (always increasing or always decreasing), unlike the
        intensity-to-log(I) curves used elsewhere: the response of a
        fixed step plotted against wavelength is shaped by both the
        lamp's own spectrum (how bright it is at each wavelength) and
        the film's sensitivity at each wavelength, and typically forms a
        hump (rises then falls), see the diagnostic image
        diag_ETA6_jacques_page3_vs_wavelength.png for what this actually
        looks like. PCHIP handles that fine: it only keeps the curve
        monotonic in the stretches where the data itself already is,
        it doesn't force the whole curve to be.

        For extrapolating past the edges of the fitted wavelength range,
        this uses the same safeguard as the PCHIP branch of
        _fit_curve_model: the extrapolation slope is estimated from a
        line fit over several points near the edge (a "robust
        regression"), rather than from the PCHIP curve's own derivative
        at just the single edge point, a slope based on only one point
        is too sensitive to noise.
        """
        order = np.argsort(wl_k)
        wl_s, val_s = wl_k[order], val_k[order]
        wl_s, uniq  = np.unique(wl_s, return_index=True)
        val_s = val_s[uniq]
        if len(wl_s) < 4:
            return None
        pchip = PchipInterpolator(wl_s, val_s, extrapolate=False)
        n_edge   = min(4, len(wl_s))
        deriv_lo = float(np.polyfit(wl_s[:n_edge], val_s[:n_edge], 1)[0])
        deriv_hi = float(np.polyfit(wl_s[-n_edge:], val_s[-n_edge:], 1)[0])
        return (pchip, deriv_lo, deriv_hi, wl_s, val_s)

    @staticmethod
    def _eval_wavelength_curve(curve, wl):
        pchip, deriv_lo, deriv_hi, wl_s, val_s = curve
        if wl < wl_s[0]:
            return float(val_s[0] + deriv_lo * (wl - wl_s[0]))
        elif wl > wl_s[-1]:
            return float(val_s[-1] + deriv_hi * (wl - wl_s[-1]))
        return float(pchip(wl))

    def _reconstruct_curve_points(self, wl, purge_tol_steps=0.5):
        """
        Reconstructs the local (intensity, log(I)) pairs of the
        density-to-intensity curve AT THIS EXACT WAVELENGTH, one point
        per exposure step, each evaluated from that step's own
        wavelength fit (self._step_curves, the list of per-step curves
        built by _build_step_curves). This is what gives continuity
        across the plate: two nearby wavelengths reconstruct nearly
        identical curves, because both are read off the same smooth
        per-step fits, unlike the older approach (pooling raw values
        from +/-20 neighboring columns), which had no relation to
        wavelength beyond that narrow window.

        purge_tol_steps: tolerance, in units of DLOGI (the fixed 0.2
        spacing between steps on the log(I) axis, see the DLOGI class
        constant), used by the monotonicity purge below, which removes
        points that are out of order (a point must not be much darker
        in log(I) than an earlier, brighter point already kept). Same
        idea as the older rank-based tolerance of 0.02 (on a [0,1] axis
        spanning about 18 steps, i.e. about 35% of one step's spacing),
        just rescaled to the new fixed-DLOGI axis. Real order-inversions
        should be rarer now, since the inputs are already smoothed
        per-step fits rather than raw pixels, so this tolerance is
        deliberately generous rather than tight.
        """
        I_list, L_list = [], []
        if self._step_curves is not None and self._logI_by_step is not None:
            for i, sc in enumerate(self._step_curves):
                if sc is None:
                    continue
                val = self._eval_wavelength_curve(sc, wl)
                if np.isfinite(val) and val > 0:
                    I_list.append(val)
                    L_list.append(self._logI_by_step[i])
        I_s, L_s = np.array(I_list), np.array(L_list)
        if len(I_s) < 2:
            return I_s, L_s
        order = np.argsort(I_s)
        I_sorted, L_sorted = I_s[order], L_s[order]
        tol = purge_tol_steps * self.DLOGI
        keep, run_max = np.ones(len(I_sorted), dtype=bool), -np.inf
        for k in range(len(L_sorted)):
            if L_sorted[k] < run_max - tol:
                keep[k] = False
            else:
                run_max = max(run_max, L_sorted[k])
        I_k, L_k = I_sorted[keep], L_sorted[keep]
        I_k, uniq = np.unique(I_k, return_index=True)
        return I_k, L_k[uniq]

    def _select_curve_model(self, n_sample_cols=25, verbose=False):
        """
        Figures out which function family ('linear', 'quadratic', 'cubic',
        'pchip', etc.) best describes the measured intensity -> log(I)
        relationship for THIS specific ETA plate. It does this via
        "leave-one-out cross-validation": for a sample of representative
        columns, repeatedly hide one data point, fit the candidate
        function on the rest, and check how well it predicts the hidden
        point, then compare functions by that prediction error.

        We need this because no function fixed in advance (always a
        straight line, or always a PCHIP spline) has any reason to suit
        every plate, each combination of film, development process,
        and exposure has its own version of this curve. Just measuring
        the fitting error on the training points themselves would always
        favor PCHIP, since a spline can be made to pass exactly through
        every point it was given, regardless of whether that's the right
        shape. Leave-one-out instead compares each candidate function's
        ability to PREDICT a point it never saw, the only fair way to
        compare a simple 2-parameter model against a flexible spline
        that has roughly as many free parameters as data points.

        The sample points come from _reconstruct_curve_points (the
        per-step wavelength fits evaluated at each sampled column's
        wavelength), the same source apply() uses when actually
        calibrating a spectrum, so the function family chosen here stays
        consistent with how it will actually be used.
        """
        n_steps, n_cols = self.stairs.shape[:2]

        margin = min(500, n_cols // 4)
        if n_cols - 1 - 2 * margin < 1:
            sample_cols = np.array([n_cols // 2])
        else:
            sample_cols = np.linspace(margin, n_cols - 1 - margin, n_sample_cols).astype(int)
            sample_cols = np.clip(np.unique(sample_cols), 0, n_cols - 1)

        candidates = ['linear', 'quadratic', 'cubic', 'log', 'exp', 'pchip', 'logistic']
        cv_sq_errors = {m: [] for m in candidates}

        for col in sample_cols:
            wl_col = self.wavelengths[col] if self.wavelengths is not None else None
            if wl_col is None:
                continue
            I_k, L_k = self._reconstruct_curve_points(wl_col)
            n = len(I_k)
            if n < 6:
                continue

            for model in candidates:
                sq_errs = []
                ok = True
                for i in range(n):
                    mask = np.ones(n, dtype=bool)
                    mask[i] = False
                    curve = self._fit_curve_model(I_k[mask], L_k[mask], model)
                    if curve is None:
                        ok = False
                        break
                    pred = self._eval_curve_model(curve, I_k[i])
                    sq_errs.append((pred - L_k[i]) ** 2)
                if ok and sq_errs:
                    cv_sq_errors[model].append(float(np.mean(sq_errs)))

        avg_cv = {
            m: float(np.sqrt(np.mean(errs)))
            for m, errs in cv_sq_errors.items() if errs
        }
        if not avg_cv:
            if verbose:
                print('  Function selection: too few points, falling back to "linear"')
            return 'linear', {}

        best_model = min(avg_cv, key=avg_cv.get)
        return best_model, avg_cv

    @staticmethod
    def _fit_logistic_params(I_k, L_k):
        """Fits a sigmoid (S-shaped) curve, of the form
        L_lo + (L_hi-L_lo)/(1+exp(-k*(x-x0))), to the real points.
        Returns None if there aren't enough points or the fit doesn't
        converge (same caution as the 'exp' model below, we never
        force a fit that doesn't work). This is pulled out into its own
        function since it's used both as a standalone 'logistic'
        candidate function and as an extrapolation ceiling for 'pchip'
        (see below)."""
        if len(I_k) < 5:
            return None
        def _logistic_f(x, l_lo, l_hi, k, x0):
            return l_lo + (l_hi - l_lo) / (1.0 + np.exp(-k * (x - x0)))
        try:
            span = max(float(np.ptp(I_k)), 1.0)
            k0   = 4.0 / span
            p0   = [float(L_k.min()), float(L_k.max()), k0, float(np.median(I_k))]
            popt, _ = curve_fit(_logistic_f, I_k, L_k, p0=p0, maxfev=5000)
            if not np.all(np.isfinite(popt)):
                return None
            return tuple(popt)
        except Exception:
            return None

    @staticmethod
    def _fit_curve_model(I_k, L_k, model):
        """Fits the given 'model' function on (I_k, L_k). Returns None
        if there aren't enough points, or if the fit fails, non-linear
        functions aren't guaranteed to converge to a solution. The 'log'
        and 'exp' models aren't excluded ahead of time, but we won't
        force a fit that has no real reason to succeed."""
        if model == 'pchip':
            if len(I_k) < 4:
                return None
            pchip = PchipInterpolator(I_k, L_k, extrapolate=False)
            # Slope used to extrapolate beyond the edges: a linear
            # regression line fitted over the last/first few points (up
            # to 4), rather than the PCHIP curve's own instantaneous
            # slope at just the single edge point. That single-point
            # slope is determined only by the pair of steps closest to
            # the edge, so grain noise there directly swings the slope
            # value. Fitting a line across several points smooths that
            # noise out, while still tracking the real slope of the
            # density-to-intensity curve's "elbow" near saturation
            # (where the curve flattens out at high exposure).
            n_edge = min(4, len(I_k))
            deriv_lo = float(np.polyfit(I_k[:n_edge], L_k[:n_edge], 1)[0])
            deriv_hi = float(np.polyfit(I_k[-n_edge:], L_k[-n_edge:], 1)[0])
            # We tried fitting a sigmoid on the same real points to use
            # as an extrapolation ceiling instead of this straight line,
            # and dropped it: the leave-one-out cross-validation already
            # tests extrapolation quality directly, and with only about
            # 17 points per test fold, the 4-parameter sigmoid is poorly
            # constrained and unstable, less reliable than a simple
            # linear regression for predicting the point that was left out.
            return ('pchip', (pchip, deriv_lo, deriv_hi), I_k, L_k)
        if model == 'log':
            # y = a*ln(x)+b is linear once you take ln(x), so there's no
            # need for the non-linear curve_fit solver here, this
            # always converges as long as I_k > 0, which holds here
            # since these are positive measured intensities.
            if len(I_k) < 3 or np.any(I_k <= 0):
                return None
            coeffs = np.polyfit(np.log(I_k), L_k, 1)
            return ('log', coeffs, I_k, L_k)
        if model == 'exp':
            if len(I_k) < 4:
                return None
            def _exp_f(x, a, b, c):
                return a * np.exp(b * x) + c
            try:
                # Small starting value b0, since I_k typically runs from
                # about 1e3 to 1e5 (raw intensity counts), exp(b*x)
                # would blow up numerically if b weren't scaled down to
                # match that range.
                b0 = 1.0 / max(float(np.ptp(I_k)), 1.0)
                p0 = [L_k[-1] - L_k[0], b0, L_k[0]]
                popt, _ = curve_fit(_exp_f, I_k, L_k, p0=p0, maxfev=5000)
                if not np.all(np.isfinite(popt)):
                    return None
                return ('exp', tuple(popt), I_k, L_k)
            except Exception:
                return None
        if model == 'logistic':
            # Unlike pchip/linear, a logistic (sigmoid) curve naturally
            # flattens out at both ends (its asymptotes L_lo/L_hi are
            # fitted directly on the real points) instead of needing a
            # separate extrapolation rule, useful for columns where the
            # star's signal exceeds the brightest measured step. It
            # levels off plausibly instead of shooting off to infinity
            # like the pointwise derivative would, or growing without
            # bound like a straight line would. build() only ends up
            # using this model if cross-validation genuinely shows it
            # predicts better than the other candidates, nothing
            # forces its use otherwise.
            params = IntensityCalibration._fit_logistic_params(I_k, L_k)
            if params is None:
                return None
            return ('logistic', params, I_k, L_k)
        degree = {'linear': 1, 'quadratic': 2, 'cubic': 3}[model]
        if len(I_k) < degree + 2:
            return None
        coeffs = np.polyfit(I_k, L_k, degree)
        return (model, coeffs, I_k, L_k)

    @staticmethod
    def _eval_logistic(params, raw_val):
        l_lo, l_hi, k, x0 = params
        return l_lo + (l_hi - l_lo) / (1.0 + np.exp(-np.clip(k * (raw_val - x0), -50, 50)))

    @staticmethod
    def _eval_curve_model(curve, raw_val, clip_bounds=None):
        """Evaluates a curve produced by _fit_curve_model at raw_val, and
        clamps the result to a safe range (see below).

        clip_bounds: optional (lo, hi) override for the safety ceiling
        below. When None, this falls back to a margin proportional to
        this curve's OWN training span (L_k). apply() instead passes an
        explicit, PLATE-WIDE bound, which is safer near the saturating
        "shoulder" of the density-to-intensity curve (where it flattens
        out at high exposure): there, the fitted edge slope is steep,
        and a margin proportional to just this one curve's own span
        could let extrapolation run far past a physically sensible
        range.
        """
        model, params, I_k, L_k = curve
        if model == 'pchip':
            pchip, deriv_lo, deriv_hi = params
            if raw_val < I_k[0]:
                val = L_k[0] + deriv_lo * (raw_val - I_k[0])
            elif raw_val > I_k[-1]:
                val = L_k[-1] + deriv_hi * (raw_val - I_k[-1])
            else:
                val = float(pchip(raw_val))
        elif model == 'log':
            a, b = params
            val = a * np.log(max(raw_val, 1e-9)) + b
        elif model == 'exp':
            a, b, c = params
            val = a * np.exp(np.clip(b * raw_val, -50, 50)) + c
        elif model == 'logistic':
            val = IntensityCalibration._eval_logistic(params, raw_val)
        else:
            val = float(np.polyval(params, raw_val))
        # This is a safety ceiling against a runaway extrapolation (from
        # a badly-behaved fit, or a nearly-empty column with too little
        # data). With the robust edge slope computed above, a stellar
        # spectral line that slightly exceeds the staircase's measured
        # maximum, which commonly happens on strong hydrogen lines
        # like H-delta/H-gamma, now stays close to the training range
        # instead of being clipped at the very first point it goes past
        # it. So this margin is not the everyday operating limit, it's a
        # backstop against genuine runaway values.
        # A margin proportional to this curve's own L_k span breaks down
        # right where it matters most, near the saturating "shoulder"
        # of the curve (where it flattens out at high exposure), where
        # the fitted edge slope (deriv_hi above) is steep, so a
        # proportional bound could let extrapolation run far past a
        # physically sensible range. Prefer an explicit, plate-wide
        # clip_bounds (apply() passes self._logI_by_step's full range
        # plus or minus one DLOGI step) over this local fallback
        # whenever one is available.
        if clip_bounds is not None:
            lo, hi = clip_bounds
        else:
            span = float(L_k.max() - L_k.min()) or 1.0
            lo   = float(L_k.min()) - 0.2 * span
            hi   = float(L_k.max()) + 0.35 * span
        return float(np.clip(val, lo, hi))

    ########## Application to the stellar spectrum ##########

    def apply(self, flux_1d, wavelengths):
        """
        Applies the intensity calibration to a 1D spectrum.

        For each pixel of the spectrum, we look up where its brightness
        falls on the film's density-to-intensity curve (the "H&D curve",
        see the module docstring at the top of this file) and return the
        corrected (relative) light intensity, or flux.

        Parameters
        ----------
        flux_1d     : 1D array  raw gray levels (brightness) of the
                      stellar spectrum, as scanned
        wavelengths : 1D array  corresponding wavelengths (A, Angstrom)

        Returns
        -------
        flux_corr : 1D array  flux calibrated in intensity
        reliable  : 1D bool array  True if the pixel's raw value stayed
                    within the range actually measured by the staircase
                    at the column used, False if that value had to be
                    extrapolated beyond that range (a zone where no
                    function can recreate information the measurements
                    never had in the first place, see build_eta.py
                    --plot to visualize it)
        """
        if not self._built:
            raise RuntimeError('Call build() or from_file() before apply().')

        flux_corr = flux_1d.copy().astype(float)
        # Per-pixel reliability flag: stays True as long as raw_val
        # falls within the range [I_k[0], I_k[-1]] actually measured by
        # the staircase at the column used, and becomes False as soon as
        # we have to extrapolate past that range, since that's where the
        # fit becomes unreliable. Don't confuse this with quality_bad_col
        # (a plate defect on the star's own side of the data, computed in
        # main.py), this flag is specifically about the limits of the
        # ETA calibration itself.
        reliable  = np.ones(len(flux_1d), dtype=bool)
        n_cols    = self.stairs.shape[1]

        # Some ETA columns are locally degraded (a physical plate
        # defect, dust, a scratch...) with far fewer valid steps than
        # usual. Using them as-is would produce a fake flat ceiling over
        # the whole affected range (raw_val would keep getting clipped
        # to I_sorted[-1], the highest measured value). So instead we
        # detect these columns and borrow the density-to-intensity curve
        # from the nearest healthy column instead of making up data,
        # that fills the gap with the best real information available
        # (the nearest good calibration in wavelength) without
        # pretending we measured something we didn't.
        I_all         = self.stairs[:, :, 0]
        valid_all     = np.isfinite(I_all) & (I_all > 0)
        valid_counts  = valid_all.sum(axis=0)
        n_steps       = I_all.shape[0]

        # Just counting valid steps isn't enough, and checking only the
        # brightest step isn't either: a localized defect (a stuck
        # label, dust, a scratch) doesn't necessarily hit the same steps
        # from one column to the next, it might degrade only the dark
        # steps in one column and the bright step in its neighbor. So
        # instead we compare EACH step against its own local reference
        # value (the step's row of values, with gaps filled in by
        # interpolation, then smoothed with a sliding median across
        # neighboring columns, using a window that's wide compared to a
        # typical defect): a column counts as degraded as soon as A
        # SINGLE valid step deviates too much from what it should
        # locally be. The reference stays local (based on nearby
        # columns) rather than global (the whole plate), because the
        # lamp's brightness naturally drifts smoothly with wavelength
        # anyway.
        # The window is capped at 999 columns: a much wider window
        # (closer to n_cols/3) would let the median smoothing "bleed" a
        # localized defect (e.g. a stuck label) far past its own extent,
        # even though the real defect only covers its immediate
        # neighbors. A narrower window lets healthy columns just past
        # the actual defect be recognized as healthy again.
        win     = max(51, min(999, (n_cols // 3) | 1))
        col_idx = np.arange(n_cols)
        local_ref_all = np.zeros_like(I_all)
        for i in range(n_steps):
            valid_i = valid_all[i]
            if valid_i.sum() < 2:
                continue
            interp_row       = np.interp(col_idx, col_idx[valid_i], I_all[i, valid_i])
            local_ref_all[i] = _median_filter1d(interp_row, size=win)

        # Dark steps (close to the bias level) are inherently noisy in
        # relative terms, even on a perfectly healthy column, their
        # deviation from the local reference can be over 100%. Including
        # them would drown the check in false alarms. So we only check
        # steps that are bright enough (at least 25% of the brightest
        # step), where the relative noise stays low under normal
        # conditions.
        step_typical = np.median(local_ref_all, axis=1)
        use_step     = step_typical >= 0.25 * np.max(step_typical)

        # Position on the log(I) axis: uses the fixed physical step
        # spacing (DLOGI=0.2 per step, from Jacques' reference
        # measurements on plate W6849, see build()'s comment on
        # self._logI_by_step).
        #
        # Backward compatibility: self._logI_by_step is set by build()
        # but is absent from calibration files saved before that field
        # existed (from_file() leaves it None), fall back to the old
        # rank-based axis rather than fail to load them.
        if self._logI_by_step is not None and len(self._logI_by_step) == n_steps:
            log_H_by_step = self._logI_by_step
        else:
            step_order    = np.argsort(step_typical)
            log_H_by_step = np.empty(n_steps)
            log_H_by_step[step_order] = np.linspace(0, 1, n_steps)

        rel_dev = np.zeros_like(I_all)
        with np.errstate(divide='ignore', invalid='ignore'):
            rel_dev[use_step] = (
                np.abs(I_all[use_step] - local_ref_all[use_step]) /
                np.maximum(local_ref_all[use_step], 1e-9)
            )

        # Disqualifying a column just because one step deviates is too
        # strict: even among bright-enough steps, one can drift by more
        # than 20% purely from isolated measurement noise, without the
        # column actually being degraded. A real physical defect (a
        # label, a large exposure gap) affects several steps at once, so
        # we require at least 2 deviant steps at the same time before
        # flagging a column.
        dev_thr     = 0.20
        min_bad     = 2
        bad_step    = valid_all & use_step[:, None] & (rel_dev > dev_thr)
        n_bad_steps = bad_step.sum(axis=0)
        count_thr   = max(2, int(0.8 * np.median(valid_counts)))

        # The per-step check alone isn't enough: a column can look
        # "consistent" with a local reference that is itself depressed
        # (for example, at the edge of a large defect like the
        # 3940-4045 A gap) without actually being bright enough to cover
        # the star's real flux, which would just reproduce the same
        # flat ceiling problem further down the line. So we also require
        # the column's brightest step to come close to the local
        # reference of the plate's globally brightest step, the most
        # reliable brightness landmark we have available.
        max_I_per_col = np.where(valid_all, I_all, 0.0).max(axis=0)
        top_step      = int(np.argmax(step_typical))
        bright_ok     = max_I_per_col >= 0.9 * np.maximum(local_ref_all[top_step], 1e-9)

        healthy = (valid_counts >= count_thr) & (n_bad_steps < min_bad) & bright_ok

        # A single "unhealthy" column surrounded by healthy ones usually
        # isn't a real defect, the criteria above are sensitive enough
        # to flip noisily from one column to the next, which would
        # redirect that column to a fallback with a different profile
        # and cause a visible jump in the final spectrum. A real
        # physical defect covers a RANGE of columns, not just one, so we
        # only keep "unhealthy" stretches of at least min_run_len
        # consecutive columns; shorter stretches get treated as healthy
        # (just classification noise, not an actual defect).
        min_run_len = 5
        if healthy.any() and not healthy.all():
            unhealthy_runs = _utils().consecutive(np.where(~healthy)[0])
            for run in unhealthy_runs:
                if len(run) < min_run_len:
                    healthy[run] = True

        if healthy.any() and not healthy.all():
            healthy_idx  = np.where(healthy)[0]
            all_idx      = np.arange(n_cols)
            pos          = np.clip(np.searchsorted(healthy_idx, all_idx), 0, len(healthy_idx) - 1)
            right_idx    = healthy_idx[pos]
            left_idx     = healthy_idx[np.clip(pos - 1, 0, len(healthy_idx) - 1)]
            use_left     = np.abs(all_idx - left_idx) <= np.abs(right_idx - all_idx)
            nearest_healthy_col = np.where(use_left, left_idx, right_idx)
        else:
            healthy_idx = np.where(healthy)[0]
            nearest_healthy_col = np.arange(n_cols)

        # Just borrowing the NEAREST healthy column isn't enough by
        # itself: a column can be "healthy" (locally consistent) without
        # actually covering the star's real brightness at that spot
        # (e.g. at the edge of a large defect). So when the column we'd
        # normally assign doesn't cover raw_val, we search for the
        # nearest healthy column whose measured [min, max] range
        # actually does contain it, always staying on the SAME plate
        # (borrowing from a different plate would be invalid, since two
        # different exposures have different density-to-intensity
        # curves). If nothing fits within a reasonable search radius, we
        # fall back to the nearest healthy column as before, and let the
        # value get clamped as a last resort.
        min_I_per_col = np.where(valid_all, I_all, np.inf).min(axis=0)
        healthy_min_I = min_I_per_col[healthy_idx]
        healthy_max_I = max_I_per_col[healthy_idx]
        max_search_radius = 3000

        def _find_covering_col(col0, raw_val):
            if len(healthy_idx) == 0:
                return col0
            pos  = int(np.searchsorted(healthy_idx, col0))
            lo   = pos - 1
            hi   = pos
            n_h  = len(healthy_idx)
            while (lo >= 0 or hi < n_h):
                use_lo = lo >= 0 and (hi >= n_h or (col0 - healthy_idx[lo]) <= (healthy_idx[hi] - col0))
                k = lo if use_lo else hi
                cand = healthy_idx[k]
                if abs(cand - col0) > max_search_radius:
                    break
                if healthy_min_I[k] <= raw_val <= healthy_max_I[k]:
                    return int(cand)
                if use_lo:
                    lo -= 1
                else:
                    hi += 1
            return int(nearest_healthy_col[col0])

        # Density-to-intensity curve per column: fitted using whichever
        # function family build() -> _select_curve_model() chose for
        # THIS plate (via cross-validation over a sample of columns, see
        # the comment there), not a fixed function, nothing guarantees
        # that a straight line (or PCHIP, or a polynomial) suits every
        # ETA plate. The curve is cached per column since several pixels
        # can end up sharing the same column (from the covering-column
        # search above).
        #
        # The points used come from _reconstruct_curve_points (Jacques'
        # method): each exposure step's per-wavelength fit
        # (self._step_curves, built using EVERY column) evaluated at
        # this exact column's wavelength. Two nearby columns now
        # reconstruct nearly identical curves, because they're read off
        # the same smooth per-step fits, this is what gives continuity
        # across the whole plate, not just within a +/-20 column
        # neighborhood.
        curve_model  = self.curve_model or 'linear'
        _curve_cache = {}
        _have_step_curves = self._step_curves is not None and self._logI_by_step is not None
        # Fallback pooling window width, only used for calibration files
        # saved before the per-step wavelength fits existed (i.e.
        # from_file() with no self._step_curves), same method used
        # before this change was made.
        _CURVE_HALFWIN = 20

        def _get_curve(col):
            if col in _curve_cache:
                return _curve_cache[col]

            if _have_step_curves and self.wavelengths is not None and len(self.wavelengths) == n_cols:
                I_k, L_k = self._reconstruct_curve_points(self.wavelengths[col])
                purge_frac = 0.0  # points come from smoothed per-step fits, not raw pixels
            else:
                lo = max(0, col - _CURVE_HALFWIN)
                hi = min(n_cols, col + _CURVE_HALFWIN + 1)
                block = I_all[:, lo:hi]
                with np.errstate(invalid='ignore'):
                    masked = np.where(block > 0, block, np.nan)
                    all_nan_rows = np.all(np.isnan(masked), axis=1)
                    step_intensities = np.full(n_steps, np.nan)
                    step_intensities[~all_nan_rows] = np.nanmedian(masked[~all_nan_rows], axis=1)
                valid = np.isfinite(step_intensities) & (step_intensities > 0)
                if valid.sum() < 2:
                    _curve_cache[col] = None
                    return None
                I_steps = step_intensities[valid]
                logH    = log_H_by_step[valid]
                sort_idx = np.argsort(I_steps)
                I_sorted = I_steps[sort_idx]
                L_sorted = logH[sort_idx]
                # Remove local order inversions, noisy dark steps whose
                # measured brightness rank breaks the expected increasing
                # order at this column, by tracking the running maximum
                # seen so far and only keeping a strictly increasing
                # sequence.
                keep = np.ones(len(I_sorted), dtype=bool)
                run_max = -np.inf
                for k in range(len(L_sorted)):
                    if L_sorted[k] < run_max - 0.02:
                        keep[k] = False
                    else:
                        run_max = max(run_max, L_sorted[k])
                I_k, L_k = I_sorted[keep], L_sorted[keep]
                I_k, uniq_idx = np.unique(I_k, return_index=True)
                L_k = L_k[uniq_idx]
                purge_frac = 1.0 - (keep.sum() / len(I_sorted))

            if len(I_k) < 2:
                _curve_cache[col] = None
                return None
            # If too many steps had to be removed as degraded (lots of
            # order-inversions purged above, only happens on the older
            # pooling code path), the sequence of values at this column
            # is too noisy for a local interpolation method like
            # pchip/cubic to be reliable, since those are sensitive to
            # every single point; a straight line holds up much better
            # in that case. This doesn't apply to the newer step-curve
            # path, where purge_frac always stays 0.
            model_here = 'linear' if purge_frac > 0.2 else curve_model
            curve = self._fit_curve_model(I_k, L_k, model_here)
            if curve is None:
                # Not enough valid steps at this column for the plate's
                # chosen model (cubic/pchip need more data points),
                # fall back to 'linear' here, which only needs 2 points.
                curve = self._fit_curve_model(I_k, L_k, 'linear')
            _curve_cache[col] = curve
            return curve

        # Plate-wide clamp bounds, one DLOGI step beyond the full
        # physical range of the wedge, see _eval_curve_model's note on
        # why a margin proportional to just one curve's own span isn't
        # safe near the saturating "shoulder" of the curve.
        if self._logI_by_step is not None:
            _clip_bounds = (float(self._logI_by_step.min()) - self.DLOGI,
                             float(self._logI_by_step.max()) + self.DLOGI)
        else:
            _clip_bounds = None

        def _eval_curve(curve, raw_val):
            return self._eval_curve_model(curve, raw_val, clip_bounds=_clip_bounds)

        # When per-step wavelength fits (step curves) are available, the
        # curve for a star pixel must be built at THAT PIXEL'S OWN
        # wavelength (wl below), not at self.wavelengths[col] after col
        # has been reassigned by the healthy/covering-column search
        # above. That search picks a column purely by RAW INTENSITY
        # RANGE coverage (a column whose measured [min, max] contains
        # raw_val_i), a leftover of the older per-column-pooling
        # design, where "some plausible nearby column" was good enough.
        # Here it could silently swap in a column at a very different
        # wavelength, and _reconstruct_curve_points would then read the
        # per-step fits off at that wrong wavelength. The per-step fits
        # are already built from every column on the plate, so they
        # don't need a "healthier neighbor" substitute the way a single
        # pooled column used to, we can read them directly at the
        # pixel's real wavelength instead.
        _wl_curve_cache = {}

        def _get_curve_at_wavelength(wl):
            key = round(float(wl), 1)
            if key in _wl_curve_cache:
                return _wl_curve_cache[key]
            I_k, L_k = self._reconstruct_curve_points(wl)
            curve = None
            if len(I_k) >= 2:
                curve = self._fit_curve_model(I_k, L_k, curve_model)
                if curve is None:
                    curve = self._fit_curve_model(I_k, L_k, 'linear')
            _wl_curve_cache[key] = curve
            return curve

        for i, wl in enumerate(wavelengths):
            raw_val_i = float(flux_1d[i])

            if _have_step_curves:
                curve = _get_curve_at_wavelength(wl)
            else:
                # Nearest ETA column in wavelength
                if self.wavelengths is not None and len(self.wavelengths) == n_cols:
                    col = int(np.argmin(np.abs(self.wavelengths - wl)))
                else:
                    col = min(i, n_cols - 1)
                if not healthy[col] or not (min_I_per_col[col] <= raw_val_i <= max_I_per_col[col]):
                    col = _find_covering_col(col, raw_val_i)
                curve = _get_curve(col)

            if curve is None:
                flux_corr[i] = np.nan
                reliable[i]  = False
                continue

            I_k_curve = curve[2]
            # A NaN raw_val_i would make both range comparisons below
            # come out False, so reliable[i] must not be left True just
            # because neither one triggered, flux_corr[i] becomes NaN
            # and later gets silently overwritten by interpolation,
            # which would then misrepresent an interpolated pixel as if
            # it had been directly measured. So we explicitly require
            # the value to be finite first.
            if not np.isfinite(raw_val_i) or raw_val_i < I_k_curve[0] or raw_val_i > I_k_curve[-1]:
                reliable[i] = False

            # _eval_curve returns a position on the log(H) (exposure)
            # axis, not a flux value directly, that's the natural axis
            # of a density-to-intensity curve, built here as a
            # normalized value from 0 (darkest step) to 1 (brightest).
            # The physical flux (H, the amount of light actually
            # received) can never be negative, even though log(H) can be
            # (far down near the foot of the curve), so returning
            # log(H) as-is would give a "flux" that can go negative,
            # which makes no physical sense. So we raise 10 to that
            # power to get back to a normal linear scale before
            # returning it. The base (10) is an arbitrary choice, the
            # 0-1 scale doesn't correspond to a known real optical
            # density value for this particular ETA plate, but it only
            # stretches the axis, it doesn't change the sign or the
            # relative shape of the spectrum.
            flux_corr[i] = 10.0 ** _eval_curve(curve, raw_val_i)

        # Fill in pixels without a usable curve (rare, happens for a
        # column with fewer than 2 valid steps) by interpolation instead
        # of leaving the raw value, whose scale (a raw scanner count)
        # has nothing to do with the calibrated flux of neighboring
        # pixels.
        nan_mask = np.isnan(flux_corr)
        if nan_mask.any() and (~nan_mask).sum() >= 2:
            idx = np.arange(len(flux_corr))
            flux_corr[nan_mask] = np.interp(idx[nan_mask], idx[~nan_mask], flux_corr[~nan_mask])

        # Light smoothing to soften the small "staircase" jumps left over
        # from the discrete calibration steps
        sigma_sm = max(2, int(round(len(flux_corr) / (wavelengths[-1] - wavelengths[0] + 1))))
        flux_corr = gaussian_filter1d(flux_corr, sigma=sigma_sm)

        return flux_corr, reliable

    ########## Diagnostic: steps and fitted H&D curve ##########

    def plot_curves(self, columns=None, n_cols_show=1, staircase=False, save_path=None):
        """
        Plots the measured steps of the ETA staircase and the fitted
        density-to-intensity curve (the "H&D curve"), for a few
        representative columns across the whole calibrated range.

        When self._step_curves is available (built with Jacques'
        method): this reproduces exactly what apply() does when
        actually calibrating a spectrum, calling
        _reconstruct_curve_points(wl) at each shown column's real
        wavelength, i.e. plotting points read off the per-step
        wavelength fits, not pooled from raw neighboring columns. Falls
        back to the older +/-20 column pooling (and the older
        rank-based [0,1] axis) for calibration files saved before that
        change was made.

        staircase=False (default): shows the smoothed curve (a PCHIP
        spline, or whatever function family build() picked), the same
        one actually used by apply() to convert intensity into log(I).
        staircase=True: shows the same points, but drawn as an actual
        stepped staircase shape (flat horizontal segments connected by
        vertical jumps) instead of a smooth curve, this shows the raw
        point-to-point relationship without assuming any particular
        shape in between the measured steps.
        """
        if not self._built:
            raise RuntimeError('Call build() or from_file() before plot_curves().')
        import matplotlib.pyplot as plt

        I_all = self.stairs[:, :, 0]
        n_steps, n_cols = I_all.shape
        valid_all = np.isfinite(I_all) & (I_all > 0)

        use_step_curves = self._step_curves is not None and self._logI_by_step is not None
        if use_step_curves:
            log_H_by_step = self._logI_by_step
            clip_bounds = (float(log_H_by_step.min()) - self.DLOGI,
                           float(log_H_by_step.max()) + self.DLOGI)
            y_label = f'log(I)  (physical step, delta={self.DLOGI})'
            y_lim   = (clip_bounds[0] - 0.2, clip_bounds[1] + 0.2)
        else:
            step_typical  = np.nanmedian(np.where(valid_all, I_all, np.nan), axis=1)
            step_order    = np.argsort(step_typical)
            log_H_by_step = np.empty(n_steps)
            log_H_by_step[step_order] = np.linspace(0, 1, n_steps)
            clip_bounds = None
            y_label = 'normalized log(H)\n(0=darkest step, 1=brightest)'
            y_lim   = (-0.3, 1.3)

        halfwin = 20

        def _pooled_curve(col):
            lo, hi = max(0, col - halfwin), min(n_cols, col + halfwin + 1)
            block  = I_all[:, lo:hi]
            masked = np.where(block > 0, block, np.nan)
            all_nan_rows = np.all(np.isnan(masked), axis=1)
            step_int = np.full(n_steps, np.nan)
            with np.errstate(invalid='ignore'):
                step_int[~all_nan_rows] = np.nanmedian(masked[~all_nan_rows], axis=1)
            valid    = np.isfinite(step_int) & (step_int > 0)
            I_s, L_s = step_int[valid], log_H_by_step[valid]
            idx = np.argsort(I_s)
            I_sorted, L_sorted = I_s[idx], L_s[idx]
            keep, run_max = np.ones(len(I_sorted), dtype=bool), -np.inf
            for k in range(len(L_sorted)):
                if L_sorted[k] < run_max - 0.02:
                    keep[k] = False
                else:
                    run_max = max(run_max, L_sorted[k])
            I_k, L_k = I_sorted[keep], L_sorted[keep]
            I_k, uniq = np.unique(I_k, return_index=True)
            purge_frac = 1.0 - (keep.sum() / len(I_sorted)) if len(I_sorted) else 0.0
            return I_k, L_k[uniq], purge_frac

        def _points_for_column(col):
            """Points used to build/show the curve at this column: the
            per-step-vs-wavelength reconstruction (Jacques' method) when
            available, otherwise the older +/-20 neighboring-column
            pooling."""
            if use_step_curves and self.wavelengths is not None:
                I_k, L_k = self._reconstruct_curve_points(self.wavelengths[col])
                return I_k, L_k, 0.0
            return _pooled_curve(col)

        def _raw_points(col):
            si = I_all[:, col]
            valid = np.isfinite(si) & (si > 0)
            return si[valid], log_H_by_step[valid]

        if columns is None:
            margin  = min(500, n_cols // 4)
            columns = np.linspace(margin, n_cols - 1 - margin, n_cols_show).astype(int)
            columns = np.clip(columns, 0, n_cols - 1)

        fig, axes = plt.subplots(1, len(columns), figsize=(4.2 * len(columns), 5), sharey=True)
        if len(columns) == 1:
            axes = [axes]
        for ax, col in zip(axes, columns):
            I_raw, L_raw = _raw_points(col)
            ax.scatter(I_raw, L_raw, color='gray', s=22, alpha=0.55,
                       label='raw steps (single column)')
            I_k, L_k, purge_frac = _points_for_column(col)
            pts_label = ('per-step wavelength fits (Jacques\' method)' if use_step_curves
                         else f'smoothed steps (+/-{halfwin} col window)')
            ax.scatter(I_k, L_k, color='darkorange', s=32, zorder=3, label=pts_label)
            if staircase:
                if len(I_k) >= 2:
                    # Draws an actual staircase shape: flat at L_k[i]
                    # until halfway to the next point, then a vertical
                    # jump, this doesn't assume any particular shape
                    # between two measured steps.
                    mids  = (I_k[:-1] + I_k[1:]) / 2.0
                    edges = np.concatenate([[I_k[0] - (mids[0] - I_k[0]) if len(mids) else I_k[0]],
                                             mids,
                                             [I_k[-1] + (I_k[-1] - mids[-1]) if len(mids) else I_k[-1]]])
                    for i in range(len(I_k)):
                        ax.hlines(L_k[i], edges[i], edges[i + 1], color='steelblue', lw=2.5, zorder=2)
                        if i < len(I_k) - 1:
                            ax.vlines(edges[i + 1], L_k[i], L_k[i + 1], color='steelblue',
                                      lw=1.3, ls=':', zorder=1)
                    ax.hlines(L_k[0],  edges[0] - (edges[1]-edges[0])*0.15, edges[0],
                              color='steelblue', lw=1.3, ls='--')
                    ax.hlines(L_k[-1], edges[-1], edges[-1] + (edges[-1]-edges[-2])*0.15,
                              color='steelblue', lw=1.3, ls='--',
                              label=f'measured staircase ({len(I_k)} steps)')
            else:
                model = 'linear' if purge_frac > 0.2 else (self.curve_model or 'linear')
                curve = self._fit_curve_model(I_k, L_k, model) or self._fit_curve_model(I_k, L_k, 'linear')
                if curve is not None:
                    span = I_k[-1] - I_k[0]
                    xx = np.linspace(I_k[0] - 0.12 * span, I_k[-1] + 0.12 * span, 300)
                    yy = [self._eval_curve_model(curve, x, clip_bounds=clip_bounds) for x in xx]
                    label = f'{curve[0]} fitted'
                    label += ' (line fallback: degraded steps)' if purge_frac > 0.2 else ' (chosen for this plate)'
                    ax.plot(xx, yy, color='steelblue', lw=2.0, label=label)
            wl_txt = f'  (wl={self.wavelengths[col]:.0f} A)' if self.wavelengths is not None else ''
            ax.set_title(f'col={col}{wl_txt}', fontsize=11)
            ax.set_xlabel('Measured intensity (ETA step)')
            ax.set_ylim(*y_lim)
            ax.axhline(0, color='0.85', lw=0.8)
            if not use_step_curves:
                ax.axhline(1, color='0.85', lw=0.8)
        axes[0].set_ylabel(y_label)
        axes[0].legend(fontsize=8, loc='lower right')
        method_txt = 'per-step wavelength fits' if use_step_curves else 'per-column pooling'
        fig.suptitle(f'ETA staircase: measured steps and characteristic (H&D) curve fitted per column '
                     f'({method_txt})', fontweight='bold')
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=130)
            plt.close(fig)
            print(f'Steps/curve plot saved: {save_path}')
        else:
            plt.show()

    def plot_step_curves(self, show_steps=None, n_show=6, bin_width_A=None, save_path=None):
        """
        "Jacques' page-3" diagnostic plot (named after the reference
        document that describes this method): (density minus D0, the
        background/fog level subtracted earlier) vs WAVELENGTH, one
        curve per fixed log(I) step, this plots the per-step
        wavelength fits themselves (self._step_curves) directly, not
        their reconstruction at a single column. This is what shows (or
        fails to show) that the calibration is continuous across the
        plate; plot_curves shows the same fits sliced the other way (at
        one fixed wavelength, across the different steps).

        Requires self._step_curves to be set (i.e. from build()); raises
        an error if the calibration was loaded from a file saved before
        that field existed.
        """
        if not self._built:
            raise RuntimeError('Call build() or from_file() before plot_step_curves().')
        if self._step_curves is None or self._logI_by_step is None:
            raise RuntimeError('No per-step wavelength fits on this calibration, '
                                'rebuild with the current build() to get them.')
        import matplotlib.pyplot as plt

        bin_width_A = bin_width_A or self.STEP_CURVE_BIN_A
        n_steps = len(self._step_curves)
        if show_steps is None:
            show_steps = np.linspace(1, n_steps - 2, min(n_show, n_steps)).astype(int)
            show_steps = np.unique(show_steps)

        wl = self.wavelengths
        wl_lo, wl_hi = float(np.nanmin(wl)), float(np.nanmax(wl))
        xx = np.linspace(wl_lo, wl_hi, 400)

        fig, ax = plt.subplots(figsize=(11, 6.5))
        cmap = plt.cm.viridis(np.linspace(0, 1, len(show_steps)))
        I_all = self.stairs[:, :, 0]
        n_bins    = max(1, int(round((wl_hi - wl_lo) / bin_width_A)))
        bin_edges = np.linspace(wl_lo, wl_hi, n_bins + 1)
        bin_idx   = np.clip(np.digitize(wl, bin_edges) - 1, 0, n_bins - 1)
        bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])

        for c, step_i in zip(cmap, show_steps):
            sc = self._step_curves[step_i]
            if sc is None:
                continue
            vals  = I_all[step_i]
            valid = np.isfinite(vals)
            binned = np.full(n_bins, np.nan)
            for b in range(n_bins):
                sel = valid & (bin_idx == b)
                if sel.sum() >= 3:
                    binned[b] = np.median(vals[sel])
            good = np.isfinite(binned)
            ax.scatter(bin_centers[good], binned[good], color=c, s=6, alpha=0.4)
            yy = [self._eval_wavelength_curve(sc, x) for x in xx]
            ax.plot(xx, yy, color=c, lw=2.0, label=f'log(I)={self._logI_by_step[step_i]:.1f}')

        ax.axhline(0, color='0.85', lw=0.8)
        ax.set_xlabel('Wavelength (A)')
        ax.set_ylabel('D - D0')
        ax.set_title("ETA staircase: D-D0 vs wavelength per log(I) step (Jacques' method)\n"
                     '(dots=binned raw data, lines=PCHIP fit, one fit per step)', fontweight='bold')
        ax.legend(fontsize=9, title='step level')
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=130)
            plt.close(fig)
            print(f'Step/wavelength curves plot saved: {save_path}')
        else:
            plt.show()

    @staticmethod
    def _window_stats(profile, lo, hi):
        """Computes the sigma-clipped median (robust average that
        ignores outliers) of profile[lo:hi], along with the standard
        error of that median (standard deviation divided by the square
        root of the sample count), this measures how precisely THIS
        window's own level is known, not the raw pixel-to-pixel scatter
        (which also includes any real slope inside the window, not just
        noise)."""
        from astropy.stats import sigma_clipped_stats
        lo, hi = max(0, int(lo)), min(len(profile), int(hi))
        w = profile[lo:hi]
        w = w[np.isfinite(w)]
        if len(w) < 5:
            return None, None
        _, med, std = sigma_clipped_stats(w, sigma=3.0, maxiters=5)
        # We floor the AGGREGATED (combined) level at 0, since physical
        # intensity can't be negative, not the raw pixels that went
        # into it. See build()'s comment on why clipping the individual
        # pixels first would bias this statistic.
        return max(float(med), 0.0), float(std) / np.sqrt(len(w))

    @staticmethod
    def _pava_non_increasing(values, weights):
        """
        Pool-Adjacent-Violators Algorithm (PAVA): the standard algorithm
        for finding the best weighted fit to `values` under the
        constraint that the result must be non-increasing (each value
        must be less than or equal to the one before it). Returns
        (pooled_values, groups), where groups[k] is the list of original
        indices that got merged (pooled) together into pooled_values[k].

        This replaces a simpler "merge if the gap between neighbors is
        small" rule, that rule could merge a run of steps into a group
        whose AVERAGE ends up higher than the previous group's average,
        because each step was only ever compared to its immediate
        neighbor, never to the overall running trend. Physically, the
        wedge is known to be monotonic (each step further into it is
        darker, never brighter, the whole density-to-intensity method
        depends on this being true), so PAVA both merges steps that
        can't be reliably told apart AND guarantees the final result
        can't violate that rule, in a single pass instead of two
        potentially disagreeing ones.
        """
        blocks = []  # each: [weighted_sum, weight_sum, [indices]]
        for i, (v, w) in enumerate(zip(values, weights)):
            blocks.append([v * w, w, [i]])
            while len(blocks) > 1 and (blocks[-2][0] / blocks[-2][1]) < (blocks[-1][0] / blocks[-1][1]):
                b2 = blocks.pop()
                b1 = blocks.pop()
                blocks.append([b1[0] + b2[0], b1[1] + b2[1], b1[2] + b2[2]])
        pooled_values = [sv / sw for sv, sw, _ in blocks]
        groups = [idxs for _, _, idxs in blocks]
        return pooled_values, groups

    @classmethod
    def _staircase_display_segments(cls, profile, pos_s, val_s, d0_val=0.0):
        """
        Turns the raw sampled steps (pos_s, val_s) into the (lo, hi,
        value) segments that plot_staircase actually draws on screen:

        - The background before the first step and after the last
          sampled step is read directly off the raw (gray) profile at
          its own robust level, instead of stretching the height of the
          first/last step into a zone that was never really part of
          that step.
        - Adjacent steps that can't be reliably told apart, OR that
          would break the wedge's known monotonic (non-increasing)
          order, get pooled into one wider plateau using a weighted
          "isotonic regression" (a fit forced to be non-increasing,
          see _pava_non_increasing) instead of being drawn as separate
          steps.

        d0_val: this column's own background/fog level D0 (in raw
        units, the same value build() subtracts into self.stairs, see
        self._d0_per_col). `profile` here has only had the bias
        subtracted, NOT D0, while pos_s/val_s (read from self.stairs)
        already have, so pre_val/post_val must subtract D0 too, or the
        background segments would be plotted in the wrong units: a
        column with a large D0 (as happens at the plate's edges, where
        vignetting, a gradual darkening toward the edge, occurs)
        would otherwise show the post-decline background jumping back up
        to the raw D0 level instead of continuing the real near-zero
        (density minus D0) plateau that every other step is drawn at.
        """
        if len(pos_s) == 0:
            return []
        step_width_px = np.median(np.diff(pos_s)) if len(pos_s) > 1 else 97.0

        sems = np.array([
            (cls._window_stats(profile, p - step_width_px / 2, p + step_width_px / 2)[1] or 0.0)
            for p in pos_s
        ])
        # Inverse-variance weights (i.e. weight by how precise each
        # measurement is) for the pooling, a step measured from more
        # or cleaner pixels (a smaller standard error, SEM) should pull
        # a pooled group's combined value toward it more strongly than a
        # noisier one. We floor the SEM so a value very close to zero
        # can't produce an infinitely large weight.
        weights = 1.0 / np.maximum(sems, 1e-6) ** 2

        pooled_vals, groups = cls._pava_non_increasing(val_s, weights)
        merged_pos = np.array([pos_s[g].mean() for g in groups])
        merged_val = np.array(pooled_vals)

        pre_end    = max(0, pos_s[0] - step_width_px / 2)
        post_start = min(len(profile), pos_s[-1] + step_width_px / 2)
        pre_val,  _ = cls._window_stats(profile, 0, pre_end)
        post_val, _ = cls._window_stats(profile, post_start, len(profile))
        if pre_val is not None:
            pre_val -= d0_val
        if post_val is not None:
            post_val -= d0_val

        edges = np.concatenate([
            [pre_end if pre_val is not None else 0],
            (merged_pos[:-1] + merged_pos[1:]) / 2,
            [post_start if post_val is not None else len(profile)],
        ])
        segments = []
        if pre_val is not None:
            segments.append((0, pre_end, pre_val))
        for i in range(len(merged_pos)):
            segments.append((edges[i], edges[i + 1], merged_val[i]))
        if post_val is not None:
            segments.append((post_start, len(profile), post_val))
        return segments

    def plot_staircase(self, eta_filename=None, columns=None, n_cols_show=6,
                       expected_peaks=90, save_path=None):
        """
        Draws a diagnostic plot of one or more columns of the ETA
        step-wedge (the staircase-shaped reference strip used for
        intensity calibration, see the module docstring at the top of
        this file). For each chosen column, it plots the raw brightness
        profile (background level already subtracted) alongside the
        step values this class actually measured for that column
        (stored in self.stairs, the array of measured step heights),
        drawn as short horizontal segments so they visually line up
        with the flat parts of the staircase shape in the raw profile.
        This is a visual sanity check: are the measured segments really
        landing on the flat, constant-brightness parts of each step, or
        somewhere in between two steps (which would mean a bad
        measurement)?

        n_cols_show defaults to 6, not 1: build() doesn't sample a fixed
        number of steps on every column, it uses a fixed step WIDTH in
        pixels, so how many steps get sampled can vary from one column
        to another. Looking at only one column wouldn't show that
        column-to-column variation and could give a misleading picture.

        Requires the original ETA FITS file (FITS is the standard file
        format for astronomical images) to reconstruct the raw
        brightness profile. This file is normally remembered from when
        the calibration was built; if the calibration was instead
        reloaded from a saved file with from_file() (which does not
        store the original image data), pass the file's path explicitly
        via the eta_filename argument.
        """
        if not self._built:
            raise RuntimeError('Call build() or from_file() before plot_staircase().')
        fits_path = eta_filename or self.eta_filename
        if fits_path is None:
            raise ValueError("Original ETA FITS file required (eta_filename parameter) "
                              "to reconstruct the raw profile.")
        import matplotlib.pyplot as plt

        gp = GeometryProcess(str(fits_path))
        gp.load_data()
        _, _, _, border = gp.plate_clipping()
        gp.lamp_tilt_correction(border, verbose=False, expected_peaks=expected_peaks)
        _, spectrum      = gp.isolation_spectrum(border)
        _, calibrations  = gp.isolation_lamp_of_calibration(spectrum, border, expected_peaks)
        data = gp.get_data()

        zone  = self._wedge_zone_from_border(border)
        y_top, y_bot = zone['y_top'], zone['y_bot']
        x_min, x_max = zone['x_min'], zone['x_max']

        bias_top = np.median(
            data[max(0, calibrations['top']['y']['min'] - 200) : calibrations['top']['y']['min'],
                 x_min : x_max],
            axis=0
        )
        bias_down = np.median(
            data[calibrations['down']['y']['max'] : calibrations['down']['y']['max'] + 200,
                 x_min : x_max],
            axis=0
        )
        mean_bias = sp_convolve(
            np.min([bias_top, bias_down], axis=0), np.ones(50) / 50, 'same'
        )
        data[:, x_min : x_max] -= mean_bias

        data = self._mask_label_regions(data, y_top, y_bot, x_min, x_max, verbose=False)
        gp.set_data(data)

        # No pixel-level floor at 0 here, see build()'s comment at the
        # equivalent point: flooring individual pixels would bias every
        # combined statistic (including _staircase_display_segments'
        # background zones) upward, by cutting off genuinely negative
        # grain noise before it gets averaged.

        n_cols = self.stairs.shape[1]
        if columns is None:
            margin  = min(500, n_cols // 4)
            columns = np.linspace(margin, n_cols - 1 - margin, n_cols_show).astype(int)
            columns = np.clip(columns, 0, n_cols - 1)

            # A default candidate column that happens to land inside a
            # masked label region (see _mask_label_regions) wouldn't show
            # anything useful on its own, so instead we swap it for
            # columns a bit further out on each side of the masked span,
            # so the default preview shows a "before/after" view of the
            # defect rather than sitting right in the middle of it.
            #
            # We deliberately do NOT try to chase "D0 back down near the
            # plate's median value" here: D0 can legitimately stay
            # elevated for many columns around a label, because of real
            # vignetting (gradual edge darkening) or fog rather than
            # lingering label contamination, so "D0 close to the global
            # median" isn't a reliable stand-in for "this column is
            # clean".
            # PADDING here is just for a clearer before/after view, not a
            # correctness fix, the immediate boundary columns already
            # have valid, complete data. It's proportional to the wedge
            # width (1%), not a fixed pixel count, so it scales with
            # whatever plate this happens to be.
            PADDING = max(50, int(0.01 * n_cols))

            def _in_label_gap(c):
                return not np.isfinite(data[y_top:y_bot, x_min + c]).all()
            fixed_columns = []
            for c in columns:
                if not _in_label_gap(c):
                    fixed_columns.append(c)
                    continue
                lo = hi = c
                while lo > 0 and _in_label_gap(lo):
                    lo -= 1
                while hi < n_cols - 1 and _in_label_gap(hi):
                    hi += 1
                fixed_columns.extend([max(0, lo - PADDING), min(n_cols - 1, hi + PADDING)])
            columns = np.unique(fixed_columns)

        fig, axes = plt.subplots(1, len(columns), figsize=(7 * len(columns), 6), sharey=True)
        if len(columns) == 1:
            axes = [axes]
        for ax, col in zip(axes, columns):
            profile   = data[y_top:y_bot, x_min + col].astype(np.float64)
            positions = self.stairs[:, col, 1]
            values    = self.stairs[:, col, 0]
            valid     = np.isfinite(positions) & np.isfinite(values)
            positions, values = positions[valid], values[valid]
            order    = np.argsort(positions)
            pos_s, val_s = positions[order], values[order]

            # This 0-floor is for DISPLAY only: the plotted LINE never
            # dips below zero (since a physical intensity reading can't
            # be negative), but every actual computed value (the
            # segments below, and the D0/step sampling done in build())
            # is still based on the true, unclipped profile, clipping
            # the data itself before computing statistics would bias the
            # median (a few unusually low pixels get pulled up to 0
            # instead of staying negative, which shifts the median
            # upward). This way the plot and the actual numbers don't
            # have to agree on something untrue.
            ax.plot(np.arange(len(profile)), np.clip(profile, 0, None), color='gray',
                    alpha=0.35, lw=0.6, label='raw profile (single column)')

            # The single D0 value (in raw units) that build() subtracted
            # for THIS column, self.stairs holds (density minus D0)
            # from that point on, so without marking it here, D0 would
            # otherwise be invisible: it's exactly where the orange
            # staircase's own zero level sits on the raw (gray) scale.
            d0_val = None
            if self._d0_per_col is not None and col < len(self._d0_per_col):
                d0_val = float(self._d0_per_col[col])
                ax.axhline(d0_val, color='black', lw=1.0, ls='--', alpha=0.7, zorder=1,
                           label=f'D0 used = {d0_val:.0f}')

            segments = self._staircase_display_segments(
                profile, pos_s, val_s, d0_val=(d0_val if d0_val is not None else 0.0)
            )
            if segments:
                for i, (lo, hi, val) in enumerate(segments):
                    ax.hlines(val, lo, hi, color='darkorange', lw=3, zorder=3)
                    if i < len(segments) - 1:
                        next_val = segments[i + 1][2]
                        ax.vlines(hi, val, next_val, color='darkorange',
                                  lw=1.5, ls=':', zorder=2)
                        # Intensity gap between this plateau and the next
                        # one, shows how big a jump the data actually
                        # has at each transition (this is exactly the
                        # quantity the merge step upstream is deciding is
                        # real or not).
                        delta = next_val - val
                        ax.annotate(f'{delta:+.0f}', xy=(hi, (val + next_val) / 2),
                                    xytext=(4, 0), textcoords='offset points',
                                    fontsize=6.5, color='saddlebrown', va='center', zorder=5)
                seg_vals = np.array([s[2] for s in segments])
                seg_mid  = np.array([(s[0] + s[1]) / 2 for s in segments])
                ax.scatter(seg_mid, seg_vals, color='red', s=25, zorder=4,
                           label=f'{len(segments)} steps shown ({len(pos_s)} sampled)')
            wl_txt = f'  (wl={self.wavelengths[col]:.0f} A)' if self.wavelengths is not None else ''
            d0_txt = f'  D0={d0_val:.0f}' if d0_val is not None else ''
            ax.set_title(f'col={col}{wl_txt}{d0_txt}', fontsize=11)
            ax.set_xlabel('row (from y_top)')
            ax.legend(fontsize=8)
        axes[0].set_ylabel('intensity (bias subtracted)')
        fig.suptitle('ETA staircase: raw profile vs sampled steps', fontweight='bold')
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=130)
            plt.close(fig)
            print(f'Staircase plot saved: {save_path}')
        else:
            plt.show()

    ########## Persistence ##########

    def save(self, output_path):
        """
        Saves the calibration to a "shelve" file (Python's built-in
        format for persisting a dictionary-like object to disk; format
        compatible with the old ETA.py).
        """
        if not self._built:
            raise RuntimeError('Nothing to save, call build() first.')
        output_path = str(pathlib.Path(output_path))
        with shelve.open(output_path) as db:
            db['data']         = self.stairs
            db['wavelength']   = self.wavelengths
            db['curve_model']  = self.curve_model
            db['logI_by_step'] = self._logI_by_step
            db['step_curves']  = self._step_curves
            db['d0_per_col']   = self._d0_per_col
        print(f'ETA calibration saved: {output_path}')

    @classmethod
    def from_file(cls, input_path):
        """
        Loads a pre-computed calibration from a shelve file (see save()
        above). Returns an instance ready to call apply() on.
        """
        input_path = str(pathlib.Path(input_path))
        obj = cls()
        # flag='r' (read-only) so this never silently creates an empty
        # shelve file if the given path is wrong, the default 'c' mode
        # would do exactly that without warning.
        with shelve.open(input_path, flag='r') as db:
            if 'data' not in db or 'wavelength' not in db:
                raise ValueError(f'Incomplete calibration file: {input_path}')
            obj.stairs      = db['data']
            obj.wavelengths = db['wavelength']
            # 'curve_model' is absent from shelve files built before this
            # field was added: apply() then falls back to 'linear'.
            obj.curve_model = db.get('curve_model')
            # 'logI_by_step'/'step_curves' are absent from files saved
            # before the per-step wavelength fits (Jacques' method)
            # existed: in that case apply() falls back to the older
            # rank-based axis and the neighbor-pooled per-column fit.
            obj._logI_by_step = db.get('logI_by_step')
            obj._step_curves  = db.get('step_curves')
            # 'd0_per_col' is absent from files saved before this field
            # was added: plot_staircase() then just skips the D0
            # annotation.
            obj._d0_per_col   = db.get('d0_per_col')
        obj._built = True
        return obj
