
import warnings
import numpy as np
from scipy.signal import medfilt , find_peaks
from scipy.signal import convolve as sp_convolve
from scipy.signal import correlate as sp_correlate
from scipy.optimize import curve_fit
from Redesign.utils import utils
from Redesign.naroo_plate import naroo_plate
from scipy.ndimage import rotate




class GeometryProcess(utils, naroo_plate):
    def __init__( self, filename, calibrations=None ):
        naroo_plate.__init__(self, filename)
        self.calibrations = calibrations

    def plate_clipping(self):
        points = []
        data   = self.get_data()

        points += self.find_point( data[ : , 0 ] , 0 ) # x_min
        points += self.find_point(
            data[ : , data.shape[1] - 1 ],
            data.shape[1] - 1
        ) # x_max

        index_min = 0
        while data.shape[0] - 1 > index_min:
            index_min += 1
            if len( self.find_point(
                data[ index_min , : ],
                index_min            ,
                'y'                  ,
            ) ) == 3:
                break
        points.append(
            self.find_point(
                data[ index_min , : ],
                index_min            ,
                'y'                  ,
            )[1]
        ) # y_min

        index_max = data.shape[0] - 1
        while index_min < index_max:
            index_max -= 1
            if len( self.find_point(
                data[ index_max , : ],
                index_max            ,
                'y'                  ,
            ) ) == 3:
                break

        points.append(
            self.find_point(
                data[ index_max , : ],
                index_max            ,
                'y'                  ,
            )[1]
        )
        # Compression to speed up the process
        small_data = self.compress( data , 5 )
        points     = self.big_to_small( points , 5 )

        # size - 1
        points[ 1 ][ 1 ] -= 1
        points[ 3 ][ 0 ] -= 1

        # little shift to be inside the light
        points[ 2 ][ 1 ] += 3
        points[ 3 ][ 1 ] += 3

        # Fill to find the edges of the physical plate
        extremum = []
        for point in points:
            if point[0] < points[2][0]:
                point[0] = points[2][0]
            if point[1] < points[0][1]:
                point[1] = points[0][1]
            taken_points = self.small_to_big(
                np.array( [
                    points[2][0],
                    points[0][1],
                ] ) + self.fill(
                    small_data[
                        points[2][0] : points[3][0] + 1,
                        points[0][1] : points[1][1] + 1,
                    ]   ,
                    [
                        point[0] - points[2][0],
                        point[1] - points[0][1],
                    ]   ,
                    1000,
                ),
                5,
            )
            extremum.append( [
                np.min( taken_points[ : , 1 ] ),
                np.max( taken_points[ : , 1 ] ),
                np.min( taken_points[ : , 0 ] ),
                np.max( taken_points[ : , 0 ] ),
            ] )
        # Deduce the "bounding box" of the physical plate
        border = {
            'x': {
                'min': points[0][1] + extremum[0][1] + 1,
                'max': points[0][1] + extremum[1][0]    ,
            },
            'y': {
                'min': points[2][0] + extremum[2][3] + 1,
                'max': points[2][0] + extremum[3][2]    ,
            },
        }
        return points,taken_points, extremum, border
    def gaussien_rectification(self, border, verbose=False, max_plausible_deg=5.0):
        """Detects the spectrum's tilt via a Gaussian fit and corrects the rotation."""
        data = self.get_data()

        # Hide the iron (Fe) calibration lamp bands before fitting. A
        # "Gaussian fit" here means fitting a bell-curve shape to the
        # brightness profile to find its center. Without hiding the lamp
        # bands, the fit can lock onto a lamp line (narrow and bright)
        # instead of the star's light profile (wide and faint) on
        # columns where the lamp line happens to fit the bell curve
        # better, which would bias the measured angle. If we fail to
        # isolate the lamps, we just fall back to using the full plate
        # height (the old behavior), and this fallback still needs to
        # work even when lamp_tilt_correction already failed to isolate
        # the lamps for some other reason.
        y_full = np.arange(border['y']['min'], border['y']['max'], 1)
        y_mask = np.ones(len(y_full), dtype=bool)
        spectrum_y = None
        try:
            _, spectrum     = self.isolation_spectrum(border)
            _, calibrations = self.isolation_lamp_of_calibration(spectrum, border)
            spectrum_y = spectrum['y']
            for band in (calibrations['top'], calibrations['down']):
                lo = max(border['y']['min'], band['y']['min']) - border['y']['min']
                hi = min(border['y']['max'], band['y']['max']) - border['y']['min']
                if hi > lo:
                    y_mask[lo:hi] = False
        except Exception:
            pass

        gauss = lambda x, sigma, mu, a, b: a * (
            1 / (sigma * np.sqrt(2 * np.pi))
        ) * np.exp(-(x - mu) ** 2 / (2 * sigma ** 2)) + b

        # Starting guess for curve_fit (the fitting function needs a
        # rough starting point for the bell curve's center "mu0" and
        # width "sigma0", then refines it). BUG FIX: the old guess
        # (sigma0=1, mu0=center of the WHOLE PLATE) made the fit fail
        # silently on every column. On GB1303, sigma0=1 makes the
        # Gaussian curve change value only inside a ~5px window around
        # mu0 (everywhere else, the curve is so close to zero that it
        # rounds to exact float zero), so the fitting process had no
        # way to move sigma/mu away from their starting guess across
        # all 1000 tested columns, and the angle always came out 0.0,
        # no matter what the real tilt was. We now reuse the spectral
        # window we already found above for lamp masking (spectrum_y),
        # which puts mu0 near the actual star center and sigma0 near
        # its real width (~25-30px). If isolation failed above, we
        # fall back to using the full border instead.
        if spectrum_y is not None:
            mu0    = (spectrum_y['min'] + spectrum_y['max']) / 2
            sigma0 = max(1.0, (spectrum_y['max'] - spectrum_y['min']) / 4)
        else:
            mu0    = (border['y']['min'] + border['y']['max']) / 2
            sigma0 = max(1.0, (border['y']['max'] - border['y']['min']) / 20)
        a0  = np.mean(data[border['y']['min']:border['y']['max'],
                           border['x']['min']:border['x']['max']])
        guess_params = [sigma0, mu0, a0, a0]

        x_fit = y_full[y_mask]

        # We group neighboring columns into blocks and average them
        # together (this is the "dispersion axis", i.e. the direction
        # along which wavelength changes) before fitting. We do NOT use
        # utils.compress for this, because compress just throws away
        # data (keeps 1 column out of every 2) and doesn't actually
        # improve the signal-to-noise ratio, i.e. how much the real
        # signal stands out above random noise (we checked: the
        # per-pixel noise is the same before/after that kind of
        # thinning). Actually averaging block_width columns together
        # improves the signal-to-noise ratio of the spatial profile by
        # roughly sqrt(block_width) before curve_fit searches for the
        # Gaussian's center, and it also means we only need to run
        # fewer, cheaper fits.
        #
        # The block width is derived from a target number of blocks
        # (1000, same as the old per-column sampling) rather than a
        # fixed pixel size: NAROO plates we've seen range from ~2300 to
        # ~37800 px wide, so a fixed width would give wildly different
        # numbers of data points for the final straight-line fit (and
        # its outlier-rejection step, which throws out points that are
        # more than 3 standard deviations off the fitted line) depending
        # on the plate. This cleanly falls back to the old behavior
        # (block = 1 column) if the plate is narrower than the target
        # block count.
        number       = 1000
        total_width  = border['x']['max'] - border['x']['min']
        block_width  = max(1, total_width // number)
        n_blocks     = max(1, total_width // block_width)
        usable_width = n_blocks * block_width

        band = data[
            border['y']['min']:border['y']['max'],
            border['x']['min']:border['x']['min'] + usable_width,
        ][y_mask, :]
        blocks  = band.reshape(band.shape[0], n_blocks, block_width).mean(axis=2)
        block_x = border['x']['min'] + (np.arange(n_blocks) + 0.5) * block_width

        position_peaks = np.zeros(n_blocks)

        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            for i in range(n_blocks):
                try:
                    position_peaks[i] = curve_fit(gauss, x_fit, blocks[:, i], guess_params)[0][1]
                except Exception:
                    position_peaks[i] = 0

        valid_mask  = position_peaks != 0
        valid_peaks = position_peaks[valid_mask]
        valid_cols  = block_x[valid_mask]   # real positions (block centers) in pixels

        if len(valid_peaks) < 10:
            return data, 0.0

        valid_peaks = medfilt(valid_peaks, 11)

        # Outlier rejection for robustness: throw out points whose
        # distance from the fitted line is more than 3 standard
        # deviations ("3-sigma"), then fit again on what's left.
        p_init    = np.polyfit(valid_cols, valid_peaks, 1)
        residuals = valid_peaks - np.polyval(p_init, valid_cols)
        sigma_r   = np.std(residuals)
        if sigma_r > 0:
            keep = np.abs(residuals) < 3.0 * sigma_r
            if keep.sum() >= 10:
                valid_cols  = valid_cols[keep]
                valid_peaks = valid_peaks[keep]

        polyval = np.polyfit(valid_cols, valid_peaks, 1)
        angle   = np.arctan(polyval[0])

        # KNOWN LIMITATION, still open: even with the starting-guess fix
        # above, this angle measurement stays noisy. On GB1303, an
        # independent fit on each block can lock onto some unidentified
        # secondary feature instead of the real one (about 27% of
        # blocks pick the wrong feature), and the final angle shifts
        # quite a bit depending on which robustness settings we try
        # (value bounds, tracking blocks in sequence, etc). Separately,
        # the iron (Fe) lamp signal (which we trust more) shows that the
        # plate actually has a real curvature that changes with vertical
        # position, the local tilt angle drifts continuously from
        # about 0.23 deg near the top to about 0.13 deg near the bottom.
        # This breaks the assumption, used both here and in
        # lamp_tilt_correction, that the whole plate can be corrected
        # with one single rigid rotation. We didn't redesign this
        # fallback this session (that's out of scope here, see the
        # curvature plan); it's still just a last resort for when
        # lamp_tilt_correction fails, limitations and all.
        # Redesign/diag_tilt_curvature.py has the dedicated tool for
        # measuring this curvature (it's for understanding the problem
        # only, it doesn't change how this pipeline behaves).

        # Sanity check on the angle (same idea and threshold as
        # measure_local_tilt's max_plausible_deg): this fallback only
        # runs when lamp_tilt_correction has already failed, and the
        # per-block Gaussian fit is known to occasionally lock onto the
        # wrong feature (see KNOWN LIMITATION above, about 27% of
        # blocks on GB1303). Real plate tilts measured elsewhere in this
        # pipeline are well under one degree; a fit that comes out at,
        # say, -31 degrees isn't a real physical tilt, it's a bad fit,
        # and rotating the image by that much corrupts the geometry
        # badly enough to break lamp-band detection further down the
        # pipeline entirely (this happened on plate W02545/ETA24: it
        # produced the error "ETA zone too small" right after a -31.45
        # degree "correction"). So we skip the rotation rather than
        # apply a fit result we don't trust.
        if abs(np.degrees(angle)) > max_plausible_deg:
            if verbose:
                print(f'  Gaussian tilt fit implausible ({np.degrees(angle):+.4f} deg '
                      f'> {max_plausible_deg} deg), skipping rotation, using angle=0.0')
            return data, 0.0

        try:
            data_f32 = data if data.dtype == np.float32 else data.astype(np.float32)
            # We rotate the image using order=1 (simple straight-line
            # interpolation between neighboring pixels, "bilinear")
            # instead of order=3 (a smoother curve-fitting interpolation,
            # "cubic spline"), even though the cubic option should
            # normally preserve brightness values more accurately. On
            # plate ETA-6.0, using order=3 creates unwanted negative dips
            # in brightness (values as low as -1100, even after clipping
            # the result to the original data's min/max range). Those
            # dips break lamp-band detection further down the pipeline
            # (in isolation_lamp_of_calibration) badly enough that the
            # top and bottom lamp bands get merged into a zero-size ETA
            # zone. This is worth revisiting, but only together with a
            # fix to the band-detection step, not by itself.
            rotated  = rotate(data_f32, angle * (180 / np.pi), reshape=False, order=1)
            if data_f32 is not data:
                del data_f32
            self.set_data(rotated)
            return rotated, angle
        except MemoryError:
            print(f'  Warning: not enough RAM for the rotation, '
                  f'correction skipped (angle={np.degrees(angle):.4f} deg)')
            return data, 0.0

    def lamp_tilt_correction(self, border, verbose=False, expected_peaks=90):
        """
        Corrects the plate's tilt by matching the same iron (Fe)
        calibration line as seen on the top lamp and on the bottom
        lamp: the line connecting these two matching points is the line
        of constant wavelength that crosses the star's spectrum, and
        how far that line leans away from vertical gives the plate's
        real tilt angle. This is independent of anything specific to
        the star's own spectrum (which has no physical reason to shift
        relative to the lamps).

        The shift between the two lamps is measured using
        cross-correlation of their brightness profiles, a standard
        technique that slides one signal against the other and finds
        the offset where they line up best. This is equivalent to
        matching all the shared iron lines between the two lamps at
        once, which is more reliable than trying to match them one
        line at a time. Falls back to gaussien_rectification() if the
        lamps cannot be isolated or if the match is too weak to be
        trusted.
        """
        data = self.get_data()

        try:
            _, spectrum     = self.isolation_spectrum(border)
            _, calibrations = self.isolation_lamp_of_calibration(spectrum, border, expected_peaks)

            top  = calibrations['top']
            down = calibrations['down']

            x_min = max(top['x']['min'], down['x']['min'])
            x_max = min(top['x']['max'], down['x']['max'])
            if x_max - x_min < 100:
                raise ValueError('Insufficient x overlap between the two lamp bands.')

            top_profile  = np.mean(
                data[top['y']['min']:top['y']['max'], x_min:x_max], axis=0
            ).astype(np.float64)
            down_profile = np.mean(
                data[down['y']['min']:down['y']['max'], x_min:x_max], axis=0
            ).astype(np.float64)

            top_n  = top_profile  - top_profile.mean()
            down_n = down_profile - down_profile.mean()

            n         = len(top_n)
            max_lag   = min(300, n // 4)
            xcorr     = sp_correlate(top_n, down_n, mode='full', method='fft')
            center    = n - 1
            xcorr_win = xcorr[center - max_lag: center + max_lag + 1]
            lag_px    = int(np.argmax(xcorr_win)) - max_lag

            # Confidence score: the best-matching offset (the "peak")
            # must clearly stand out above the random noise level in
            # the rest of the search window, otherwise we don't trust
            # the match.
            peak_score  = xcorr_win[max_lag + lag_px]
            noise_score = np.std(xcorr_win)
            if noise_score <= 0 or peak_score < 3.0 * noise_score:
                raise ValueError(
                    'Top/bottom lamp correlation too weak to derive the tilt.'
                )

            y_top_c  = (top['y']['min']  + top['y']['max'])  / 2.0
            y_down_c = (down['y']['min'] + down['y']['max']) / 2.0
            dy = y_down_c - y_top_c
            if dy == 0:
                raise ValueError('Top/bottom lamps not separated in y.')

            # BUG FIX : this line used to be angle = -arctan(lag_px/dy),
            # i.e. with a minus sign. We confirmed that was wrong in
            # three independent ways: working out the rotation math
            # from scratch, working out the expected sign of the
            # cross-correlation shift from scratch, and testing it
            # numerically on an artificial image with a known, made-up
            # tilt. With the sign convention scipy.signal.correlate(top,
            # down) uses, lag_px > 0 does NOT mean what a naive reading
            # would suggest (that the bottom lamp's features sit at a
            # smaller physical shift), the correct formula is
            # +arctan(lag_px/dy), without the minus sign. This matches
            # the sign convention already confirmed correct in
            # gaussien_rectification (angle = arctan(slope), also no
            # minus sign). The old, incorrectly negated formula rotated
            # the plate in the wrong direction, which roughly DOUBLED
            # the true tilt instead of correcting it, on every plate
            # where this primary (non-fallback) method was used.
            angle = np.arctan(lag_px / dy)

            if verbose:
                print(f'  Top/bottom lamp tilt: shift={lag_px} px over '
                      f'dy={dy:.0f} px => angle={np.degrees(angle):.4f} deg')

        except Exception as e:
            if verbose:
                print(f'  Lamp-based tilt failed ({e}), falling back to the Gaussian method.')
            return self.gaussien_rectification(border, verbose=verbose)

        try:
            data_f32 = data if data.dtype == np.float32 else data.astype(np.float32)
            # We rotate the image using order=1 (simple straight-line
            # interpolation between neighboring pixels, "bilinear")
            # instead of order=3 (a smoother curve-fitting interpolation,
            # "cubic spline"), even though the cubic option should
            # normally preserve brightness values more accurately. On
            # plate ETA-6.0, using order=3 creates unwanted negative dips
            # in brightness (values as low as -1100, even after clipping
            # the result to the original data's min/max range). Those
            # dips break lamp-band detection further down the pipeline
            # (in isolation_lamp_of_calibration) badly enough that the
            # top and bottom lamp bands get merged into a zero-size ETA
            # zone. This is worth revisiting, but only together with a
            # fix to the band-detection step, not by itself.
            rotated  = rotate(data_f32, angle * (180 / np.pi), reshape=False, order=1)
            if data_f32 is not data:
                del data_f32
            self.set_data(rotated)
            return rotated, angle
        except MemoryError:
            print(f'  Warning: not enough RAM for the rotation, '
                  f'correction skipped (angle={np.degrees(angle):.4f} deg)')
            return data, 0.0

    @staticmethod
    def sample_inclined_band(original_data, angle, x_min, x_max, y_min, y_max):
        """
        Reads out a band of pixels (size y_max-y_min by x_max-x_min)
        directly from original_data (which is never rotated), by
        reading along a line tilted by `angle`, instead of rotating the
        whole image first and then reading a plain horizontal band.
        lamp_tilt_correction and gaussien_rectification still rotate
        the whole image, which is fine (and actually needed) for
        finding sharp edges during geometry detection, but doing that
        blurs the brightness of narrow lines, which matters when we
        care about accurate brightness measurements ("photometry"). We
        tested using order=3 (a smoother "cubic spline" interpolation)
        for that case: it preserves brightness better, but it produces
        an interpolation artifact, overshoot below the real minimum
        value, that breaks lamp-band detection further down the
        pipeline. Using order=1 (straight-line interpolation) instead
        keeps the geometry correct but blurs both the photographic
        grain and the spectral lines a bit.

        This function uses the exact rotation formula, not a
        `tan(angle)` shear approximation (a shear is a simpler,
        approximate way to simulate rotation by just skewing each row
        sideways). That shear approximation ignores a term that depends
        on x, which is negligible on the plates we've seen so far, but
        can add up to several pixels of error for a spectral trace far
        from the rotation center at a large tilt angle. We checked this
        exact formula against scipy.ndimage.rotate(reshape=False) and
        it matches to within 0.01 pixels:
            dx_r = x_r - cx ,  dy_r = y_r - cy
            x_o = cx + dx_r*cos(angle) - dy_r*sin(angle)
            y_o = cy + dx_r*sin(angle) + dy_r*cos(angle)
        (cx, cy) is the rotation center scipy uses (same convention as
        lamp_tilt_correction/gaussien_rectification).

        We compute this position for every individual pixel, not once
        per column: for a tall window at a large angle, the source x
        position (x_o) can drift by several pixels over the height of
        the window (we saw up to about 7px in one plausible-but-
        untested case), so using a single source column for a whole
        output column would give the wrong pixels there.

        Returns (band, oob_mask):
            band     : array of size (y_max-y_min, x_max-x_min), used
                       the same way as
                       original_data[y_min:y_max, x_min:x_max] would
                       be, but read along the tilted line instead. The
                       source x position (x_o) is rounded to the
                       nearest column (no blending with the
                       neighboring column); the source y position
                       (y_o) is linearly interpolated between the two
                       nearest rows (a real weighted blend of the pixel
                       the tilted line actually passes through, with
                       no horizontal blurring).
            oob_mask : boolean array of size (x_max-x_min,), True for
                       any column where the tilted line pointed outside
                       the source array and had to be clamped back
                       inside it, this is reported explicitly rather
                       than silently guessed at.
        """
        h, w = original_data.shape
        cy, cx = (h - 1) / 2.0, (w - 1) / 2.0

        n_rows = y_max - y_min
        n_cols = x_max - x_min
        y_r = (y_min + np.arange(n_rows))[:, None].astype(np.float64)
        x_r = (x_min + np.arange(n_cols))[None, :].astype(np.float64)

        dx_r = x_r - cx
        dy_r = y_r - cy
        cos_a, sin_a = np.cos(angle), np.sin(angle)
        x_o = cx + dx_r * cos_a - dy_r * sin_a
        y_o = cy + dx_r * sin_a + dy_r * cos_a

        x_o_round = np.round(x_o).astype(np.int64)
        oob_cols  = np.any((x_o_round < 0) | (x_o_round > w - 1), axis=0)
        x_o_round = np.clip(x_o_round, 0, w - 1)

        y_floor = np.floor(y_o)
        frac    = y_o - y_floor
        oob_rows = np.any((y_floor < 0) | (y_floor > h - 2), axis=0)
        y_floor  = np.clip(y_floor, 0, h - 2).astype(np.int64)

        band = (original_data[y_floor, x_o_round] * (1.0 - frac)
                + original_data[y_floor + 1, x_o_round] * frac)

        oob_mask = oob_cols | oob_rows
        return band, oob_mask

    @staticmethod
    def _measure_shift(ref_profile, profile, max_lag=None):
        """Finds the shift, down to a fraction of a pixel, between two
        1D brightness profiles using FFT cross-correlation (same idea
        as in lamp_tilt_correction: it's a fast way to compute the
        correlation using the Fast Fourier Transform). The result is
        then refined further using parabolic interpolation (fitting a
        small parabola around the best match to estimate its true peak
        more precisely than the pixel grid alone would allow), this
        reuses waves_calibration._refine_peaks_parabolic rather than
        writing the same logic again.

        Returns (lag_px, confidence_ratio). lag > 0 means `profile` is
        shifted toward increasing x relative to `ref_profile` (same
        convention as lamp_tilt_correction: sp_correlate(a, b) then
        lag = argmax-center). ratio < 0 means the best match we picked
        is itself a negative correlation value, i.e. the two profiles
        are mostly anti-correlated (one goes up where the other goes
        down) across the whole search window, so the lag value is
        meaningless, not just unreliable. Callers should treat and
        filter it as meaningless, not merely low-confidence.
        """
        from Redesign.waves_calibration import waves_calibration

        ref_n = ref_profile - ref_profile.mean()
        prof_n = profile - profile.mean()
        n = len(ref_n)
        if max_lag is None:
            max_lag = min(300, n // 4)
        xcorr = sp_correlate(ref_n, prof_n, mode='full', method='fft')
        center = n - 1
        xcorr_win = xcorr[center - max_lag: center + max_lag + 1]
        k = int(np.argmax(xcorr_win))
        lag_int = k - max_lag

        refined_k = waves_calibration._refine_peaks_parabolic(
            xcorr_win, np.array([k])
        )[0]
        lag = lag_int + (refined_k - k)

        peak_score = xcorr_win[k]
        noise_score = np.std(xcorr_win)
        ratio = peak_score / noise_score if noise_score > 0 else 0.0
        return lag, ratio

    @staticmethod
    def _band_sub_slices(data, y0, y1, n_sub, x_min, x_max):
        """Splits the vertical range [y0,y1) into n_sub smaller slices,
        and returns a list of (y_center, 1d_profile) pairs, each
        profile is the row-by-row average brightness within
        x_min:x_max for that slice."""
        edges = np.linspace(y0, y1, n_sub + 1, dtype=int)
        out = []
        for i in range(n_sub):
            a, b = edges[i], edges[i + 1]
            if b <= a:
                continue
            prof = np.mean(data[a:b, x_min:x_max], axis=0).astype(np.float64)
            out.append(((a + b) / 2.0, prof))
        return out

    @staticmethod
    def _sigma_clip_linear(y, shift, n_iter=5, min_keep=6):
        """Repeatedly fits a straight line and throws out points that
        are more than 3 standard deviations ("3-sigma") away from it,
        then re-fits (same pattern used in
        gaussien_rectification/waves_calibration). A single borderline
        measurement can have a badly wrong shift value that the fixed
        confidence threshold (ratio > 3.0, tuned for one isolated
        measurement as used in lamp_tilt_correction) won't catch by
        itself, but it becomes obvious once it's compared against a
        line fitted through several other good points."""
        y = np.asarray(y, dtype=float)
        shift = np.asarray(shift, dtype=float)
        for _ in range(n_iter):
            if len(y) < min_keep:
                break
            p = np.polyfit(y, shift, 1)
            residuals = shift - np.polyval(p, y)
            sigma_r = np.std(residuals)
            if sigma_r <= 0:
                break
            keep = np.abs(residuals) < 3.0 * sigma_r
            if keep.all() or keep.sum() < min_keep:
                break
            y, shift = y[keep], shift[keep]
        return y, shift

    @staticmethod
    def _select_curvature_degree(y, shift, max_degree=2):
        """Picks the best polynomial degree (1 = straight line, 2 =
        curve, etc.) to fit the data with. Same approach as
        waves_calibration._select_dispersion_degree: it uses
        leave-one-out cross-validation (fit on all points but one,
        check how well the fit predicts the point that was left out,
        repeat for every point) and keeps whichever degree gives the
        lowest prediction error (RMSE, root-mean-square error, a
        standard way to measure how far off, on average, predictions
        are). Falls back to degree 1 if there aren't enough points to
        reliably test a higher degree."""
        n = len(y)
        candidates = [d for d in range(1, max_degree + 1) if n >= d + 4]
        if not candidates:
            return 1
        best_degree, best_rmse = 1, np.inf
        for degree in candidates:
            sq_errs = []
            for i in range(n):
                mask = np.ones(n, dtype=bool)
                mask[i] = False
                try:
                    c = np.polyfit(y[mask], shift[mask], degree)
                except Exception:
                    continue
                pred = np.polyval(c, y[i])
                sq_errs.append((pred - shift[i]) ** 2)
            if len(sq_errs) == n:
                rmse = float(np.sqrt(np.mean(sq_errs)))
                if rmse < best_rmse:
                    best_rmse, best_degree = rmse, degree
        return best_degree

    def measure_local_tilt(self, border, ymin=None, ymax=None, xmin=None, xmax=None,
                            expected_peaks=90, n_slices=18,
                            confidence_threshold=3.0, max_degree=2,
                            min_valid_frac=0.6, min_valid_abs=8,
                            max_plausible_deg=5.0, verbose=False):
        """
        Measures the LOCAL tilt angle at the star's vertical (y)
        position, as opposed to the single GLOBAL angle that
        lamp_tilt_correction computes from the top and bottom lamps.
        This local angle comes from the fact that the plate's tilt
        actually changes gradually with vertical position ("curvature")
        rather than being the same everywhere.

        We investigated this (see Redesign/diag_tilt_curvature.py for
        the full measurement/diagnostic tool): the real tilt isn't a
        single rigid rotation applied uniformly, it varies with
        vertical position by a meaningful amount (about 0.2-0.3 degrees
        of total curvature from top to bottom, reproducible on 2 of the
        3 plates we tested). That means lamp_tilt_correction's global
        angle, which is measured between the two lamp bands far from
        the star, is systematically a bit off from the real local angle
        right at the star (about 0.06 degrees off, on plate GB1303).
        This method measures that local angle specifically for
        sample_inclined_band's brightness-measuring extraction step,
        it is not meant for the earlier geometric-detection steps,
        where isolation_spectrum/isolation_lamp_of_calibration only
        need to locate the bands roughly, not get the exact brightness
        right.

        IMPORTANT: call this BEFORE lamp_tilt_correction, while
        self.get_data() still holds the original, unrotated data.
        lamp_tilt_correction measures its own global angle on that same
        original data (before it rotates the image and calls
        set_data()), and sample_inclined_band expects an angle measured
        in that same original, unrotated reference frame (this matches
        the convention scipy.ndimage.rotate uses). If you call this
        method after lamp_tilt_correction instead, you would end up
        measuring the small leftover angle after rotation, not the true
        original angle, a silent error roughly the size of the global
        angle itself.

        This method runs its own isolation_spectrum/
        isolation_lamp_of_calibration pass, independent of the one the
        caller runs later (on the rotated data) for detection, the
        two can come out a bit different (raw tilted image vs. an
        already-straightened one), and that is expected.

        Returns (angle_rad_or_None, diagnostics). A return value of
        None means the measurement isn't reliable enough, and the
        caller should fall back to the unchanged global angle instead.
        This happens when:
          - not enough of the small vertical slices used for the
            measurement pass both the confidence threshold and the
            3-sigma outlier rejection (see min_valid_abs /
            min_valid_frac*n_slices)
          - the star's vertical center falls outside the y range
            actually covered by the valid slices, estimating
            (extrapolating) beyond the measured range isn't
            trustworthy, and this exact situation is what produced a
            bogus +54.68 degree result on plate W03492
          - the resulting angle is implausible (greater than
            max_plausible_deg, a coarse safety check on top of the
            two checks above)

        There is no statistical-significance bootstrap check here (a
        bootstrap is a resampling technique used to test how solid a
        result is), this is production code, not a diagnostic tool. A
        fit that isn't significantly curved (i.e. where a straight
        line, degree 1, wins over a curve) is still a perfectly valid
        angle built from several cleaned-up data points, not a reason
        to give up. That significance-bootstrap check lives in
        diag_tilt_curvature.py instead (it's for diagnostics/reporting
        only, not used by this pipeline).
        """
        diagnostics = {'reason': None}

        try:
            _, spectrum = self.isolation_spectrum(
                border, ymin=ymin, ymax=ymax, xmin=xmin, xmax=xmax
            )
            # Same safeguard as main.py: the automatic detection of the
            # x range sometimes goes wrong on certain plates (e.g.
            # W03492). Without this fallback, this measurement would
            # give up on plates that the production pipeline actually
            # handles fine thanks to this same fallback.
            border_w = border['x']['max'] - border['x']['min']
            spectrum_w = spectrum['x']['max'] - spectrum['x']['min']
            if spectrum_w < max(5000, 0.15 * border_w):
                spectrum['x'] = {'min': border['x']['min'] + 100,
                                 'max': border['x']['max'] - 100}
            _, calibrations = self.isolation_lamp_of_calibration(
                spectrum, border, expected_peaks
            )
        except Exception as e:
            diagnostics['reason'] = f'isolation failed: {e}'
            return None, diagnostics

        top, down = calibrations['top'], calibrations['down']
        x_min = max(int(top['x']['min']), int(down['x']['min']))
        x_max = min(int(top['x']['max']), int(down['x']['max']))
        if x_max - x_min < 100:
            diagnostics['reason'] = 'insufficient x overlap between the two lamp bands'
            return None, diagnostics

        data = self.get_data()
        n_sub_per_band = max(2, n_slices // 2)
        top_slices = self._band_sub_slices(
            data, int(top['y']['min']), int(top['y']['max']), n_sub_per_band, x_min, x_max
        )
        down_slices = self._band_sub_slices(
            data, int(down['y']['min']), int(down['y']['max']), n_sub_per_band, x_min, x_max
        )
        all_slices = top_slices + down_slices
        if not top_slices or not down_slices:
            diagnostics['reason'] = 'insufficient sub-slices in one band'
            return None, diagnostics

        ref_y, ref_profile = top_slices[-1]  # band edge closest to the central gap

        y_pts, shift_pts = [], []
        for yc, prof in all_slices:
            if yc == ref_y:
                continue
            lag, ratio = self._measure_shift(ref_profile, prof)
            if ratio >= confidence_threshold:
                y_pts.append(yc)
                shift_pts.append(lag)

        y_pts = np.array(y_pts)
        shift_pts = np.array(shift_pts)
        n_before_clip = len(y_pts)
        if n_before_clip > 0:
            order = np.argsort(y_pts)
            y_pts, shift_pts = y_pts[order], shift_pts[order]
            y_pts, shift_pts = self._sigma_clip_linear(y_pts, shift_pts)

        min_required = max(min_valid_abs, min_valid_frac * n_slices)
        diagnostics['n_valid'] = len(y_pts)
        if len(y_pts) < min_required:
            diagnostics['reason'] = (
                f'not enough reliable sub-slices ({len(y_pts)} < {min_required:.0f})'
            )
            return None, diagnostics

        y_star_min, y_star_max = int(spectrum['y']['min']), int(spectrum['y']['max'])
        y_star_mid = (y_star_min + y_star_max) / 2.0
        if not (y_pts.min() <= y_star_mid <= y_pts.max()):
            diagnostics['reason'] = (
                f'spectrum center (y={y_star_mid:.1f}) outside the measured range '
                f'[{y_pts.min():.1f}, {y_pts.max():.1f}], extrapolation refused'
            )
            return None, diagnostics

        degree = self._select_curvature_degree(y_pts, shift_pts, max_degree)
        coeffs = np.polyfit(y_pts, shift_pts, degree)
        # We want the LOCAL slope at y_star_mid, i.e. the derivative
        # (instantaneous rate of change) of the fitted polynomial curve
        # at that exact point, not the "secant slope"
        # shift_pred/(y_star_mid-ref_y), which is really just the
        # average slope of the straight line connecting two points.
        # For a curved fit (degree 2 or higher), that secant slope
        # between ref_y and y_star_mid actually equals the true
        # derivative at the MIDPOINT of that interval, not at
        # y_star_mid itself, we confirmed this bias with a test on
        # artificial data (about 0.015 degrees off, for a distance
        # between ref_y and the star of about 86px at the curvature
        # levels seen on GB1303/GB1312-scale plates, i.e. 10-25% of the
        # correction itself, which is not negligible). Taking the
        # derivative of the polynomial directly avoids this problem
        # entirely, since it doesn't depend on ref_y at all (a constant
        # offset disappears when you differentiate), so it's both more
        # correct and simpler.
        slope_local = np.polyval(np.polyder(coeffs), y_star_mid)
        # BUG FIX : dropped the minus sign that used to be here. Same
        # root cause and same fix as in lamp_tilt_correction,
        # slope_local comes from _measure_shift, which uses the exact
        # same sp_correlate(ref, prof) sign convention as
        # lamp_tilt_correction's lag_px/dy, so it needs the same
        # (positive, no minus sign) formula to stay consistent with the
        # sign convention already validated in
        # gaussien_rectification/sample_inclined_band. See the bug-fix
        # comment in lamp_tilt_correction for the full explanation of
        # why the positive sign is correct.
        angle_local = np.arctan(slope_local)

        if abs(np.degrees(angle_local)) > max_plausible_deg:
            diagnostics['reason'] = (
                f'implausible local angle ({np.degrees(angle_local):+.2f} deg '
                f'> {max_plausible_deg} deg)'
            )
            return None, diagnostics

        diagnostics.update({
            'degree': degree, 'n_before_clip': n_before_clip,
            'angle_deg': np.degrees(angle_local),
        })
        if verbose:
            print(f'  [local tilt] degree={degree}  sub-slices={len(y_pts)}/{n_before_clip}  '
                  f'local_angle={np.degrees(angle_local):+.4f} deg')
        return angle_local, diagnostics

    @staticmethod
    def _detect_star_yrange(data, border, xpixsz_um=6.5):
        """
        Automatically finds the star's spectral trace (the streak of
        light produced by the star) by telling it apart from the
        calibration lamp lines based on how wide each bright peak is.
        Iron (Fe) calibration lamps produce narrow peaks (about 30-40
        px wide). The star produces a broad peak (about 80-150 px
        wide). Returns (ymin, ymax) in the plate's coordinate frame, or
        (None, None) if detection fails.

        The reference width range (60-400 px) is calibrated for the
        default NAROO pixel size (6.5 micrometers per pixel); it gets
        rescaled to pixels for a different pixel size, because
        otherwise a smaller or larger pixel size would bias the
        lamp/star comparison (we want a constant real-world physical
        width to matter, not a constant number of pixels).
        """
        from scipy.ndimage import gaussian_filter1d as _gf1d
        from scipy.signal import find_peaks as _fp

        px_scale = 6.5 / max(xpixsz_um, 1e-6)
        width_lo = max(3, int(round(60  * px_scale)))
        width_hi = max(width_lo + 1, int(round(400 * px_scale)))

        # Spatial profile at the plate's spectral center
        x_c    = (border['x']['min'] + border['x']['max']) // 2
        x_half = min(7500, (border['x']['max'] - border['x']['min']) // 4)
        x_lo   = max(border['x']['min'], x_c - x_half)
        x_hi   = min(border['x']['max'], x_c + x_half)
        spatial = np.mean(
            data[border['y']['min']:border['y']['max'], x_lo:x_hi].astype(float),
            axis=1
        )

        # Smoothing to remove photographic grain
        smooth = _gf1d(spatial, sigma=5)

        # find_peaks with a width constraint: excludes narrow lamp lines
        peaks, props = _fp(
            smooth,
            prominence=smooth.max() * 0.10,
            width=(width_lo, width_hi),
        )
        if len(peaks) == 0:
            return None, None

        # Most prominent peak = star
        best        = int(np.argmax(props['prominences']))
        center      = int(peaks[best]) + border['y']['min']
        star_width  = float(props['widths'][best])

        margin = int(star_width * 1.2)
        ymin   = max(border['y']['min'], center - margin)
        ymax   = min(border['y']['max'], center + margin)
        return ymin, ymax

    def isolation_spectrum(self, border, ymin=None, ymax=None, xmin=None, xmax=None):
        data = self.get_data()
        ########## Spectrum y range ##########
        if ymin is not None and ymax is not None:
            # y range provided manually (overrides automatic detection)
            spectrum = {
                'y': {
                    'min': int(ymin),
                    'max': int(ymax),
                },
            }
        else:
            # Auto-detection by peak width (discriminates lamps vs star)
            auto_ymin, auto_ymax = self._detect_star_yrange(data, border, self.xpixsz)
            if auto_ymin is not None:
                spectrum = {
                    'y': {
                        'min': auto_ymin,
                        'max': auto_ymax,
                    },
                }
            else:
                # Fallback: old method (thresholding on the mean profile)
                list_ = np.mean(
                    data[
                        border[ 'y' ][ 'min' ] : border[ 'y' ][ 'max' ],
                        border[ 'x' ][ 'min' ] : border[ 'x' ][ 'max' ],
                    ],
                    axis=1,
                )
                indexes = self.near_value(
                    list_,
                    np.mean(list_) + (np.max(list_) - np.mean(list_)) / 10,
                ) + border['y']['min']
                spectrum = {
                    'y': {
                        'min': indexes[0],
                        'max': indexes[1],
                    },
                }


        ########## Spectrum x range ##########

        if xmin is not None and xmax is not None:
            spectrum['x'] = {'min': int(xmin), 'max': int(xmax)}
            return data, spectrum

        list_ = np.convolve(
            np.mean(
                data[
                    spectrum[ 'y' ][ 'min' ] : spectrum[ 'y' ][ 'max' ],
                    border[ 'x' ][ 'min' ]   : border[ 'x' ][ 'max' ]  ,
                ]       ,
                axis = 0,
            )             ,
            np.ones( 200 ),
            'valid'       ,
        )
        abciss = np.arange(
            border[ 'x' ][ 'min' ] + 100,
            border[ 'x' ][ 'max' ] - 99 ,
            1                           ,
        )
        indexes = self.near_value(
            list_                                                   ,
            np.min( list_ ) + ( np.mean( list_ ) - np.min( list_ ) ),
        )
        factor = 1
        while len( indexes ) == 2:
            factor += 1
            indexes = self.near_value(
                list_     ,
                np.min(
                    list_,
                ) + (
                    np.mean(
                        list_,
                    ) - np.min(
                        list_,
                    )
                ) / factor,
            )
        factor -= 1
        factor  = max( 1, factor )  # guard: while may never have run (factor would be 0)
        indexes = self.near_value(
            list_     ,
            np.min(
                list_,
            ) + (
                np.mean(
                    list_,
                ) - np.min(
                    list_,
                )
            ) / factor,
        ) + border[ 'x' ][ 'min' ] + 100 # valid convolution only

        # BUG FIX (if this gets reverted, redo it): we want the
        # first/LAST crossing here, not first/second.
        spectrum[ 'x' ] = {
            'min': indexes[ 0 ],
            'max': indexes[ -1 ],
        }

        return data, spectrum

    def _indicator_detail(self, list_, expected_peaks=90):
        """
        Does the same job as indicator(), but also returns the
        amplitude (the row's average brightness, scaled to a 0-1
        range) and the number of bright peaks found in the row. This
        extra detail is needed to be able to tell apart, within one
        continuous zone of the plate, a real lamp line (a few narrow
        peaks on an otherwise dark background) from an abnormally
        bright row (caused by a mark or plate defect) that can
        sometimes still get a high enough smoothed score to be lumped
        into the same zone even though it isn't actually a lamp line.

        expected_peaks: the expected number of spectral lines on a
        healthy lamp band. Defaults to about 90, calibrated for an iron
        (Fe) lamp; adjust this for a different calibration lamp (for
        example, about 15-20 for a mercury/Hg lamp), otherwise the
        detection will be looking for the wrong number of lines
        everywhere and won't work well.
        """
        list_  = list_.copy()    # do not change data
        list_ -= np.min( list_ ) # min 0
        list_ /= np.max( list_ ) # max 1

        amplitude = np.mean( list_ ) # the lower the better
        peaks     = find_peaks(
            list_                                                   ,
            height = np.mean( list_ ) + ( 1 - np.mean( list_ ) ) / 2,
        )[0]
        number    = 0.01 + abs( len( peaks ) - expected_peaks ) # the lower the
                                                    # better
        intensity = np.sum( list_[ peaks ] )
        return intensity / ( amplitude ** 2 * number ), amplitude, len(peaks)

    def indicator(self, list_, expected_peaks=90):
        """
        Computes a score that tells us how likely it is that this
        horizontal row of pixels is part of a calibration lamp band.
        """
        return self._indicator_detail(list_, expected_peaks)[0]

    def _trim_band(self, area_offsets, raw_scores, amplitudes, min_height=20):
        """
        Shrinks a lamp zone down around its best RAW-score row (i.e.
        the row with the best score before any smoothing was applied),
        cutting out neighboring rows whose amplitude (average
        brightness) is too high to plausibly be a lamp line (a lamp
        line is expected to sit on a dark background). This prevents a
        mark or plate defect that got wrongly grouped into the same
        continuous zone as a real lamp line from contaminating the
        band's average profile. If the trimmed result ends up too thin
        to be usable, this falls back to returning the original,
        untrimmed zone.
        """
        offsets = np.asarray(area_offsets)
        if len(offsets) <= min_height:
            return area_offsets

        lo_bound, hi_bound = int(offsets.min()), int(offsets.max())
        peak_offset = int(offsets[np.argmax(raw_scores[offsets])])
        amp_ceiling = max(float(amplitudes[peak_offset]) * 3.0, 0.3)

        lo = hi = peak_offset
        while lo - 1 >= lo_bound and amplitudes[lo - 1] <= amp_ceiling:
            lo -= 1
        while hi + 1 <= hi_bound and amplitudes[hi + 1] <= amp_ceiling:
            hi += 1

        trimmed = list(range(lo, hi + 1))
        return trimmed if len(trimmed) >= min_height else area_offsets

    def isolation_lamp_of_calibration(self, spectrum, border, expected_peaks=90 ):
        data = self.get_data()
        details = [
            self._indicator_detail(
                data[
                    i                                                  ,
                    spectrum[ 'x' ][ 'min' ] : spectrum[ 'x' ][ 'max' ],
                ],
                expected_peaks,
            ) for i in range(
                border[ 'y' ][ 'min' ],
                border[ 'y' ][ 'max' ],
                1                     ,
            )
        ]
        raw_scores = np.array( [ d[0] for d in details ] )
        amplitudes = np.array( [ d[1] for d in details ] )
        # BUG FIX : this smoothing step (np.convolve, which slides a
        # small window over the data and averages it, here a window
        # of 10 values, used to smooth out noise) used to run in
        # 'valid' mode. 'valid' mode only keeps positions where the
        # window fully overlaps the data, so it shortens the output by
        # 9 values (window width 10, minus 1). That meant indicators[k]
        # actually corresponded to a window that started at
        # raw_scores[k], so it was really centered near raw_scores[k+4]
        # or raw_scores[k+5], not at raw_scores[k] itself as its
        # index would suggest. Every place below that uses these
        # indices (the band offsets passed into _trim_band, and the
        # final `border['y']['min'] + calibrations_y[...]` band
        # boundaries) was treating indicators' indices as if they
        # lined up directly with raw_scores/amplitudes, which introduced
        # a systematic few-pixel offset in where the lamp bands ended
        # up being placed. 'same' mode instead keeps the output the
        # same length as raw_scores/amplitudes, so each index in
        # indicators lines up directly with the same index in
        # raw_scores/amplitudes, this is the same convention already
        # used elsewhere in this pipeline for this kind of smoothing
        # (e.g. the bias convolution in main.py).
        indicators = np.convolve( raw_scores, np.ones( 10 ), 'same' )
        max_ind = np.max( indicators )
        if max_ind > 0:
            indicators /= max_ind
        n_half = ( border[ 'y' ][ 'max' ] - border[ 'y' ][ 'min' ] ) / 2

        def _split_areas(threshold):
            areas = self.consecutive( np.where( indicators > threshold )[0] )
            top  = [ a for a in areas if a[0] < n_half ]
            down = [ a for a in areas if a[0] > n_half ]
            return top, down

        # Try with the standard threshold, then a lowered threshold if a lamp is missing
        top_areas, down_areas = _split_areas(1 / 1000)
        if not top_areas or not down_areas:
            top_areas, down_areas = _split_areas(1 / 10000)

        # Geometric fallback: if still empty, use the plate edges
        n_rows = int(2 * n_half)
        if not top_areas:
            top_areas = [ list(range(0, min(10, n_rows))) ]
        if not down_areas:
            down_areas = [ list(range(max(0, n_rows - 10), n_rows)) ]

        calibration_areas = [ top_areas, down_areas ]
        calibration_sizes = [
            [ len(a) for a in top_areas  ],
            [ len(a) for a in down_areas ],
        ]
        calibrations_y = [
            self._trim_band(
                calibration_areas[0][ np.argmax( calibration_sizes[0] ) ],
                raw_scores, amplitudes,
            ),
            self._trim_band(
                calibration_areas[1][ np.argmax( calibration_sizes[1] ) ],
                raw_scores, amplitudes,
            ),
        ]
        # Separation of the top and bottom lamp
        calibrations = {
            'top': {
                'x': {
                    'min': spectrum[ 'x' ][ 'min' ],
                    'max': spectrum[ 'x' ][ 'max' ],
                },
                'y': {
                    'min': border[ 'y' ][ 'min' ] + calibrations_y[0][0],
                    'max': border[ 'y' ][ 'min' ] + calibrations_y[0][-1],
                },
            },
            'down': {
                'x': {
                    'min': spectrum[ 'x' ][ 'min' ],
                    'max': spectrum[ 'x' ][ 'max' ],
                },
                'y': {
                    'min': border[ 'y' ][ 'min' ] + calibrations_y[1][0],
                    'max': border[ 'y' ][ 'min' ] + calibrations_y[1][-1],
                },
            }
        }
        return data, calibrations
