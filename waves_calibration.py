import numpy as np
import scipy.signal as sig
from scipy.signal import find_peaks
from scipy.stats import spearmanr
from Redesign.assemble import match_instrument_profile

class waves_calibration:
    def __init__( self ):
        pass

    def fe_calibration(self, lamp_profile, calib_file,
                       xpixsz_um=6.5,
                       calib_min_A=3900.0, calib_max_A=5100.0,
                       max_degree=3, verbose=False, bss_inst=None,
                       dispersion_tolerance_frac=0.3):
        """
        Works out which wavelength (in Angstroms, A) each pixel of the
        lamp spectrum corresponds to, using a reference "Fe lamp" (an
        iron comparison lamp whose emission lines have known, catalogued
        wavelengths, we match the bright lines we detect in the scan
        against this catalog to build a pixel-to-wavelength conversion).

        The scan direction isn't always known in advance (the plate
        could have been digitized blue-to-red or red-to-blue), so this
        function tries both directions and keeps whichever one produces
        more confident matches. ("Hough vote" below refers to a
        voting-based search method: many candidate slope/offset
        combinations are tried, and the one whose predicted line
        positions line up with the most catalog lines "wins the vote".)

        bss_inst: optional string describing the instrument (same free
            text as --bss-inst elsewhere in the pipeline). If it matches
            a known instrument in assemble.match_instrument_profile, we
            compare the dispersion we measured (how many Angstroms per
            millimeter the spectrum spreads out) against that
            instrument's documented expected range (from OHP/CNRS
            archives) and print a warning if it looks off. This is only
            a heads-up for the user to double check things, it never
            blocks the calibration and is never used to alter the
            measurement itself.

        Returns
        -------
        wavelengths : array  increasing wavelengths in A (pixel 0 = blue)
        rms         : float  final fit residual RMS in A (root-mean-square
                             error, i.e. how far, on average, the fitted
                             line positions are from their catalog values)
        n_matched   : int    number of (peak, line) pairs used
        use_rev     : bool   True if the returned profile was used
                             -> main.py must return mean_data[::-1]
        wl_lo       : float  wavelength of the bluest identified line
        wl_hi       : float  wavelength of the reddest identified line
                             (real bounds of the calibration; beyond
                             these, wl_work is an unmeasured extrapolation)
        """
        ########## Catalog ##########
        peaks_calib_all = np.loadtxt(calib_file, usecols=0, comments='#')
        # ANTI-ALIASING : also load each catalog line's
        # documented relative brightness (4th whitespace-separated
        # field, e.g. "3305.971  Fe I  36300  # UV", comments='#'
        # strips the trailing remark first). ("Aliasing" here means a
        # wrong slope/offset combination that still happens to line up
        # with some catalog lines by coincidence, so it looks correct by
        # the usual position-only checks.) Brightness is a completely
        # independent piece of information from position: a wrong
        # dispersion slope (how many Angstroms each pixel represents)
        # can accidentally line up detected peaks with the wrong
        # neighboring catalog line while still looking consistent in
        # POSITION, but there is no reason a wrong pairing like that
        # would also reproduce the correct brightness ORDER between
        # lines. This is used further down in _search(), where we check
        # whether the ranking of observed peak brightness (called
        # "prominence") matches the ranking of catalog brightness
        # (a "Spearman rank correlation", a statistic that checks if
        # two rankings tend to agree, without caring about exact
        # values). If the catalog file doesn't have this 4th column, we
        # just fall back to "brightness unknown" and skip that check,
        # this is not treated as an error.
        try:
            raw_cols = np.loadtxt(calib_file, usecols=(0, 3), comments='#')
            intens_calib_all = raw_cols[:, 1]
        except Exception:
            intens_calib_all = None
        order = np.argsort(peaks_calib_all)
        peaks_calib_all = peaks_calib_all[order]
        if intens_calib_all is not None:
            intens_calib_all = intens_calib_all[order]
        in_range = (peaks_calib_all >= calib_min_A) & (peaks_calib_all <= calib_max_A)
        peaks_calib  = peaks_calib_all[in_range]
        intens_calib = intens_calib_all[in_range] if intens_calib_all is not None else None
        if len(peaks_calib) < 2:
            raise ValueError('Not enough Fe lines in the requested range.')

        ########## Grid-search slope + offset vote (both scan directions) ##########
        xpixsz_mm = xpixsz_um / 1000.0

        # BUG FIXED: the old bounds slope_min=xpixsz_mm*15.0 and
        # slope_max=xpixsz_mm*120.0 look like they change with pixel
        # size, but once you convert them to A/mm (Angstroms per
        # millimeter, done by dividing A/px by xpixsz_mm) they always
        # come out to EXACTLY 15.0 and 120.0 A/mm, no matter what
        # xpixsz_mm actually is. So the search range was silently stuck
        # at [15, 120] A/mm regardless of the real pixel size. On plates
        # GB1303/GB1312/W03492 (152cm Coude telescope, Grating A1 per
        # the OHP logbook), "Chamber B" of that instrument has a nominal
        # dispersion of 12.2 A/mm, which sits below that 15 floor, so
        # the algorithm could never find the right answer, and indeed
        # all three plates kept converging on ~15 A/mm, right at the
        # lower edge of the search range, which was a sign of a stuck
        # search, not a real measurement.
        #
        # Correct bounds (REAPPLY IF REVERTED): keep the historical
        # [15, 120] A/mm range by default, and only narrow it when we
        # know the instrument's chamber precisely enough (its documented
        # dispersion range has a top/bottom ratio of 2 or less). A wide
        # search range makes the algorithm more likely to get fooled by
        # a wrong-but-plausible match (see "aliasing" above), so we
        # avoid narrowing it unless we're confident.
        _profile = match_instrument_profile(bss_inst)
        _disp_lo, _disp_hi = 15.0, 120.0
        if _profile and 'nominal_dispersion_A_mm' in _profile:
            _p_lo, _p_hi = _profile['nominal_dispersion_A_mm']
            if _p_lo > 0 and (_p_hi / _p_lo) <= 2.0:
                _disp_lo, _disp_hi = _p_lo, _p_hi
        _search_margin = 0.2
        slope_min = xpixsz_mm * _disp_lo * (1 - _search_margin)
        slope_max = xpixsz_mm * _disp_hi * (1 + _search_margin)
        n_slopes  = 400
        tol_A     = 3.0

        def _search(profile):
            """Tries many candidate slope/offset combinations on a profile
            and returns the best one: (score, slope, offset, peaks_px, norm).

            BIAS FIX : scoring a candidate slope by simply
            counting how many (peak, catalog-line) pairs have an implied
            offset that falls within a fixed +/-tol_A window unfairly
            favors low slopes. Here's why: converting a fixed range of
            pixels through a smaller slope squeezes the resulting offsets
            into a narrower span, so more pairs happen to land inside any
            fixed-width window purely by chance, regardless of whether the
            match is actually real. This was confirmed directly during
            testing: widening the search window toward a lower expected
            dispersion (that instrument's "Chamber C", nominal 7.2 A/mm)
            just made the "best" slope hug the bottom of THAT window too
            (5.03 A/mm), the same false-positive pattern as the default
            window hugging its own floor at 8.29 A/mm. In both cases the
            result was an artifact of the search range, not a real
            measurement.

            Fix: instead of scoring a candidate slope by the raw count of
            matches at the loose 3 A search tolerance, we score it by how
            many of those matches SURVIVE the same step-by-step tolerance
            tightening and refitting that fe_calibration() later applies
            to get its final answer (tightening down to 0.5 A). A
            spurious cluster that only looks good because of a low slope
            is dense only at the loose 3 A tolerance, its points aren't
            really sitting on one straight line, so refitting scatters
            them past 0.5 A and most get thrown out. A genuinely correct
            slope keeps nearly all of its matches through the tightening,
            because they truly do lie on one line. Candidate slopes that
            can't reach a reasonable final error (see quality_rms_gate
            below) are thrown out entirely, no matter how many raw
            matches they started with.
            """
            norm = (profile - profile.min()) / (profile.max() - profile.min() + 1e-10)
            pks, props = find_peaks(norm, prominence=0.05, distance=3)
            if len(pks) < 2:
                return 0, None, None, pks, norm
            is_saturated = self._saturated_peak_mask(norm, pks)
            pks = pks[~is_saturated]
            prominences = props['prominences'][~is_saturated]
            if len(pks) < 2:
                return 0, None, None, pks, norm
            n_keep = min(len(pks), 2 * len(peaks_calib))
            if len(pks) > n_keep:
                top_idx = np.argsort(prominences)[::-1][:n_keep]
                # BUG FIX : after trimming down to the top
                # peaks, `pks` was being re-sorted back into pixel order,
                # but `prominences` was never trimmed and reordered to
                # match it. This was harmless as long as nothing later
                # used `prominences` again, but the brightness-correlation
                # check added below does use it, so we now keep the two
                # arrays lined up with each other here.
                sort_order  = np.argsort(pks[top_idx])
                pks         = pks[top_idx][sort_order]
                prominences = prominences[top_idx][sort_order]

            quality_rms_gate = 1.2  # A, generous vs the ~0.2-0.5 A seen on real, correctly-matched fits
            # ANTI-ALIASING : the Fe catalog has lines packed
            # closely enough together that a WRONG slope can still line
            # up every detected peak with SOME nearby catalog line
            # closely enough to pass the error check above. This was
            # confirmed directly during testing (plate GB1303, with a
            # widened search range: it found a fit at 8.57 A/mm with a
            # 0.28 A error using 84 lines, but that dispersion doesn't
            # match any documented chamber for that instrument, so it
            # was a coincidental fit, not a real one). Checking that
            # positions are self-consistent is not enough to catch this.
            # Line BRIGHTNESS gives a second, independent piece of
            # information: the catalog's documented relative brightness
            # has no reason to correlate with the brightness we actually
            # observe for each peak unless the (peak, line) pairing is
            # genuinely correct. So candidates whose matched lines don't
            # show at least a weak positive correlation in brightness
            # ranking are rejected here, no matter how good their
            # position-only error/count looks.
            min_intensity_corr = 0.15
            b_score, b_slope, b_offset, b_rms, b_corr = 0, None, None, np.inf, None
            for slope in np.linspace(slope_min, slope_max, n_slopes):
                all_off   = (peaks_calib[:, None] - slope * pks[None, :]).ravel()
                all_off_s = np.sort(all_off)
                upper     = np.searchsorted(all_off_s, all_off_s + 2.0 * tol_A, side='right')
                counts    = upper - np.arange(len(all_off_s))
                best_i    = int(np.argmax(counts))
                raw_count = int(counts[best_i])
                if raw_count < 3:
                    continue
                offset = float(all_off_s[best_i : best_i + raw_count].mean())

                pred  = slope * pks + offset
                diffs = np.abs(peaks_calib[:, None] - pred[None, :])
                nearest = diffs.argmin(axis=0)
                dmin    = diffs[nearest, np.arange(len(pks))]
                mask    = dmin < tol_A
                if mask.sum() < 3:
                    continue
                mpx, mwl = pks[mask].astype(float), peaks_calib[nearest[mask]]
                final_mask, final_nearest = mask, nearest
                try:
                    c = np.polyfit(mpx, mwl, 1)
                except Exception:
                    continue

                # BUG FIX : if the curve-fitting call
                # (np.polyfit) failed here, the code used to just `break`
                # out of the tightening loop, but by that point mpx/mwl
                # had already been updated to the new, tighter subset of
                # points for this round, while `c` (the fit coefficients)
                # still held the fit from the PREVIOUS, looser round. The
                # error/count computed just below would then score this
                # mismatched pairing of (c, mpx, mwl) as if it were a
                # valid, consistent fit. Now, `refine_failed` discards the
                # whole candidate slope instead. In practice np.polyfit
                # almost never fails when given 5 or more distinct real
                # x-values, so this is a defensive safety net rather than
                # something expected to trigger often.
                refine_failed = False
                for tol_refine in (1.5, 0.8, 0.5):
                    pred2   = np.polyval(c, pks)
                    diffs2  = np.abs(peaks_calib[:, None] - pred2[None, :])
                    nearest2 = diffs2.argmin(axis=0)
                    dmin2    = diffs2[nearest2, np.arange(len(pks))]
                    mask2    = dmin2 < tol_refine
                    if mask2.sum() < 5:
                        break
                    mpx_try, mwl_try = pks[mask2].astype(float), peaks_calib[nearest2[mask2]]
                    try:
                        c = np.polyfit(mpx_try, mwl_try, 1)
                    except Exception:
                        refine_failed = True
                        break
                    mpx, mwl = mpx_try, mwl_try
                    final_mask, final_nearest = mask2, nearest2
                if refine_failed:
                    continue

                rms     = float(np.std(np.polyval(c, mpx) - mwl))
                n_final = len(mpx)
                if rms > quality_rms_gate:
                    continue

                corr = None
                if intens_calib is not None:
                    obs_prom  = prominences[final_mask]
                    cat_inten = intens_calib[final_nearest[final_mask]]
                    if len(obs_prom) >= 5 and np.std(obs_prom) > 0 and np.std(cat_inten) > 0:
                        corr = float(spearmanr(obs_prom, cat_inten).statistic)
                        if np.isfinite(corr) and corr < min_intensity_corr:
                            continue

                if n_final > b_score or (n_final == b_score and rms < b_rms):
                    b_score, b_slope, b_offset, b_rms, b_corr = n_final, slope, offset, rms, corr
            if verbose and b_slope is not None:
                corr_str = f'{b_corr:.2f}' if b_corr is not None else 'n/a'
                print(f'  [Diag] best candidate this direction: slope={b_slope/xpixsz_mm:.2f} A/mm  '
                      f'n={b_score}  rms={b_rms:.2f} A  intensity_corr={corr_str}')
            return b_score, b_slope, b_offset, pks, norm

        score_fwd, slope_fwd, offset_fwd, pks_fwd, norm_fwd = _search(lamp_profile)
        score_rev, slope_rev, offset_rev, pks_rev, norm_rev = _search(lamp_profile[::-1])

        # The direction with the better vote score wins.
        # use_rev=True: the reversed profile was used.
        #   wl_work[i] = wavelength of pixel i of the reversed profile = original pixel (N-1-i).
        #   main.py returns mean_data[::-1] to align indices and wavelengths.
        use_rev = (score_rev > score_fwd)
        if use_rev:
            best_score, best_slope, best_offset = score_rev, slope_rev, offset_rev
            peaks_px  = pks_rev
            prof_norm = norm_rev
        else:
            best_score, best_slope, best_offset = score_fwd, slope_fwd, offset_fwd
            peaks_px  = pks_fwd
            prof_norm = norm_fwd

        if best_slope is None or best_score < 3:
            raise ValueError(
                f'Fe matching failed (best score = {best_score}). '
                'Check the lamp profile or widen the catalog range.'
            )

        # Refine each peak's position more precisely than whole pixels,
        # by fitting a parabola through the 3 points around the integer
        # maximum that find_peaks gave us (a small curve-fitting trick:
        # a smooth peak looks locally like a parabola, so fitting one
        # lets us estimate where the true peak sits between pixels).
        # Without this step, a peak's position is stuck to the nearest
        # whole pixel (+/-0.5 px), which limits how precise the final
        # error can get (around 0.29 * dispersion, roughly 0.03 A here),
        # precision that's wasted once the matches are already
        # correct (see the tolerance tightening below). We also tried a
        # center-of-mass estimate and a full Gaussian curve fit; the
        # parabola came out slightly more accurate than both (the grain
        # noise in the scanned photographs is too irregular for a
        # fancier model to actually help) and it's much cheaper to
        # compute.
        peaks_px = self._refine_peaks_parabolic(prof_norm, peaks_px)

        ########## Building matched pairs (decreasing tolerance) ##########
        # We need a large matching tolerance (tol_A) for the earlier
        # search step to find the overall slope/offset, but that same
        # looseness also lets in matches to the wrong neighboring
        # catalog line (Fe lines are often less than 3 A apart), which
        # makes the final error worse than it should be. So here we
        # tighten the matching tolerance step by step and refit the line
        # each time, rematching ALL detected peaks against the current
        # fit (not just the ones kept from the previous round) to weed
        # out the bad matches.
        pred_wl = best_slope * peaks_px + best_offset
        matched_px, matched_wl = [], []
        for i, px in enumerate(peaks_px):
            dists = np.abs(peaks_calib - pred_wl[i])
            if dists.min() < tol_A:
                matched_px.append(px)
                matched_wl.append(float(peaks_calib[np.argmin(dists)]))

        if len(matched_px) < 2:
            raise ValueError('Not enough matched pairs for the final fit.')

        matched_px = np.array(matched_px, dtype=float)
        matched_wl = np.array(matched_wl, dtype=float)
        N          = len(lamp_profile)
        coeffs     = np.polyfit(matched_px, matched_wl, 1)
        # Check that the slope from this curve fit stays close to the
        # slope found by the earlier search step. If it drifted away
        # (for example, settling on a spurious low-slope solution), we
        # force the search's slope back and recompute just the offset.
        if abs(coeffs[0]) < slope_min * 0.85:
            coeffs[0] = best_slope
            coeffs[1] = float(np.mean(matched_wl - best_slope * matched_px))

        # Record the bounds of the range we actually identified, taken
        # from this first, loose match (before we start tightening the
        # tolerance), tightening makes the fit more precise but can
        # drop lines near the edges of the range, and we don't want that
        # to shrink the wavelength range we report as covered.
        wl_lo = float(matched_wl.min())
        wl_hi = float(matched_wl.max())

        min_matches = 8
        for tol_refine in (1.5, 0.8, 0.5):
            if tol_refine >= tol_A:
                continue
            pred_refine = np.polyval(coeffs, peaks_px)
            mpx, mwl = [], []
            for i, px in enumerate(peaks_px):
                dists = np.abs(peaks_calib - pred_refine[i])
                if dists.min() < tol_refine:
                    mpx.append(px)
                    mwl.append(float(peaks_calib[np.argmin(dists)]))
            if len(mpx) < min_matches:
                break
            matched_px = np.array(mpx, dtype=float)
            matched_wl = np.array(mwl, dtype=float)
            coeffs     = np.polyfit(matched_px, matched_wl, 1)

        # Repeatedly remove statistical outliers from the fit's leftover
        # errors ("residuals" = actual minus predicted wavelength),
        # using the same "3-sigma" convention (drop points more than 3
        # standard deviations from the average) used elsewhere in this
        # codebase, e.g. gaussien_rectification and the D0 fog-removal
        # code. The search and tolerance-tightening steps above already
        # catch most bad matches, but a single bad pixel, caused by a
        # cosmic ray hit, dust, or a flaw in the photographic emulsion,
        # that happens to land right on the expected position of a
        # calibration line would slip through both of those checks
        # (it's in the right position, just for the wrong reason). Only
        # a statistical check on the fit's leftover errors can catch
        # that case, since it doesn't need to know why the point is bad,
        # only that it doesn't fit the overall pattern.
        for _ in range(5):
            if len(matched_px) < min_matches:
                break
            resid = np.polyval(coeffs, matched_px) - matched_wl
            sigma = float(np.std(resid))
            if sigma <= 1e-6:
                break
            keep = np.abs(resid) < 3.0 * sigma
            if keep.all() or keep.sum() < min_matches:
                break
            matched_px = matched_px[keep]
            matched_wl = matched_wl[keep]
            coeffs     = np.polyfit(matched_px, matched_wl, 1)

        # Choose the final polynomial degree (i.e. whether the
        # pixel-to-wavelength conversion should be a straight line,
        # degree 1, or allowed to curve, degree 2 or 3) using an honest
        # test: "leave-one-out cross-validation". This means repeatedly
        # fitting the curve while leaving one data point out, then
        # checking how well the fit predicts that left-out point,
        # this is the same idea used in _select_curve_model in
        # intensity_calibration.py. Everything above this point (the
        # search step, tolerance tightening) always used a straight line
        # (degree 1) since it's only being used for matching/cleaning up
        # data, only this final fit is allowed to use a higher degree,
        # and only if the data genuinely supports it. This matters for a
        # prism-based spectrograph, where the pixel-to-wavelength
        # relationship is naturally curved; for a grating-based
        # spectrograph the relationship is close enough to a straight
        # line that degree 1 keeps winning anyway.
        best_degree = self._select_dispersion_degree(matched_px, matched_wl, max_degree)
        coeffs      = np.polyfit(matched_px, matched_wl, best_degree)
        # Safeguard: a higher-degree curve can win the cross-validation
        # test above (looking only at the calibration points themselves)
        # and still swing wildly once we use it to predict wavelengths
        # outside that range, across the full width of the image. A
        # real wavelength axis must be strictly increasing or strictly
        # decreasing from one end of the plate to the other, it can
        # never double back on itself. If the chosen curve fails that
        # basic check, we fall back to the straight-line (degree 1) fit
        # computed earlier, which is always well-behaved in this sense,
        # instead of shipping a wavelength axis that's clearly wrong.
        if best_degree > 1:
            wl_probe = np.polyval(coeffs, np.arange(N))
            if not (np.all(np.diff(wl_probe) > 0) or np.all(np.diff(wl_probe) < 0)):
                if verbose:
                    print(f'  Degree {best_degree} non-monotone over the full pixel '
                          f'range, falling back to degree 1.')
                best_degree = 1
                coeffs      = np.polyfit(matched_px, matched_wl, 1)
        if verbose:
            print(f'  Dispersion degree chosen (cross-validation): {best_degree}')

        # Plausibility warning, not something that blocks execution:
        # compare the LOCALLY measured dispersion (the slope of the
        # fitted curve, its mathematical derivative, evaluated at
        # the middle of the matched-line range, converted to A/mm)
        # against the expected range documented for the bss_inst
        # instrument (from OHP/CNRS archives, see
        # assemble.INSTRUMENT_PROFILES). A large mismatch could mean a
        # wrong Fe catalog was used, a wrong guess about the instrument's
        # chamber/grating setup, or just an artifact of the fit, it's
        # a signal worth investigating, not something we try to
        # auto-correct.
        profile = match_instrument_profile(bss_inst)
        if profile and 'nominal_dispersion_A_mm' in profile:
            px_mid = float(np.median(matched_px))
            deriv_coeffs = np.polyder(coeffs)  # degree >= 1 always here
            local_dispersion_A_px = abs(float(np.polyval(deriv_coeffs, px_mid)))
            xpixsz_mm = xpixsz_um / 1000.0
            local_dispersion_A_mm = local_dispersion_A_px / xpixsz_mm
            lo, hi = profile['nominal_dispersion_A_mm']
            lo_tol, hi_tol = lo * (1 - dispersion_tolerance_frac), hi * (1 + dispersion_tolerance_frac)
            if verbose:
                print(f'  Measured dispersion: {local_dispersion_A_mm:.2f} A/mm  '
                      f'(nominal range {profile["label"]}: {lo}-{hi} A/mm)')
            if not (lo_tol <= local_dispersion_A_mm <= hi_tol):
                print(f'  Warning: measured dispersion ({local_dispersion_A_mm:.2f} A/mm) '
                      f'is outside the documented nominal range for {profile["label"]} '
                      f'({lo}-{hi} A/mm, {dispersion_tolerance_frac*100:.0f}% margin included), '
                      f'check the Fe catalog and the chamber/grating assumption.')

        # wl_work: always increasing, in the pixel space of the profile used (fwd or rev)
        wl_work    = np.polyval(coeffs, np.arange(N))
        rms        = float(np.std(np.polyval(coeffs, matched_px) - matched_wl))

        ########## Offset refinement via cross-correlation (+/-30 A) ##########
        sigma_synth = 2.0
        synth = np.zeros(N)
        for wl_cat in peaks_calib:
            synth += np.exp(-0.5 * ((wl_work - wl_cat) / sigma_synth) ** 2)

        lamp_n  = prof_norm - prof_norm.mean()
        synth_n = synth     - synth.mean()

        wl_step    = float(np.median(np.diff(wl_work)))
        max_lag_px = max(1, int(30.0 / (abs(wl_step) + 1e-10)))
        xcorr      = np.correlate(lamp_n, synth_n, mode='full')
        xcorr_win  = xcorr[N - 1 - max_lag_px : N - 1 + max_lag_px + 1]
        lag_px     = np.argmax(xcorr_win) - max_lag_px
        delta_A    = lag_px * wl_step
        if abs(delta_A) <= 30.0:
            wl_work = wl_work + delta_A

        # wl_work is increasing in the space of the profile used.
        # For use_rev=True, main.py returns mean_data[::-1] to align indices.
        return wl_work, rms, len(matched_px), use_rev, wl_lo, wl_hi

    @staticmethod
    def verify_against_balmer(wavelengths, star_flux, search_half_width_A=15.0,
                               min_depth_frac=0.03):
        """
        ANTI-ALIASING, option 4: an independent, rough
        sanity check on the wavelength calibration produced from the Fe
        lamp, this time using the star's OWN "Balmer" absorption lines
        (a well-known family of dark lines produced by hydrogen, visible
        in most stars' spectra), a completely different signal from
        the Fe lamp, coming from a different physical source and a
        different part of the plate. This function is meant to run
        AFTER fe_calibration() has already succeeded, as an after-the-
        fact check rather than part of the search itself: it needs the
        star's own light measurements (star_flux), which fe_calibration()
        never looks at.

        Why this helps catch a wrong-but-plausible ("aliased") Fe fit:
        such a fit shifts the WHOLE wavelength axis by a large amount
        (tens of Angstroms, in the cases seen during testing), it's
        not just adding a bit of noise, it's a systematic error. The
        star's real absorption features have no reason to still line up
        with their known rest wavelengths (the wavelength a line would
        have if the star weren't moving relative to us) under a
        systematically wrong axis. Meanwhile, the Fe lamp's own internal
        checks (its fit error, number of matched lines, even the
        brightness-correlation check in _search()) can all still look
        fine even when the fit is wrong. This Balmer check uses
        information the Fe fit never had access to at all, so it can
        catch a wrong fit independently of whatever caused the Fe fit to
        go wrong in the first place.

        For each Balmer line whose expected wavelength in air (see
        Redesign.utils.BALMER_LINES_AIR_A) falls within the calibrated
        range, this function looks for a local dip in brightness
        (absorption) within +/-search_half_width_A of the expected
        position. It estimates the local, undimmed brightness level
        ("continuum") crudely, as the median of the two edges of the
        search window, deliberately simple, since this is meant only
        as a sanity check, not a precise scientific measurement. A dip
        that's shallower than min_depth_frac (a fraction) of that local
        continuum level is not counted as a confident detection, which
        avoids mistaking random grain noise in the photograph for a
        "confirmed" spectral line.

        Returns (n_confirmed, n_checked, median_offset_A, std_offset_A, offsets):
            n_confirmed : how many Balmer lines show a real dip near
                          their expected position
            n_checked   : how many Balmer lines actually fall within the
                          calibrated range (n_confirmed <= n_checked)
            median_offset_A : median of (observed position - expected
                          position) across confirmed lines, or None if
                          none confirmed. A correct calibration should
                          give a small residual (a few Angstroms); some
                          non-zero offset is expected anyway, since this
                          pipeline does not correct for the star's
                          motion relative to the Sun ("heliocentric
                          velocity correction", see naroo_plate.py).
            std_offset_A : standard deviation (a measure of how spread
                          out the offsets are) of those offsets, or None
                          if none confirmed, check THIS value, not just
                          the median: a real calibration shifts every
                          line by about the same amount (due to the
                          star's radial velocity, if any), so the offsets
                          cluster tightly together (about 1 A seen on
                          a confirmed fit); a wrong-but-plausible ("aliased")
                          axis is wrong in a way that varies with
                          wavelength, so its offsets scatter widely
                          (about 7 A seen on a known bad case) even on
                          the rare occasion their MEDIAN happens to look
                          small.
            offsets     : dict {label: offset_A} for confirmed lines only
                          (ALL confirmed lines, including any excluded
                          from the median/std by the outlier-removal step
                          below, kept for transparency in diagnostics)

        median_offset_A/std_offset_A are computed from a subset of the
        offsets with outliers repeatedly removed (values more than 3
        standard deviations from the average, the same iterative
        "3-sigma clip" pattern used throughout this module and in
        geometry_process.py). This matters because a single misbehaving
        line can otherwise throw off the result, confirmed on plate
        GB1312 (an otherwise clean match of 7 out of 7 lines): the
        H-beta line alone showed a +12.8 A offset while the other 6
        lines clustered within 0.6 A of each other. Left in, that one
        line would inflate the spread enough to make a genuinely correct
        calibration look like a wrong-but-plausible one. This is
        consistent with a known property of Be-type stars (a class of
        stars this pipeline targets): their Balmer lines sometimes show
        emission or otherwise complex shapes that this simple
        depth-based detector isn't designed to center correctly, a
        real astrophysical complication for these targets, not a fluke
        to special-case away.

        This function only ever produces a WARNING-level diagnostic
        (main.py prints it but never stops processing because of it),
        the same philosophy as the dispersion-vs-expected-range check
        already in fe_calibration(): it's a signal worth weighing, not
        an automatic correction, since wrongly flagging a good
        calibration is also a real risk here (for example, a genuinely
        correct calibration on a star whose Balmer lines are weak,
        absent, or blended with something else).
        """
        from Redesign.utils import BALMER_LINES_AIR_A

        wl_lo, wl_hi = float(wavelengths.min()), float(wavelengths.max())
        offsets = {}
        n_checked = 0
        for label, lam0 in BALMER_LINES_AIR_A.items():
            if not (wl_lo + search_half_width_A <= lam0 <= wl_hi - search_half_width_A):
                continue
            n_checked += 1
            mask = (wavelengths >= lam0 - search_half_width_A) & (wavelengths <= lam0 + search_half_width_A)
            if mask.sum() < 5:
                continue
            seg_wl   = wavelengths[mask]
            seg_flux = star_flux[mask]
            edge = max(1, mask.sum() // 6)
            local_cont = float(np.median(np.concatenate([seg_flux[:edge], seg_flux[-edge:]])))
            if local_cont <= 0:
                continue
            depth = 1.0 - seg_flux / local_cont
            i_min = int(np.argmax(depth))
            if depth[i_min] < min_depth_frac:
                continue  # no significant dip, not a confident detection
            offsets[label] = float(seg_wl[i_min] - lam0)

        if not offsets:
            return 0, n_checked, None, None, {}
        off_arr = np.array(list(offsets.values()))
        # BUG FIX : looking at the median offset alone
        # missed a known bad case (a wrong-but-plausible calibration
        # that slipped through other checks), its offsets were
        # [-5.2, -1.4, +6.9, +12.4] A, which have a median (about 2.8 A)
        # small enough to pass a 5 A threshold, even though the SPREAD
        # of these values is clearly not what a real calibration looks
        # like. A genuinely correct wavelength axis shifts every Balmer
        # line by roughly the same amount (reflecting the star's own
        # motion toward or away from us, which affects all its lines
        # equally), so the offsets should cluster tightly together
        # (standard deviation around 1 A was seen on a confirmed-good
        # fit). A wrong-but-plausible axis, by contrast, is wrong by a
        # different amount at different wavelengths, so its offsets are
        # scattered widely (standard deviation around 7 A on that same
        # bad case), even in the rare case where the median happens to
        # look small. So we report the spread (std_offset_A) too, so the
        # caller can check for scatter, not just the average level.
        #
        # Outliers are removed (3-sigma clip, i.e. repeatedly dropping
        # points more than 3 standard deviations from the average)
        # before computing the median/std, using the same pattern as
        # _search()'s outlier removal and gaussien_rectification
        # elsewhere in this codebase. This was needed because of a case
        # confirmed on plate GB1312 (otherwise a clean match of 7 out of
        # 7 lines): the H-beta line alone showed a +12.8 A offset while
        # the other 6 lines clustered within 0.6 A of each other, which
        # was enough to inflate the spread and make this genuinely good
        # calibration look like a bad one. The real cause is that this
        # simple depth-based detector isn't built to correctly locate a
        # line that shows emission or another complex shape (plausible
        # for a Be star's Balmer lines), one such misbehaving line
        # shouldn't be allowed to swing the verdict for the other six.
        #
        # We use a "MAD-based" measure of spread rather than the plain
        # standard deviation for the outlier check itself. ("MAD" =
        # median absolute deviation, a way of measuring spread that is
        # much less thrown off by a single extreme value than the
        # regular standard deviation is.) This matters because with as
        # few as 4-7 data points, a single dominant outlier (exactly the
        # GB1312/H-beta case above) also inflates the plain standard
        # deviation enough that it can no longer be detected by its own
        # 3-sigma test, this was verified directly: using the plain
        # standard deviation for clipping left H-beta's +12.8 A offset
        # in, since 3 times the plain standard deviation was already
        # over 13 A on that sample. MAD is far less sensitive to the
        # very outlier it's supposed to catch, the same robust-spread
        # approach used by main.py's _sigma_clip_ref.
        clip_arr = off_arr.copy()
        for _ in range(3):
            if len(clip_arr) < 3:
                break
            med = float(np.median(clip_arr))
            mad = float(np.median(np.abs(clip_arr - med)))
            sig = mad * 1.4826
            if sig <= 1e-6:
                break
            keep = np.abs(clip_arr - med) < 3.0 * sig
            if keep.all() or keep.sum() < 3:
                break
            clip_arr = clip_arr[keep]
        std_offset    = float(np.std(clip_arr)) if len(clip_arr) >= 2 else 0.0
        median_offset = float(np.median(clip_arr))
        return len(offsets), n_checked, median_offset, std_offset, offsets

    @staticmethod
    def _select_dispersion_degree(matched_px, matched_wl, max_degree=3):
        """
        Chooses the degree of the pixel-to-wavelength polynomial (1 for
        a straight line, higher for a curve) using "leave-one-out
        cross-validation" instead of always assuming a straight line,
        a prism-based spectrograph has a naturally curved relationship
        between pixel and wavelength that a straight line just can't
        capture. This uses the same reasoning as
        IntensityCalibration._select_curve_model: measuring the fit
        error on the same points used to build the fit always favors
        the highest degree available (more free parameters can always
        match the training data more closely), so the only fair way to
        compare degrees is to check how well each one predicts a point
        it wasn't allowed to see.

        Falls back to a straight line (degree 1) if there aren't enough
        points to properly validate anything higher, we don't want to
        pick a more complex curve than the data can actually justify.
        """
        n = len(matched_px)
        # Require 3 extra points beyond the bare minimum needed to fit a
        # curve of this degree, so the leave-one-out test still means
        # something statistically, otherwise we'd be validating a fit
        # against just 1 spare point while using all the rest to build
        # the curve.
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
                    c = np.polyfit(matched_px[mask], matched_wl[mask], degree)
                except Exception:
                    continue
                pred = np.polyval(c, matched_px[i])
                sq_errs.append((pred - matched_wl[i]) ** 2)
            if len(sq_errs) == n:  # all folds converged, fair comparison
                rmse = float(np.sqrt(np.mean(sq_errs)))
                if rmse < best_rmse:
                    best_rmse, best_degree = rmse, degree
        return best_degree

    @staticmethod
    def _saturated_peak_mask(norm, peaks_px, flat_frac=0.01, min_flat_width=3,
                              min_level=0.8):
        """
        Flags peaks that are "clipped" or "saturated", meaning the
        true peak was brighter than the sensor or photographic emulsion
        could record, so its recorded brightness got capped at some
        maximum value. A normal, well-behaved peak (bell-shaped, like a
        Gaussian curve) has a single sharp maximum, but a saturated line
        instead flattens out into a plateau: several nearly-identical
        brightness samples in a row at the top, because the true peak
        shape got cut off. A plateau doesn't have a clearly defined
        center the way a real, sharp maximum does, so the parabola-based
        refinement used elsewhere in this file would place it poorly.
        We therefore drop these peaks BEFORE the search step and the
        matching, instead of letting a biased, poorly-defined position
        skew the pixel-to-wavelength fit.

        `norm` is already rescaled to the range [0, 1] (0 = the
        profile's minimum, 1 = its own maximum), so a plateau only
        counts as saturation if it's near that top value (min_level).
        Without that restriction, a weak, broad peak, one that curves
        gently, so its neighboring sample values are also close to each
        other in absolute terms, would get mistaken for saturation.
        This was observed on plate GB1303: the peaks it wrongly flagged
        as saturated only reached brightness levels of about 0.08-0.15,
        nowhere near the profile's actual maximum (about 1.0), whereas a
        genuinely bright/saturated peak has to sit close to that ceiling.

        Returns a bool mask (True = saturated peak, to exclude).
        """
        n = len(norm)
        is_saturated = np.zeros(len(peaks_px), dtype=bool)
        for i, p in enumerate(peaks_px):
            peak_val = norm[p]
            if peak_val < min_level:
                continue
            flat_width = 1
            j = p + 1
            while j < n and abs(norm[j] - peak_val) < flat_frac:
                flat_width += 1
                j += 1
            j = p - 1
            while j >= 0 and abs(norm[j] - peak_val) < flat_frac:
                flat_width += 1
                j -= 1
            if flat_width >= min_flat_width:
                is_saturated[i] = True
        return is_saturated

    @staticmethod
    def _refine_peaks_parabolic(norm, peaks_px):
        """
        Refines each peak's integer position (from find_peaks) via
        parabolic interpolation on the 3 samples around the maximum:
        delta = 0.5*(y[-1]-y[+1]) / (y[-1] - 2*y[0] + y[+1])
        Returns a float array (sub-pixel position) of the same length.
        """
        refined = peaks_px.astype(float).copy()
        n = len(norm)
        for i, p in enumerate(peaks_px):
            if 1 <= p < n - 1:
                y0, y1, y2 = norm[p - 1], norm[p], norm[p + 1]
                denom = y0 - 2.0 * y1 + y2
                if abs(denom) > 1e-9:
                    delta = 0.5 * (y0 - y2) / denom
                    if abs(delta) < 1.0:
                        refined[i] = p + delta
        return refined

    def remove_peaks( self , signal , peaks ):
        """
        remove peaks from a signal
        """
        peakless_signal = signal.copy()
        for peak in peaks:
            first = peak

            # Left safety: validate the index before reading
            peak , old = first - 2 , first - 1
            while peak > 0 and peakless_signal[ peak ] <= peakless_signal[ old ]:
                old   = peak
                peak -= 1
            peakless_signal[ peak : first ] = peakless_signal[ peak ] * np.ones( first - peak )

            # Right safety: validate the index before reading
            peak , old = first + 2 , first + 1
            while peak < len( peakless_signal ) - 1 and peakless_signal[ peak ] <= peakless_signal[ old ]:
                old   = peak
                peak += 1
            peakless_signal[ first : peak ] = peakless_signal[ peak ] * np.ones( peak - first )

        return sig.medfilt( peakless_signal , 111 )


    def get_extremities( self , signal , peaks ):
        """
        Guesses where the useful part of the spectrum actually starts
        and ends, using known landmarks: near the start, there should be
        a peak close to 3810 A; a similar landmark is used to find the
        end. This only works for a mercury (Hg) lamp, the one this
        calibration currently assumes, a different lamp would need
        different landmark wavelengths.
        """
        peaks_inside , i = [ 0 , 0 ] , 0
        half_len = len( signal ) // 2
        argmin           = np.argmin( signal[ : half_len ] )
        argmax           = np.argmax( signal[ : half_len ] )

        # Strict attempt to find the origin
        peaks_inside = np.where(
            (peaks > argmax) & (peaks < argmin)
        )[0]

        if len( peaks_inside ) == 0:
            # If the strict condition fails, take the first peak of the plate's first quarter
            left_peaks = np.where(peaks < len(signal) // 4)[0]
            if len(left_peaks) > 0:
                first_peak = left_peaks[0]
            else:
                first_peak = 0  # absolute first peak by default
        else:
            # Keep the index into 'peaks', not the pixel value itself
            first_peak = peaks_inside[0]

        # The next peak after this minimum, near the end of the spectrum,
        # is expected to be the 5079 A line, but only for a mercury (Hg)
        # lamp, which is what this calibration currently assumes. If a
        # different lamp is used, this expected wavelength no longer holds.
        argmin_1 = np.argmin(
            signal[
                half_len :
                - int( 0.1 * half_len )
            ] # not at the end
        ) + half_len

        peaks_inside = np.where(
            argmin_1 < peaks,
        )[0]

        if len( peaks_inside ) == 0:
            # --- RIGHT-SIDE FALLBACK STRATEGY ---
            # If no peak follows the theoretical minimum, take the last detected peak
            last_peak = len(peaks) - 1
        else:
            last_peak = peaks_inside[0]

        return ( first_peak , last_peak )


    def only_keep_calib( self, peaks_data , peaks_calib ):

        """
        only keep data peaks corresponding to calibration
        """
        diff_calib  = ( peaks_calib[ 1 : ] - peaks_calib[ : -1 ] ).astype( float )
        diff_calib  /= np.sum( diff_calib )

        diff_data  = ( peaks_data[ 1 : ] - peaks_data[ : -1 ] ).astype( float )
        diff_data /= np.sum( diff_data )

        peaks = [ -1 ]
        for i in range( len( diff_calib ) ):
            good , sum_ = -1 , 0
            for j in range( peaks[ - 1 ] + 1 , len( diff_data ) ):
                sum_ += diff_data[ j ]
                # Widened to 0.005 to absorb the plates' geometric variations
                if sum_ - diff_calib[ i ] >   0.005:
                    raise Exception( 'reference peak not found' )
                if sum_ - diff_calib[ i ] > - 0.005:
                    good = j
                    break
            if good == -1:
                raise Exception( 'reference peak not found and not exceeded' )
            peaks.append( good )
        peaks.append( peaks[-1] + 1 ) # append the last peak

        return np.array(
            [ peaks_data[ i ] for i in peaks[ 1 : ] ],
            dtype = int,
        )
