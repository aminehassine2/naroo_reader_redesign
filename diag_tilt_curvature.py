"""
This script checks whether the plate's tilt-correction angle actually
changes along y (the vertical direction on the plate), i.e. whether the
tilt has some curvature to it instead of being one fixed angle everywhere.

This is a diagnostic/reporting tool only. The actual measurement logic
(sub-pixel correlation, sub-slices, 3-sigma outlier rejection, a way of
discarding data points that sit unusually far from the trend, using 3
standard deviations as the cutoff, and choosing the best polynomial
degree via leave-one-out cross-validation, a technique that tests a fit
by repeatedly leaving one data point out and checking how well the fit
predicts it) now lives in GeometryProcess (_measure_shift,
_band_sub_slices, _sigma_clip_linear, _select_curvature_degree,
measure_local_tilt), so the production pipeline (main.py) can reuse it
directly, nothing here duplicates that logic. What this script adds on
top is diagnostic-only extras: a statistical-significance check via
bootstrap resampling (repeatedly resampling the data to estimate
uncertainty), an F-test (a statistical test comparing two model fits),
an x-dependence check, a direct check against sub-bands of the star's
own spectrum, and plotting.

What we're testing: GeometryProcess.lamp_tilt_correction assumes the
whole plate can be corrected with a single RIGID rotation (one fixed
angle for the entire plate), calculated from one overall shift measured
between the top and bottom calibration-lamp bands (reference light
exposed on the plate alongside the star, used to measure and correct
geometric distortion). If the real tilt actually varies with y (a known
optical distortion in spectrographs, sometimes called field curvature or
"smile", where the tilt angle isn't constant across the field), that
assumption is wrong and needs to be checked.

Usage:
    python -m Redesign.diag_tilt_curvature <plate.fits> [options]
"""

import argparse
import numpy as np

from Redesign.geometry_process import GeometryProcess


def parse_args():
    p = argparse.ArgumentParser(
        description='Diagnostic of the y-dependent curvature of the plate tilt (measurement only)'
    )
    p.add_argument('filename', help='Plate FITS file')
    p.add_argument('-v', '--verbose', action='store_true')
    p.add_argument('--expected-peaks', type=int, default=90, metavar='N')
    p.add_argument('--n-slices', type=int, default=18, metavar='N',
                   help='Total number of sub-slices (split between the two bands)')
    p.add_argument('--max-degree', type=int, default=2, metavar='D')
    p.add_argument('--confidence-threshold', type=float, default=3.0, metavar='R')
    p.add_argument('--n-bootstrap', type=int, default=500, metavar='N')
    p.add_argument('--gap-split-fracs', default='0.25,0.35,0.5', metavar='F1,F2,...')
    p.add_argument('--ymin', type=int, default=None)
    p.add_argument('--ymax', type=int, default=None)
    p.add_argument('--xmin', type=int, default=None)
    p.add_argument('--xmax', type=int, default=None)
    p.add_argument('--save-plot', default=None, metavar='PNG')
    return p.parse_args()


# ---------------------------------------------------------------------------
# Extra statistical checks. These are diagnostic-only, the production
# function measure_local_tilt doesn't need any of them (see its
# docstring for details).
# ---------------------------------------------------------------------------

def nested_f_test(y, shift, degree_low=1, degree_high=2):
    """Nested F-test: compares how well a low-degree polynomial fit and
    a higher-degree polynomial fit match the data, by comparing their
    residual sum of squared errors (RSS(degree_low) vs RSS(degree_high)),
    to check whether the extra degree meaningfully improves the fit."""
    n = len(y)
    try:
        c_low = np.polyfit(y, shift, degree_low)
        c_high = np.polyfit(y, shift, degree_high)
    except Exception:
        return None
    rss_low = float(np.sum((shift - np.polyval(c_low, y)) ** 2))
    rss_high = float(np.sum((shift - np.polyval(c_high, y)) ** 2))
    df1 = degree_high - degree_low
    df2 = n - (degree_high + 1)
    if df2 <= 0 or rss_high <= 0:
        return None
    f_stat = ((rss_low - rss_high) / df1) / (rss_high / df2)
    return f_stat, rss_low, rss_high


def bootstrap_quadratic_ci(y, shift, n_bootstrap=500, seed=0):
    """Bootstrap confidence interval: repeatedly resample the data points
    with replacement (bootstrapping, simulating many alternate versions
    of the dataset to estimate uncertainty) and fit a degree-2 (quadratic)
    polynomial to each resampled draw.
    Returns (ci_quad_coef, ci_total_curvature_deg): the 2.5-97.5
    percentile range (i.e. a 95% confidence interval) for the quadratic
    coefficient and for the total curvature, in degrees."""
    rng = np.random.default_rng(seed)
    n = len(y)
    quad_coefs = []
    total_curv_deg = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, n)
        y_b, s_b = y[idx], shift[idx]
        if len(np.unique(y_b)) < 4:
            continue
        try:
            c = np.polyfit(y_b, s_b, 2)
        except Exception:
            continue
        quad_coefs.append(c[0])
        slope_at = lambda yy: 2 * c[0] * yy + c[1]
        d_slope = slope_at(y.max()) - slope_at(y.min())
        total_curv_deg.append(np.degrees(np.arctan(d_slope)))
    if not quad_coefs:
        return None, None
    quad_coefs = np.array(quad_coefs)
    total_curv_deg = np.array(total_curv_deg)
    return (
        (np.percentile(quad_coefs, 2.5), np.percentile(quad_coefs, 97.5)),
        (np.percentile(total_curv_deg, 2.5), np.percentile(total_curv_deg, 97.5)),
    )


# ---------------------------------------------------------------------------
# Main program
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    gap_fracs = [float(f) for f in args.gap_split_fracs.split(',')]

    gp = GeometryProcess(args.filename)
    gp.load_data()
    data = gp.get_data()
    obs_id = str(gp.get_header().get('OBS_ID', 'plate'))

    _, _, _, border = gp.plate_clipping()

    # Same convention as main.py (around line 159): the ymin/ymax/xmin/
    # xmax arguments override isolation_spectrum's own AUTOMATIC
    # detection of the region to use, not the border computed by
    # plate_clipping. This override is needed on some plates (e.g.
    # W03492) where the automatic x-range detection breaks down: the
    # near_value function locks onto a threshold value that is nearly
    # degenerate (barely distinguishes anything), and ends up returning
    # an x range that is almost zero pixels wide. That's a pre-existing
    # bug in isolation_spectrum itself; fixing it there is out of scope
    # for this script.
    _, spectrum = gp.isolation_spectrum(
        border, ymin=args.ymin, ymax=args.ymax, xmin=args.xmin, xmax=args.xmax
    )
    _, calibrations = gp.isolation_lamp_of_calibration(
        spectrum, border, args.expected_peaks
    )
    top, down = calibrations['top'], calibrations['down']

    x_min = max(int(top['x']['min']), int(down['x']['min']))
    x_max = min(int(top['x']['max']), int(down['x']['max']))
    if x_max - x_min < 100:
        raise ValueError('Insufficient x overlap between the two lamp bands.')

    if args.verbose:
        print(f'[Diag] {obs_id}: top band y={top["y"]}  bottom band y={down["y"]}')
        print(f'[Diag] x overlap=[{x_min}, {x_max}]')

    n_sub_per_band = max(2, args.n_slices // 2)
    top_slices = GeometryProcess._band_sub_slices(
        data, int(top['y']['min']), int(top['y']['max']), n_sub_per_band, x_min, x_max
    )
    down_slices = GeometryProcess._band_sub_slices(
        data, int(down['y']['min']), int(down['y']['max']), n_sub_per_band, x_min, x_max
    )
    all_slices = top_slices + down_slices  # sorted by increasing y (top comes before down)

    ref_y, ref_profile = top_slices[-1]  # band edge closest to the central
    # gap (the empty region between the two lamp bands, where the star's
    # own spectrum sits)

    if args.verbose:
        print(f'[Diag] reference: y={ref_y:.1f} (band edge on the gap side)')

    y_pts, shift_pts = [], []
    for yc, prof in all_slices:
        if yc == ref_y:
            continue
        lag, ratio = GeometryProcess._measure_shift(ref_profile, prof)
        keep = ratio >= args.confidence_threshold
        if args.verbose:
            flag = 'OK' if keep else 'REJECTED (low confidence)'
            print(f'[Diag]   y={yc:8.1f}  lag={lag:+7.3f} px  ratio={ratio:7.1f}  {flag}')
        if keep:
            y_pts.append(yc)
            shift_pts.append(lag)

    y_pts = np.array(y_pts)
    shift_pts = np.array(shift_pts)

    if len(y_pts) < 6:
        print(f'[Diag] {obs_id}: not enough reliable sub-slices '
              f'({len(y_pts)}) to conclude, aborting.')
        return

    order = np.argsort(y_pts)
    y_pts, shift_pts = y_pts[order], shift_pts[order]

    n_before_clip = len(y_pts)
    y_pts, shift_pts = GeometryProcess._sigma_clip_linear(y_pts, shift_pts)

    print(f'\n=== {obs_id}: characterization of the y-dependent curvature ===')
    print(f'Sub-slices kept: {len(y_pts)} / {len(all_slices) - 1} '
          f'({n_before_clip - len(y_pts)} discarded by post-confidence 3-sigma rejection)')

    degree = GeometryProcess._select_curvature_degree(y_pts, shift_pts, args.max_degree)
    print(f'Degree chosen by LOO-CV: {degree}')

    f_result = nested_f_test(y_pts, shift_pts, 1, min(2, args.max_degree))
    if f_result:
        f_stat, rss1, rss2 = f_result
        print(f'Nested F-test (degree 1 vs 2): F={f_stat:.2f}  '
              f'RSS1={rss1:.4f}  RSS2={rss2:.4f}')

    ci_quad, ci_curv = bootstrap_quadratic_ci(y_pts, shift_pts, args.n_bootstrap)
    if ci_quad is not None:
        significant = not (ci_quad[0] <= 0 <= ci_quad[1])
        print(f'Bootstrap ({args.n_bootstrap} draws) quadratic coef.: '
              f'[{ci_quad[0]:.3e}, {ci_quad[1]:.3e}]  '
              f'{"SIGNIFICANT (excludes 0)" if significant else "not significant (includes 0)"}')
        print(f'Bootstrap total curvature (top-bottom), degrees: '
              f'[{ci_curv[0]:.4f}, {ci_curv[1]:.4f}]')

    # Extrapolate the fitted curve into the "gap" (the stellar spectrum
    # window) and compare that prediction to a direct measurement taken
    # from sub-bands of the spectrum itself.
    coeffs = np.polyfit(y_pts, shift_pts, degree)
    y_star_min, y_star_max = int(spectrum['y']['min']), int(spectrum['y']['max'])
    y_star_mid = (y_star_min + y_star_max) / 2.0
    # We want the LOCAL slope at this exact point, the derivative of
    # the fitted polynomial, i.e. the slope of the tangent line at
    # y_star_mid, not the secant slope shift_pred/(y_star_mid-ref_y).
    # A secant is the slope of the straight line connecting two points
    # on a curve; using it here would give a biased (systematically
    # wrong) answer because our fit is curved, not a straight line. See
    # the comment in GeometryProcess.measure_local_tilt for more detail.
    slope_local = np.polyval(np.polyder(coeffs), y_star_mid)
    angle_pred = -np.degrees(np.arctan(slope_local))
    in_range = y_pts.min() <= y_star_mid <= y_pts.max()
    print(f'Model extrapolation (degree {degree}) at the center of the gap '
          f'(y={y_star_mid:.1f}): predicted_local_angle = {angle_pred:+.4f} deg'
          f'{"" if in_range else "  *** OUTSIDE MEASURED RANGE, unreliable extrapolation ***"}')

    print('Direct measurement via sub-bands of the stellar spectrum (independent check):')
    for frac in gap_fracs:
        h = int((y_star_max - y_star_min) * frac)
        if h < 2:
            continue
        top_star = np.mean(data[y_star_min:y_star_min + h, x_min:x_max], axis=0).astype(np.float64)
        down_star = np.mean(data[y_star_max - h:y_star_max, x_min:x_max], axis=0).astype(np.float64)
        lag, ratio = GeometryProcess._measure_shift(top_star, down_star)
        y_top_c = y_star_min + h / 2.0
        y_down_c = (y_star_max - h) + h / 2.0
        dy = y_down_c - y_top_c
        angle = -np.degrees(np.arctan(lag / dy)) if dy != 0 else float('nan')
        # ratio<0 means the best match found is itself a negative
        # correlation (anti-correlation, i.e. the two profiles tend to
        # move in opposite directions) rather than a positive one, and
        # that anti-correlation dominates the whole search window. In
        # that case the measured lag (pixel shift) doesn't correspond to
        # anything physically meaningful. That's a different problem
        # from simply having low confidence.
        note = '  *** anti-correlation, measurement not interpretable ***' if ratio < 0 else ''
        print(f'  frac={frac:.2f}  dy={dy:6.1f}  lag={lag:+.3f} px  '
              f'ratio={ratio:6.1f}  angle={angle:+.4f} deg{note}')

    # Check 1: does the effect depend on x (horizontal position)?
    # Compare the "blue" half vs the "red" half of the shared x range
    # ("blue"/"red" here just label the two halves of the wavelength
    # range, by loose analogy with visible light: shorter wavelengths on
    # one side, longer on the other).
    x_mid = (x_min + x_max) // 2
    print('x-dependence check (optical aberration expected stable, '
          'differential vignetting would show a variation):')
    for label, (xa, xb) in (('blue', (x_min, x_mid)), ('red', (x_mid, x_max))):
        y_h, s_h = [], []
        for yc, prof in all_slices:
            if yc == ref_y:
                continue
            ref_sub = ref_profile[xa - x_min:xb - x_min]
            prof_sub = prof[xa - x_min:xb - x_min]
            lag, ratio = GeometryProcess._measure_shift(ref_sub, prof_sub)
            if ratio >= args.confidence_threshold:
                y_h.append(yc)
                s_h.append(lag)
        y_h, s_h = GeometryProcess._sigma_clip_linear(y_h, s_h, min_keep=4)
        if len(y_h) >= 4:
            c_h = np.polyfit(y_h, s_h, 1)
            print(f'  {label} (x=[{xa},{xb}]): linear slope = {c_h[0]:.5f} px/px  '
                  f'(n={len(y_h)})')
        else:
            print(f'  {label} (x=[{xa},{xb}]): not enough reliable points')

    print(f'[Diag] y relative to the band (useful to compare several plates): '
          f'top_slices y in [{top_slices[0][0]:.0f}, {top_slices[-1][0]:.0f}] (relative to top band), '
          f'down_slices y in [{down_slices[0][0]:.0f}, {down_slices[-1][0]:.0f}] (absolute FITS)')

    if args.save_plot or args.verbose:
        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=(9, 5))
            ax.scatter(y_pts, shift_pts, s=20, label='sub-slices (kept)')
            y_line = np.linspace(y_pts.min(), y_pts.max(), 200)
            ax.plot(y_line, np.polyval(coeffs, y_line), 'r-',
                    label=f'degree {degree} fit')
            ax.axvspan(y_star_min, y_star_max, color='gray', alpha=0.2, label='gap (stellar spectrum)')
            ax.set_xlabel('y (px, FITS)')
            ax.set_ylabel(f'shift vs reference (y={ref_y:.0f}) [px]')
            ax.set_title(f'{obs_id}: shift vs y (tilt curvature)')
            ax.legend(fontsize=8)
            out_path = args.save_plot or f'diag_tilt_curvature_{obs_id}.png'
            fig.savefig(out_path, dpi=150)
            print(f'[Diag] Plot saved: {out_path}')
        except Exception as e:
            print(f'[Diag] Plot error: {e}')


if __name__ == '__main__':
    main()
