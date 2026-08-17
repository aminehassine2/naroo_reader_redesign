"""
Process the ETA plate and save the resulting intensity calibration for
later use.

The ETA plate is a calibration plate exposed through a "sensitometric
wedge": a filter made of a series of steps with known, increasing
optical density (i.e. known, increasing light-blocking strength). By
seeing how each step comes out on the plate, we can work out how to
convert the plate's raw pixel brightness into a physically meaningful
light intensity, that conversion is the "intensity calibration".

Usage:
    python -m Redesign.build_eta <eta_plate.fits> -w <OHP_Fe.calib> -o <eta_calibration> [-v]

The resulting calibration file (-o) is then passed to Redesign/main.py via -i:
    python -m Redesign.main plate.fits -w OHP_Fe.calib -i eta_calibration -o spectrum.fits

Every build automatically saves 3 diagnostic PNG images next to -o
(<output>_curves.png, <output>_staircase.png, <output>_steps.png) so the
result can be checked visually, pass --no-plot to skip them.
"""

import argparse
from astropy.io import fits
from Redesign.intensity_calibration import IntensityCalibration


def parse_args():
    p = argparse.ArgumentParser(description='Build NAROO ETA calibration')
    p.add_argument('eta_fits',           help='ETA FITS plate')
    p.add_argument('-w', '--wavelength', required=True,
                   help='Fe catalog for wavelength calibration (OHP_Fe.calib)')
    p.add_argument('-o', '--output',     required=True,
                   help='Output file (shelve, no extension)')
    p.add_argument('-v', '--verbose',    action='store_true')
    p.add_argument('--calib-min', type=float, default=3300.0, metavar='A',
                   help="Blue bound of the calibration catalog in A (default: 3300)")
    p.add_argument('--calib-max', type=float, default=5100.0, metavar='A',
                   help="Red bound of the calibration catalog in A (default: 5100)")
    p.add_argument('--expected-peaks', type=int, default=90, metavar='N',
                   help="Expected number of lines on a healthy lamp band "
                        "(default: 90, calibrated for an Fe lamp)")
    # All three diagnostic plots (curves, staircase, and per-step-vs-
    # wavelength) are saved automatically after every build, see main().
    # These flags only let you change where the files are saved, or also
    # pop up an interactive window in addition to (or instead of) the
    # automatic save.
    p.add_argument('--no-plot', action='store_true',
                   help="Skip the automatic diagnostic plots (curves/staircase/steps).")
    p.add_argument('--plot', action='store_true',
                   help="Also display the staircase steps and fitted H&D curve "
                        "interactively (in addition to the automatic save).")
    p.add_argument('--save-plot', default=None, metavar='PNG',
                   help="Save the curves plot to this path instead of the automatic default.")
    p.add_argument('--plot-staircase', action='store_true',
                   help="Also display the raw profile / sampled steps interactively.")
    p.add_argument('--save-plot-staircase', default=None, metavar='PNG',
                   help="Save the staircase plot to this path instead of the automatic default.")
    p.add_argument('--plot-steps', action='store_true',
                   help="Also display the per-step-vs-wavelength plot (Jacques' "
                        "page-3 method) interactively.")
    p.add_argument('--save-plot-steps', default=None, metavar='PNG',
                   help="Save the step-curves plot to this path instead of the automatic default.")
    return p.parse_args()


def main():
    args = parse_args()

    # BUG FIX : this code used to never read the plate's actual pixel
    # size from its file. That meant IntensityCalibration.build() always
    # fell back to its hardcoded default of 6.5 micrometers, no matter
    # what the ETA plate's real XPIXSZ header value was, quietly
    # disagreeing with main.py's own inline ETA-handling code, which does
    # correctly use the star plate's real pixel size (xpixsz). Fix: read
    # the pixel size straight from the ETA FITS header here as well
    # (falling back to the same 6.5 um default as naroo_plate.py if the
    # header does not have it).
    xpixsz_um = float(fits.getheader(args.eta_fits).get('XPIXSZ', 6.5))
    if args.verbose:
        print(f'  Pixel size: {xpixsz_um} um')

    cal = IntensityCalibration(args.eta_fits, calib_file=args.wavelength)
    cal.build(xpixsz_um=xpixsz_um, verbose=args.verbose, calib_min_A=args.calib_min,
              calib_max_A=args.calib_max, expected_peaks=args.expected_peaks)
    cal.save(args.output)

    print(f'ETA saved: {args.output}')

    # These diagnostic plots are saved automatically on every build (you
    # can opt out with --no-plot). Generating them barely adds any time
    # compared to build() itself, and a bad calibration, e.g. a wrong
    # wavelength range, a defect on the plate, or a fit that fails to
    # converge on a sensible answer ("degenerate fit"), is much easier
    # to spot by looking at a plot than by re-running the command with
    # --plot by hand after the fact.
    if not args.no_plot:
        curves_path    = args.save_plot           or f'{args.output}_curves.png'
        staircase_path = args.save_plot_staircase or f'{args.output}_staircase.png'
        steps_path     = args.save_plot_steps      or f'{args.output}_steps.png'

        cal.plot_curves(save_path=curves_path)
        cal.plot_staircase(expected_peaks=args.expected_peaks, save_path=staircase_path)
        cal.plot_step_curves(save_path=steps_path)

        # --plot/--plot-staircase/--plot-steps ask for an interactive
        # window ON TOP of the automatic save above.
        if args.plot:
            cal.plot_curves()
        if args.plot_staircase:
            cal.plot_staircase(expected_peaks=args.expected_peaks)
        if args.plot_steps:
            cal.plot_step_curves()


if __name__ == '__main__':
    main()
