"""
Average several 1D spectra stored as FITS files.

FITS (Flexible Image Transport System) is the standard file format used
in astronomy for images and spectra. Here each input file holds one
spectrum, i.e. a 1D array of brightness ("flux") values measured across
a range of wavelengths.

Usage:
    python -m Redesign.average_spectra spectrum1.fits spectrum2.fits ... -o average.fits
    python -m Redesign.average_spectra *.fits -o average.fits
"""

import argparse
import pathlib
import numpy as np
from astropy.io import fits
from scipy.interpolate import interp1d


########## Arguments ##########

def parse_args():
    p = argparse.ArgumentParser(description='Average 1D FITS spectra')
    p.add_argument('inputs', nargs='+', help='1D FITS files to average')
    p.add_argument('-o', '--output', default=None,
                   help='Output FITS file (default: average.fits next to the first file)')
    p.add_argument('-v', '--verbose', action='store_true')
    return p.parse_args()


########## Loading ##########

def load_spectrum(path):
    """Load a 1D or 2D (flattened to 1D) FITS spectrum and return
    (wavelengths, flux, header, calibrated)."""
    with fits.open(path) as hdul:
        for hdu in hdul:
            if hdu.data is None:
                continue
            d = hdu.data.squeeze().astype(float)
            # Accept 1D directly or flattened 2D (e.g. shape (1, N))
            if d.ndim == 2:
                d = d.mean(axis=0)   # average the rows if 2D
            if d.ndim != 1:
                continue

            h      = hdu.header
            n      = len(d)
            crval1 = float(h.get('CRVAL1', 0.0))
            cdelt1 = float(h.get('CDELT1', h.get('CD1_1', 1.0)))
            crpix1 = float(h.get('CRPIX1', 1.0))
            wl     = crval1 + (np.arange(n) - (crpix1 - 1)) * cdelt1

            # BUG FIX : whether a spectrum is really wavelength-calibrated
            # must be decided by checking the FITS header itself, are the
            # CRVAL1 and CDELT1 keywords genuinely present, rather than just
            # sitting at their default values? It must NOT be guessed from
            # the numeric range of the wl array built just above, because
            # that check can be fooled: an uncalibrated file has CRVAL1/
            # CDELT1 default to 0.0/1.0, so wl still comes out as
            # [0, 1, 2, ..., n-1]. That array is neither "all zero" nor
            # "small", so the old range-based check used to accept it as if
            # it were real wavelength data running from 0 to n Angstroms.
            calibrated = 'CRVAL1' in h and 'CDELT1' in h and not (crval1 == 0.0 and cdelt1 == 1.0)

            # Convert to Angstroms if needed
            cunit = str(h.get('CUNIT1', '')).lower()
            if 'nm' in cunit:
                wl *= 10.0
            elif np.median(np.abs(wl)) < 1e-4 and np.any(wl != 0):
                wl *= 1e10

            # If the FITS file has a WAVELENGTH extension (a table giving
            # the actual wavelength for every pixel, written by the
            # save_spectrum function in naroo_plate.py), use it instead of
            # the wl array reconstructed above from CRVAL1/CDELT1/CRPIX1.
            # That reconstruction assumes wavelength changes in a straight
            # line from one pixel to the next, which is only a best-effort
            # approximation whenever the pipeline's real pixel-to-
            # wavelength relationship ("dispersion fit") was actually
            # curved rather than straight (a degree-2 or degree-3
            # polynomial).
            if 'WAVELENGTH' in hdul and len(hdul['WAVELENGTH'].data) == n:
                wl = np.asarray(hdul['WAVELENGTH'].data, dtype=float)
                calibrated = True

            return wl, d, h, calibrated

    raise ValueError(f'{pathlib.Path(path).name}: no valid spectrum found')


########## Main program ##########

def main():
    args   = parse_args()
    paths  = [pathlib.Path(p) for p in args.inputs]

    wavelengths_list, flux_list, headers, calibrated_list = [], [], [], []

    for p in paths:
        try:
            wl, fl, h, calibrated = load_spectrum(p)
            wavelengths_list.append(wl)
            flux_list.append(fl)
            headers.append(h)
            calibrated_list.append(calibrated)
            if args.verbose:
                print(f'  Loaded: {p.name}  {len(fl)} px  '
                      f'{wl[0]:.1f}-{wl[-1]:.1f} A'
                      + ('' if calibrated else '  (no wavelength calibration, pixel indices)'))
        except Exception as e:
            print(f'  Skipped: {p.name}')
            print(f'    Reason: {type(e).__name__}: {e}')

    if not flux_list:
        print('ERROR: no valid spectrum.')
        return

    # Mixing calibrated and uncalibrated spectra would make the shared
    # wavelength grid built below meaningless: overlapping a real
    # wavelength range (in Angstroms) with a raw pixel-index range does
    # not correspond to anything physical. So reject the whole batch
    # here instead of silently averaging together numbers that don't
    # mean the same thing ("apples with oranges").
    if len(set(calibrated_list)) > 1:
        print('ERROR: mixed batch, some inputs are wavelength-calibrated and '
              'others are not (pixel-index only). Average only spectra that are '
              'all calibrated or all uncalibrated.')
        for p, c in zip(paths, calibrated_list):
            print(f'    {p.name}: {"calibrated" if c else "NOT calibrated"}')
        return
    all_calibrated = calibrated_list[0]

    ########## Common wavelength grid ##########
    # Interpolate all spectra onto a common grid
    wl_min  = max(wl[0]  for wl in wavelengths_list)
    wl_max  = min(wl[-1] for wl in wavelengths_list)
    n_pts   = max(len(f) for f in flux_list)
    wl_grid = np.linspace(wl_min, wl_max, n_pts)

    if args.verbose:
        print(f'\nCommon grid: {wl_min:.1f}-{wl_max:.1f} A  ({n_pts} pts)')

    resampled = []
    for wl, fl in zip(wavelengths_list, flux_list):
        if not all_calibrated:
            # No wavelength calibration -> use the pixels directly
            resampled.append(fl[:n_pts] if len(fl) >= n_pts else
                             np.interp(np.arange(n_pts), np.arange(len(fl)), fl))
        else:
            f_interp = interp1d(wl, fl, bounds_error=False,
                                fill_value=(fl[0], fl[-1]))
            resampled.append(f_interp(wl_grid))

    ########## Average ##########
    stack   = np.stack(resampled, axis=0)
    moyenne = np.mean(stack, axis=0)

    print(f'\nAverage of {len(resampled)} spectrum/spectra, {len(moyenne)} pixels')

    ########## Saving ##########
    if args.output:
        output = pathlib.Path(args.output)
    else:
        output = paths[0].parent / f'{paths[0].parent.name}_moyenne.fits'

    header_out          = headers[0].copy()
    header_out['NAXIS'] = 1
    header_out['NAXIS1'] = len(moyenne)
    if all_calibrated:
        header_out['CRVAL1'] = float(wl_grid[0])
        header_out['CDELT1'] = float(wl_grid[1] - wl_grid[0])
        header_out['CRPIX1'] = 1.0
        header_out['CUNIT1'] = 'Angstrom'
    header_out.pop('NAXIS2', None)
    header_out['COMMENT'] = f'Average of {len(resampled)} spectra'

    hdu = fits.PrimaryHDU(moyenne.astype(np.float32), header=header_out)
    hdu.writeto(output, overwrite=True)
    print(f'Saved: {output}')


if __name__ == '__main__':
    main()
