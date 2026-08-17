#!/usr/bin/env python3
"""
Compare a reference spectrum from BeSS (a public online database of
star spectra contributed by amateur and professional astronomers)
against a spectrum produced by the Redesign pipeline (Redesign/main.py).

Usage:
    python -m Redesign.compare <reference.fits> <redesign_output.fits>
    python -m Redesign.compare <reference.fits> <redesign_output.fits> --range 3900 5000
"""

import sys
import pathlib
import argparse
import numpy as np
import matplotlib.pyplot as plt
from astropy.io import fits
from scipy.ndimage import gaussian_filter1d

from Redesign.utils import BALMER_LINES_AIR_A


########## Argument parsing ##########

def parse_args():
    p = argparse.ArgumentParser(description='NAROO Redesign spectral comparison')
    p.add_argument('reference', help='BeSS reference spectrum (.fits)')
    p.add_argument('studied',   help='Spectrum produced by Redesign/main.py (.fits)')
    p.add_argument('--range', nargs=2, type=float, metavar=('WL_MIN', 'WL_MAX'),
                   help='Range in A to display (e.g.: --range 3900 5000)')
    p.add_argument('--wl-range', nargs=2, type=float, metavar=('WL_START', 'WL_END'),
                   help='Force a wavelength range in A on the studied spectrum if CRVAL1=0 '
                        '(e.g.: --wl-range 3900 5000)')
    p.add_argument('--smooth-ref', type=int, default=3, metavar='N',
                   help='Gaussian smoothing (px) applied to the reference (default: 3)')
    return p.parse_args()


########## Loading 1D FITS ##########

def load_fits_1d(path):
    """
    Load a 1D FITS spectrum and return (wavelengths_A, flux, object_name, calibrated).
    Reconstructs the wavelength axis from CRVAL1 / CDELT1 / CRPIX1.
    Automatically converts to Angstroms.
    """
    path = pathlib.Path(path)
    with fits.open(path) as hdul:
        data, header, wl_ext = None, None, None
        for hdu in hdul:
            if hdu.data is not None and hdu.data.ndim >= 1:
                data   = hdu.data.squeeze().astype(float)
                header = hdu.header
                break
        if data is not None and 'WAVELENGTH' in hdul and len(hdul['WAVELENGTH'].data) == len(data):
            wl_ext = np.asarray(hdul['WAVELENGTH'].data, dtype=float).copy()

    if data is None:
        raise ValueError(f'No 1D data found in {path}')

    n      = data.shape[0]
    crval1 = float(header.get('CRVAL1', 0.0))
    cdelt1 = float(header.get('CDELT1', header.get('CD1_1', 1.0)))
    crpix1 = float(header.get('CRPIX1', 1.0))
    cunit1 = str(header.get('CUNIT1', 'Angstrom')).strip().lower()

    wavelengths = crval1 + (np.arange(n) - (crpix1 - 1)) * cdelt1

    # BUG FIX : decide whether the spectrum is wavelength-calibrated by
    # checking whether the header keywords are actually present, not by
    # looking at the numeric range of the wavelength array we just
    # reconstructed. The old check (`max(abs(wl)) < 1.0`) never
    # triggered for an uncalibrated file, because an uncalibrated file
    # has CRVAL1=0/CDELT1=1, which reconstructs as wl=[0,1,...,n-1],
    # its max value is n-1, not less than 1.0, so the old check missed it.
    calibrated = 'CRVAL1' in header and 'CDELT1' in header and not (crval1 == 0.0 and cdelt1 == 1.0)

    # Convert to Angstroms
    if 'nm' in cunit1:
        wavelengths *= 10.0
    elif cunit1 not in ('angstrom', 'a', 'aa', 'angstroms'):
        if np.median(wavelengths) < 1e-4:      # probably in meters
            wavelengths *= 1e10
        elif np.median(wavelengths) < 0.1:     # probably in um
            wavelengths *= 1e4

    # If the FITS file has a WAVELENGTH extension (a table giving the
    # actual wavelength for every pixel, written by the save_spectrum
    # function in naroo_plate.py), use it instead of the wavelengths
    # array reconstructed above from CRVAL1/CDELT1/CRPIX1. That
    # reconstruction assumes wavelength changes in a straight line from
    # one pixel to the next, which is only a best-effort approximation
    # whenever the pipeline's real pixel-to-wavelength relationship
    # ("dispersion fit") was actually curved rather than straight
    # (a degree-2 or degree-3 polynomial). The WAVELENGTH extension is
    # already in Angstroms by construction, so this step intentionally
    # happens after the unit-conversion step above, instead of being
    # affected by it.
    if wl_ext is not None:
        wavelengths = wl_ext
        calibrated  = True

    obj = header.get('OBJNAME', header.get('OBJECT', path.stem))
    return wavelengths, data, str(obj), calibrated


########## Continuum normalization (CCD reference only) ##########

def normalise(wavelengths, flux, deg=5):
    """Normalize a spectrum by fitting a smooth polynomial curve to its
    "continuum" (the overall brightness trend, ignoring the narrow
    spikes and dips caused by spectral lines) and dividing the flux by
    that curve, so the continuum level ends up at 1.0. Uses
    sigma-clipping while fitting: points that end up too far from the
    current fit (more than a few standard deviations away) are dropped
    and the fit is redone, so that strong lines don't pull the fitted
    continuum away from its true level. Used for the reference spectrum."""
    x      = np.arange(len(flux), dtype=float)
    x_norm = (x - x.mean()) / (x.std() + 1e-10)

    q_lo, q_hi = np.percentile(flux[np.isfinite(flux)], [5, 95])
    mask = np.isfinite(flux) & (flux >= q_lo) & (flux <= q_hi)

    for _ in range(7):
        coeffs    = np.polyfit(x_norm[mask], flux[mask], deg)
        continuum = np.polyval(coeffs, x_norm)
        resid     = flux - continuum
        sigma     = np.std(resid[mask])
        mask      = np.isfinite(resid) & (np.abs(resid) < 2.5 * sigma)
        if mask.sum() < 20:
            break

    continuum = np.polyval(coeffs, x_norm)
    y_norm    = flux / (continuum + 1e-10)

    med = np.median(y_norm)
    std = np.std(y_norm[mask]) if mask.sum() > 10 else np.std(y_norm)
    return np.clip(y_norm, med - 3 * std, med + 3 * std)


########## Main program ##########

def main():
    args = parse_args()

    print(f'Loading reference: {args.reference}')
    wl_ref,   flux_ref,   name_ref,   _ref_calibrated   = load_fits_1d(args.reference)

    print(f'Loading studied spectrum: {args.studied}')
    wl_study, flux_study, name_study, study_calibrated = load_fits_1d(args.studied)

    # If the FITS has no wavelength calibration, force a manual range
    if not study_calibrated and args.wl_range:
        wl_study = np.linspace(args.wl_range[0], args.wl_range[1], len(wl_study))
        print(f'  -> Forced wavelength range: {args.wl_range[0]:.0f}-{args.wl_range[1]:.0f} A '
              f'({len(wl_study)} pixels)')
    elif not study_calibrated:
        print(
            'ERROR: the studied spectrum has no wavelength calibration.\n'
            '  Solutions:\n'
            '  1. Reprocess the raw plate with: python -m Redesign.main plate.fits ...\n'
            '  2. Force a range: add --wl-range 3900 5000'
        )
        sys.exit(1)

    ########## Common range ##########
    common_min = max(wl_ref.min(), wl_study.min())
    common_max = min(wl_ref.max(), wl_study.max())

    wl_min = args.range[0] if args.range else common_min
    wl_max = args.range[1] if args.range else common_max

    if wl_min >= wl_max:
        print(
            f'ERROR: no common range '
            f'({wl_ref.min():.0f}-{wl_ref.max():.0f} A  vs  '
            f'{wl_study.min():.0f}-{wl_study.max():.0f} A)'
        )
        sys.exit(1)

    mask_ref   = (wl_ref   >= wl_min) & (wl_ref   <= wl_max)
    mask_study = (wl_study >= wl_min) & (wl_study <= wl_max)

    if mask_ref.sum() == 0:
        print(f'ERROR: reference empty between {wl_min:.0f}-{wl_max:.0f} A')
        sys.exit(1)
    if mask_study.sum() == 0:
        print(
            f'ERROR: studied spectrum empty between {wl_min:.0f}-{wl_max:.0f} A\n'
            f'  Range of the studied FITS: {wl_study.min():.0f}-{wl_study.max():.0f} A'
        )
        sys.exit(1)

    wl_ref_c,   flux_ref_c   = wl_ref[mask_ref],     flux_ref[mask_ref]
    wl_study_c, flux_study_c = wl_study[mask_study], flux_study[mask_study]

    ########## Normalization ##########
    # Both spectra are normalized the same way (see normalise() above:
    # fit a polynomial continuum with sigma-clipping), so that in both
    # cases the continuum level ends up at 1.0.
    y_ref   = normalise(wl_ref_c,   flux_ref_c,   deg=5)
    y_study = normalise(wl_study_c, flux_study_c, deg=3)

    if args.smooth_ref > 1:
        y_ref = gaussian_filter1d(y_ref, sigma=args.smooth_ref)

    # Adaptively smooth the studied spectrum: photographic plates are
    # much noisier than a modern digital (CCD) detector, so more
    # smoothing is applied here to average that noise out.
    n_px   = len(y_study)
    wl_rng = wl_study_c[-1] - wl_study_c[0] if n_px > 1 else 100.0
    sigma_s = max(3, int(round(n_px / (wl_rng + 1e-10))))
    y_study = gaussian_filter1d(y_study, sigma=sigma_s)

    ########## Balmer lines (hydrogen's characteristic spectral lines) ##########
    balmer = {k: v for k, v in BALMER_LINES_AIR_A.items() if k in ('Hβ', 'Hγ', 'Hδ', 'Hε', 'Hζ')}

    ########## Figure 1: separate panels ##########
    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

    for ax, wl, yn, name, color in [
        (axes[0], wl_ref_c,   y_ref,   f'BeSS reference: {name_ref}',    'steelblue'),
        (axes[1], wl_study_c, y_study, f'Redesign: {name_study}',         'firebrick'),
    ]:
        ax.plot(wl, yn, color=color, linewidth=0.9, label=name)
        ax.axhline(1.0, color='gray', linestyle='--', linewidth=0.7, alpha=0.6)
        for label, lam in balmer.items():
            if wl_min <= lam <= wl_max:
                ax.axvline(lam, color='green', linestyle=':', linewidth=0.8, alpha=0.7)
                ax.text(lam, 1.45, label, fontsize=7, color='green', ha='center')
        ax.set_ylabel('Normalized intensity')
        ax.set_ylim(0.5, 1.5)
        ax.legend(loc='upper right', fontsize=9)

    axes[1].set_xlabel("Wavelength (A)")
    fig.suptitle(
        f'Comparison  {wl_min:.0f}-{wl_max:.0f} A',
        fontsize=13, fontweight='bold'
    )
    plt.tight_layout()

    ########## Figure 2: overlay ##########
    fig2, ax2 = plt.subplots(figsize=(14, 5))
    ax2.plot(wl_ref_c,   y_ref,   color='steelblue', linewidth=0.9,
             alpha=0.85, label=f'BeSS reference: {name_ref}')
    ax2.plot(wl_study_c, y_study, color='firebrick',  linewidth=0.9,
             alpha=0.85, label=f'Redesign: {name_study}')
    ax2.axhline(1.0, color='gray', linestyle='--', linewidth=0.7, alpha=0.6)
    for label, lam in balmer.items():
        if wl_min <= lam <= wl_max:
            ax2.axvline(lam, color='green', linestyle=':', linewidth=0.8, alpha=0.7)
            ax2.text(lam, 1.48, label, fontsize=7, color='green', ha='center')
    ax2.set_xlabel("Wavelength (A)")
    ax2.set_ylabel('Normalized intensity')
    ax2.set_ylim(0.5, 1.5)
    ax2.set_title('Overlay', fontweight='bold')
    ax2.legend(fontsize=9)
    plt.tight_layout()

    plt.show()


if __name__ == '__main__':
    main()
