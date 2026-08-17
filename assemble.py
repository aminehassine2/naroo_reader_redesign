"""
Unzip and assemble FITS tiles into a single plate.

FITS (Flexible Image Transport System) is the standard file format
used to store astronomical images and spectra, together with metadata
describing how they were taken.

A "plate" here means one photographic plate that was scanned in
several separate pieces, called tiles. NAROO plates can be scanned as
several tiles like this.
This script:
  1. Unzips every .zip found in the given folders
  2. Loads every FITS file in the folder
  3. Assembles (stitches) the tiles into a single image along the
     chosen direction (axis)

Usage:
    python -m Redesign.assemble <folder1> [folder2 ...] -o output.fits
    python -m Redesign.assemble <folder1> -o output.fits --axis x
    python -m Redesign.assemble <folder1> -o output.fits --axis y --sort name
"""

import argparse
import pathlib
import zipfile
import numpy as np
from astropy.io import fits
from scipy.signal import correlate as sp_correlate


########## Instrument profiles ##########

# Known physical sizes of historical instruments, taken from the NAROO
# archives.
# 'plate_sizes_mm': (width, height) in millimeters. This is only used
# afterward, to print a warning if the assembled image doesn't match a
# known plate size, it is never used to force-crop the image.
INSTRUMENT_PROFILES = {
    'coude152_chB_A1': {
        # This profile is more specific than the generic 'coude152'
        # entry below. The identification of plates GB1303/GB1312 with
        # this exact chamber comes from the OHP observation logbook (a
        # written record kept at the time): "Coupole 152, Coude
        # instrument, Spectrum No. A1, Chambre B". That written record
        # is the real basis for this profile, NOT a value we measured
        # from the data. This entry uses match keywords that are
        # different from, and more specific than, the generic
        # 'coude152' entry, and it is placed BEFORE 'coude152' in this
        # dictionary (the code takes the first matching entry), so that
        # a more precise --bss-inst value picks this profile when the
        # chamber is known, while plates without that information still
        # fall back to the generic profile.
        #
        # UPDATE : we can now also confirm this chamber assignment
        # using a measured value, but only because two problems were
        # fixed at the same time.
        # First, the wavelength-calibration search (waves_calibration.py,
        # function _search()) used to score candidate solutions with a
        # method that was, by chance, biased toward picking a low
        # dispersion value. ("Dispersion" here means how many
        # Angstroms of wavelength correspond to one millimeter on the
        # plate, written A/mm.) That old scoring worked by counting how
        # many catalog reference lines (the "Fe catalog", a list of
        # known iron spectral lines used as known reference points)
        # matched a candidate solution within a loose 3-Angstrom
        # tolerance, a "vote count". This has been fixed: candidates
        # are now scored using the same, progressively stricter
        # matching tolerance used for the final fit, instead of a raw
        # count at that one loose 3-Angstrom tolerance. With this fix,
        # searching WITHIN this profile's narrow allowed range (see
        # 'nominal_dispersion_A_mm' below) now finds a genuine best
        # value in the middle of that range, instead of just landing on
        # the range's lower edge as it did before: 12.27 A/mm for plate
        # GB1303 (96 matched lines, average error of 0.21 Angstrom,
        # measured as RMS, root-mean-square error) and 12.20 A/mm for
        # plate GB1312 (93 matched lines, average error/RMS of 0.22
        # Angstrom). Both values are almost exactly this profile's
        # expected 12.2 A/mm, and both are a clear improvement over the
        # results before the fix (more matched lines, smaller average
        # error, and a wider range of the plate correctly calibrated).
        #
        # Second, and this is exactly why the search range must stay
        # narrow rather than being widened now that the scoring bug is
        # fixed, the Fe reference-line catalog is dense enough that an
        # unrestricted, wide search still finds several OTHER dispersion
        # values (around 3.7-4.0 A/mm for plate GB1303) that also look
        # self-consistent and pass the same strict-tolerance check, with
        # a similar number of matched lines and a similarly small error.
        # This is a case of a wrong answer accidentally looking just as
        # good as the right one; in signal-processing this kind of false
        # match is called "aliasing". Simply counting matched lines and
        # checking the error cannot tell the right answer apart from
        # these wrong ones. None of those other candidate values
        # correspond to any of the documented OHP chambers (Chamber A =
        # 20.2 A/mm, Chamber B = 12.2 A/mm, Chamber C = 7.2 A/mm), which
        # is itself indirect evidence that 12.2 A/mm / Chamber B is the
        # physically correct answer. But the scoring fix only makes a
        # search reliable when it is already narrowed down around a
        # trusted starting point (here, the logbook reading), it does
        # NOT make an unrestricted wide search reliable on its own. Do
        # not remove or widen this narrow search range on the assumption
        # that the scoring fix alone is enough to prevent picking a
        # wrong value.
        'match': ['chambre b', 'ch.b', 'chb', '152.chb', '152 b'],
        'plate_sizes_mm': [(254, 17.5)],  # Chamber B specifically (254x17.5mm)
        # This is a narrow range around the nominal value for the
        # chamber identified from the logbook (12.2 A/mm, plus or minus
        # 15% to allow for real measurement noise), instead of using the
        # instrument's full possible range of 7.2-31.3 A/mm. Restricting
        # the search this way rules out the false ("aliased") solutions
        # seen on plate GB1312 (around 5.8-7.7 and 33-37 A/mm) by
        # keeping the search close to the chamber we know from
        # documentation, rather than close to a measured value we now
        # know we can't trust on its own.
        'nominal_dispersion_A_mm': (12.2 * 0.85, 12.2 * 1.15),
        # This is the full wavelength range this chamber can cover from
        # edge to edge, taken from the OHP/CNRS dispersion chart
        # (Grating A1, Chamber B). It's used as a sanity-check bound for
        # the lowest/highest expected wavelength (wl_lo/wl_hi), it is
        # NOT a guarantee that any single plate covers this whole
        # range; one plate might only show part of it.
        'wavelength_range_A': (2600.0, 5500.0),
        'label': 'OHP 152cm Coude spectrograph, Chamber B, Grating A1',
    },
    'coude152': {
        # We don't use just 'coude' as a match keyword because
        # 'coude193' (the other instrument below) contains that word
        # too, '152' is what actually tells the two apart.
        'match': ['152'],
        'plate_sizes_mm': [(168, 17.5), (254, 17.5), (337, 17.5)],
        # Nominal dispersion (in Angstroms per millimeter, A/mm) across
        # all chambers and gratings of this instrument: from 7.2 A/mm
        # (Chamber C / grating A1-A2, the finest, most detailed setting)
        # up to 31.3 A/mm (Chamber A / grating B, the coarsest setting).
        # Source: OHP/CNRS archives, documents "Spectrographe Coude du
        # 152cm" and "dispersions_coude152" (two independent sheets
        # that agree once rounded). This range is only used to print a
        # plausibility warning, it is never used to correct a
        # measured value.
        'nominal_dispersion_A_mm': (7.2, 31.3),
        'label': 'OHP 152cm Coude spectrograph',
    },
    'coude193': {
        'match': ['193'],
        # There is no 'plate_sizes_mm' entry here: the archives only
        # give a reliable plate width for one chamber out of five
        # (Chamber V / Series X: 25x364mm, from the document "Premiers
        # spectres avec le Spectrographe Coude du 193cm"). The sizes for
        # the other 4 chambers aren't reliably documented, so we leave
        # them out on purpose instead of guessing, the same choice
        # made for the 'tgr' profile further below.
        # Nominal dispersion (Angstroms per millimeter, A/mm): from 3.1
        # A/mm (Chamber V, yellow light) up to 78 A/mm (Chamber I,
        # infrared, grating B, 1st order). Source: OHP/CNRS archives,
        # document "OHP_Archives" (overview) plus "Dispersions du
        # spectrographe Coude du 193" (values per chamber/grating,
        # some numbers in that source were hard to read clearly, so we
        # only kept the two extreme values that agree across both
        # documents).
        'nominal_dispersion_A_mm': (3.1, 78.0),
        'label': 'OHP 193cm Coude spectrograph',
    },
    'tgr': {
        'match': ['tgr'],
        # This instrument never produced an assembled plate size: unlike
        # the 152cm Coude spectrograph, the TGR did not use large tiled
        # photographic plates. It used a very small field of view (20mm)
        # electronic camera, and from 1982 onward a photon-counting
        # camera, each covering only one spectral line at a time (about
        # 8-12 Angstroms, according to the OHP/CNRS archive document
        # "Spectrographe TGR du 193cm"). The figure 127x254mm that
        # appears in some sources is the size of the GRATING (the
        # optical component that splits light into a spectrum), not the
        # detector or plate, so it does not apply here. There is no
        # 'plate_sizes_mm' entry on purpose: size-checking against a
        # known plate format is simply turned off for this profile,
        # rather than comparing against a number that would be
        # misleading.
        # Nominal dispersion: the documented design goal was "Very High
        # Resolution... up to 0.45 A/mm" (same source), this is one
        # single best-achievable number, not a range. So there is no
        # 'nominal_dispersion_A_mm' entry either, rather than inventing
        # a margin of error around a single figure.
        'label': 'TGR spectrograph (electronic camera/photon counting, '
                 'no tiled plate, dimensional validation disabled)',
    },
}


def match_instrument_profile(bss_inst):
    """
    Looks for a known instrument in the --bss-inst text (a free-text
    string that is also used elsewhere for the BeSS FITS header) by
    searching for matching keywords, ignoring upper/lower case. Returns
    the matching profile (a dict of settings) or None if nothing
    matches. If nothing matches, the program keeps working exactly as
    it does today, this is not treated as an error.
    """
    if not bss_inst:
        return None
    s = bss_inst.lower()
    for key, profile in INSTRUMENT_PROFILES.items():
        if any(m.lower() in s for m in profile['match']):
            return profile
    return None


########## Overlap detection between tiles ##########

def detect_tile_overlap(edge_a, edge_b, max_search_px=300):
    """
    Detects how much two neighboring tiles overlap, by comparing the
    trailing edge of one tile (edge_a: its last pixels along the
    direction we're assembling in) with the leading edge of the next
    tile (edge_b: its first pixels). This is done using FFT
    cross-correlation: a standard signal-processing technique that
    slides one signal against the other and finds the offset where they
    line up best (FFT, Fast Fourier Transform, is just the fast
    algorithm used to compute this efficiently). This is the same idea
    used in GeometryProcess.lamp_tilt_correction (which compares
    top/bottom lamp brightness profiles), just used here to find a
    pixel offset instead of a tilt angle.

    edge_a, edge_b: 1D brightness profiles (lists of numbers) of the
    same length L (equal to max_search_px, or shorter if the tile
    itself is shorter than that), taken near the shared edge between
    the two tiles.

    Returns (overlap_px, confident):
        overlap_px: number of overlapping pixels found (0 if none)
        confident : True if the pixels that would actually overlap at
                    that offset are strongly correlated with each other
                    (measured with the Pearson correlation coefficient,
                    a standard -1-to-1 score of how closely two sets of
                    values move together, not by comparing the peak to
                    the background noise across the whole search
                    window). If False, we do not crop anything, we
                    keep the tiles joined edge-to-edge as before, rather
                    than guessing at an overlap that isn't really there.
    """
    L = min(len(edge_a), len(edge_b))
    if L < 20:
        return 0, False
    a = edge_a[-L:].astype(np.float64)
    b = edge_b[:L].astype(np.float64)
    a_n = a - a.mean()
    b_n = b - b.mean()
    if np.std(a_n) == 0 or np.std(b_n) == 0:
        return 0, False

    # We use the FFT cross-correlation only to quickly find the BEST
    # candidate offset, the same way lamp_tilt_correction does. But we
    # can't reuse its "is this a strong peak compared to the background
    # noise" confidence check here: the smaller the true overlap k is,
    # the fewer genuinely correlated pixels there are inside the search
    # window, so a fixed "peak height vs. whole-window noise" threshold
    # will systematically miss small overlaps. For example, a real
    # 120-pixel overlap inside a 300-pixel search window only produces a
    # peak-to-noise ratio of about 2.1, which is below a 3x threshold,
    # even though the offset found is exactly correct. So instead we
    # measure confidence AFTERWARD, by looking directly at how well the
    # pixels in the candidate overlap region itself actually match.
    xcorr = sp_correlate(a_n, b_n, mode='full', method='fft')
    # How to read the cross-correlation array "xcorr": the value at
    # index n corresponds to shifting b by offset s = n - (L-1), i.e. at
    # index n, b[0] lines up with a[s]. If the overlap is k pixels long,
    # that means the last k values of a equal the first k values of b,
    # so b[0] must line up with a[L-k]: s = L-k, so n = s + (L-1) =
    # 2L-1-k. Since k ranges from 1 to L, n ranges from L-1 (k=L, tiles
    # fully overlap) to 2L-2 (k=1, almost no overlap).
    n_lo = L - 1
    n_hi = min(2 * L - 2, len(xcorr) - 1)
    window = xcorr[n_lo:n_hi + 1]
    if len(window) == 0:
        return 0, False
    best_n     = n_lo + int(np.argmax(window))
    overlap_px = 2 * L - 1 - best_n

    MIN_OVERLAP_PX = 20    # too few points would make the correlation unreliable
    MIN_CORR       = 0.5   # minimum Pearson coefficient over the candidate overlap
    if overlap_px < MIN_OVERLAP_PX:
        return 0, False
    a_ov = a[-overlap_px:]
    b_ov = b[:overlap_px]
    if np.std(a_ov) == 0 or np.std(b_ov) == 0:
        return 0, False
    r = float(np.corrcoef(a_ov, b_ov)[0, 1])
    confident = r > MIN_CORR
    return (overlap_px if confident else 0), confident


########## Arguments ##########

def parse_args():
    p = argparse.ArgumentParser(description='Unzip and assemble NAROO FITS tiles')
    p.add_argument('folders', nargs='+',
                   help='Folders containing the FITS files (or .zip)')
    p.add_argument('-o', '--output', default=None,
                   help='Output FITS file (default: assembled.fits in the unzipped folder)')
    p.add_argument('--axis', choices=['x', 'y'], default='x',
                   help='2D assembly axis: x = horizontal (default), y = vertical')
    p.add_argument('--combine', choices=['mean', 'sum', 'concat', 'stack'], default='mean',
                   help='Mode for 1D spectra: '
                        'mean = average (default), sum = sum, '
                        'concat = end-to-end concatenation, stack = stack into 2D')
    p.add_argument('--sort', choices=['name', 'date', 'none'], default='name',
                   help='Tile sort order: name (default), date, none')
    p.add_argument('--no-unzip', action='store_true',
                   help='Do not unzip, use only existing FITS files')
    p.add_argument('--normalize-tiles', action='store_true',
                   help='Normalize each tile to its continuum before concatenation '
                        '(corrects the "blaze function", the instrument\'s own '
                        'brightness shape imposed on each wavelength segment, or '
                        '"echelle order", of a BeSS-type spectrograph)')
    p.add_argument('--no-edge-match', action='store_true',
                   help='Do not adjust tile levels at the junctions '
                        '(raw juxtaposition with level jumps)')
    p.add_argument('--plot', action='store_true',
                   help='Plot the assembled result (2D image or 1D spectrum)')
    p.add_argument('--save-plot', default=None, metavar='PNG',
                   help='Save the plot instead of displaying it (implies --plot)')
    p.add_argument('--bss-inst', default=None, metavar='STR',
                   help="Instrument identifier (same argument as main.py, for the "
                        "BeSS header). For 2D tiles, recognizing a known "
                        "instrument profile (e.g. 'coude', '152', 'tgr') enables "
                        "overlap detection between adjacent tiles. 1D "
                        "'--combine concat' tiles get overlap detection based on "
                        "their own wavelength arrays regardless of --bss-inst.")
    p.add_argument('--no-overlap-detect', action='store_true',
                   help="Disable overlap detection, for 2D tiles even if "
                        "--bss-inst matches a known profile, for 1D 'concat' "
                        "tiles unconditionally (e.g. if the tiles do not "
                        "actually overlap).")
    p.add_argument('--overlap-search-px', type=int, default=300, metavar='N',
                   help="Overlap search window in pixels, along the assembly "
                        "axis (default: 300).")
    p.add_argument('-v', '--verbose', action='store_true')
    return p.parse_args()


########## Unzipping ##########

def unzip_folder(folder, verbose=False):
    """Unzips every .zip found in the folder."""
    folder = pathlib.Path(folder)
    zips   = list(folder.glob('*.zip')) + list(folder.glob('*.ZIP'))

    if not zips:
        if verbose:
            print(f'  No .zip in {folder}')
        return

    for zp in zips:
        dest = folder / zp.stem
        if dest.exists() and any(dest.glob('*.fits')):
            if verbose:
                print(f'  Already unzipped: {zp.name} -> {dest.name}/')
            continue
        dest.mkdir(exist_ok=True)
        with zipfile.ZipFile(zp, 'r') as z:
            z.extractall(dest)
        if verbose:
            print(f'  Unzipped: {zp.name} -> {dest.name}/ ({len(z.namelist())} files)')


########## Loading FITS tiles ##########

def collect_fits(folder, verbose=False):
    """
    Returns the sorted list of every FITS file in the folder,
    including any subfolders (e.g. ones created when unzipping).
    """
    folder = pathlib.Path(folder)
    files  = (
        list(folder.glob('*.fits')) +
        list(folder.glob('*.fit'))  +
        list(folder.glob('**/*.fits')) +
        list(folder.glob('**/*.fit'))
    )
    # Deduplication
    files = list({f.resolve(): f for f in files}.values())

    if not files:
        if verbose:
            print(f'  No FITS file in {folder}')
    elif verbose:
        print(f'  {len(files)} FITS file(s) found in {folder}')

    return files


def sort_files(files, method):
    if method == 'name':
        return sorted(files, key=lambda f: f.name)
    if method == 'date':
        return sorted(files, key=lambda f: f.stat().st_mtime)
    return files  # 'none' -> discovery order


########## Continuum normalization (for echelle spectra) ##########

def normalize_tile_continuum(flux, deg=3):
    """
    Normalizes a 1D spectrum to its own "continuum", the smooth
    overall brightness level of the spectrum, ignoring the sharp dips
    and spikes from absorption/emission lines. This is done by fitting
    a smooth polynomial curve (a curve described by a mathematical
    formula) through the data, using "sigma-clipping": a technique that
    repeatedly ignores points too far from the current fit (outliers)
    and re-fits, so that spectral lines don't distort the fit of the
    smooth continuum shape.

    This function is used to correct the "blaze function": the
    instrument's own brightness shape imposed across each echelle
    order (an echelle spectrograph splits light into many narrow
    wavelength segments called orders; the blaze function is the
    natural rise-and-fall in brightness that the instrument's grating,
    the optical part that splits the light, imposes across each of
    those segments). We correct for this before concatenating (joining
    end-to-end) the tiles, so the joined spectrum doesn't show
    brightness jumps caused only by the instrument, not by the star.
    """
    n = len(flux)
    if n < 10:
        med = float(np.median(flux))
        return flux / max(med, 1e-10)

    x    = np.linspace(-1.0, 1.0, n)   # x-axis values, rescaled to run from -1 to 1
    fin  = np.isfinite(flux)
    if fin.sum() < deg + 2:
        return flux

    # Exclude absorption lines (< 15th percentile) and extreme noise (> 95th)
    q_lo, q_hi = np.percentile(flux[fin], [15, 95])
    mask = fin & (flux >= q_lo) & (flux <= q_hi)

    coeffs = np.polyfit(x[mask], flux[mask], deg)   # first fit without sigma-clip
    for _ in range(5):
        if mask.sum() < max(deg + 2, 5):
            break
        cont  = np.polyval(coeffs, x)
        resid = flux - cont
        sigma = float(np.std(resid[mask]))
        if sigma <= 0:
            break
        mask = fin & (np.abs(resid) < 2.5 * sigma)
        if mask.sum() < deg + 2:
            break
        coeffs = np.polyfit(x[mask], flux[mask], deg)

    cont = np.clip(np.polyval(coeffs, x), 1e-10, None)
    return flux / cont


########## Assembly ##########

def load_tile(path, verbose=False):
    """Loads a 1D or 2D FITS file and returns (data, header)."""
    with fits.open(path) as hdul:
        for hdu in hdul:
            if hdu.data is None:
                continue
            d = hdu.data.squeeze()   # drop dimensions of size 1 (unneeded extra axis)
            if d.ndim in (1, 2):
                return d.astype(np.float32), hdu.header
    raise ValueError(f'{path.name}: no 1D or 2D data found')


def match_tile_edges(tiles, edge_px=5):
    """
    Adjusts each tile (except the first) by multiplying it by a scale
    factor, so that its left edge matches the brightness level of the
    right edge of the previous (already-adjusted) tile. This removes
    sudden brightness jumps between pieces at the point where they
    join, without flattening out each tile's own overall shape (its
    blaze function, see normalize_tile_continuum above).
    """
    if not tiles:
        return tiles
    matched = [tiles[0].astype(np.float64)]
    for t in tiles[1:]:
        prev       = matched[-1]
        left_edge  = float(np.median(t[:edge_px]))
        right_edge = float(np.median(prev[-edge_px:]))
        scale = right_edge / left_edge if left_edge != 0 else 1.0
        matched.append(t.astype(np.float64) * scale)
    return matched


def _tile_edge_profile(tile, axis, side, search_px):
    """
    Builds a 1D brightness profile near a tile's shared edge, by
    averaging over the axis that is perpendicular (at 90 degrees) to
    the assembly axis. This profile is what gets passed into
    detect_tile_overlap.
    side='end': the last pixels along the assembly axis (the tile's
                trailing edge).
    side='start': the first pixels along the assembly axis (the tile's
                  leading edge).
    """
    if axis == 'x':
        n = tile.shape[1]
        k = min(search_px, n)
        seg = tile[:, -k:] if side == 'end' else tile[:, :k]
        return np.mean(seg, axis=0)
    else:
        n = tile.shape[0]
        k = min(search_px, n)
        seg = tile[-k:, :] if side == 'end' else tile[:k, :]
        return np.mean(seg, axis=1)


def assemble(tiles, axis='x', verbose=False, detect_overlap=False, overlap_search_px=300):
    """
    Assembles (joins) a list of 2D arrays into a single image.
    axis='x' -> join side by side, horizontally (numpy axis=1)
    axis='y' -> join top to bottom, vertically (numpy axis=0)

    detect_overlap: if True, finds the actual overlap between each pair
        of neighboring tiles (see detect_tile_overlap above) and trims
        the overlapping part off the second tile before joining them,
        instead of just placing them edge to edge. If a given pair of
        tiles has no confident overlap, they are joined without any
        trimming (the previous, simpler behavior), we never guess at
        an overlap that the data doesn't support.
    """
    np_axis = 1 if axis == 'x' else 0
    dim_fix  = 0 if axis == 'x' else 1  # dimension that must be identical

    # Check that the fixed dimension is consistent
    sizes = [t.shape[dim_fix] for t in tiles]
    if len(set(sizes)) > 1:
        ref = max(set(sizes), key=sizes.count)
        print(f'  Warning: different heights {set(sizes)}, cropping to {ref} px')
        resized = []
        for t in tiles:
            if t.shape[dim_fix] == ref:
                resized.append(t)
            else:
                if axis == 'x':
                    resized.append(t[:ref, :])
                else:
                    resized.append(t[:, :ref])
        tiles = resized

    if detect_overlap and len(tiles) > 1:
        adjusted = [tiles[0]]
        for t in tiles[1:]:
            prev = adjusted[-1]
            edge_a = _tile_edge_profile(prev, axis, 'end',   overlap_search_px)
            edge_b = _tile_edge_profile(t,    axis, 'start', overlap_search_px)
            overlap_px, confident = detect_tile_overlap(edge_a, edge_b, overlap_search_px)
            if confident and overlap_px > 0:
                t_cropped = t[:, overlap_px:] if axis == 'x' else t[overlap_px:, :]
                if verbose:
                    print(f'  Overlap detected: {overlap_px} px, tile cropped before assembly')
                adjusted.append(t_cropped)
            else:
                adjusted.append(t)
        tiles = adjusted

    result = np.concatenate(tiles, axis=np_axis)
    if verbose:
        shapes = ' + '.join(f'{t.shape}' for t in tiles)
        print(f'  Assembly ({axis}): {shapes} -> {result.shape}')
    return result


########## Plotting the result ##########

def plot_result(data, header, save_path=None):
    """Plots the assembled result: 2D image (plate) or 1D spectrum."""
    import matplotlib.pyplot as plt

    obj = header.get('OBJECT', 'assembly')

    if data.ndim == 2:
        print(f'  Plotting 2D image: {data.shape} (rows=y, columns=x)')
        fig, ax = plt.subplots(figsize=(10, 6))
        vmin, vmax = np.nanpercentile(data, [1, 99])
        im = ax.imshow(data, origin='lower', aspect='auto', cmap='gray',
                        vmin=vmin, vmax=vmax)
        fig.colorbar(im, ax=ax, label='Intensity')
        ax.set_xlabel('Column (X, NAXIS1)')
        ax.set_ylabel('Row (Y, NAXIS2)')
        ax.set_title(f'Assembled plate, {obj}', fontweight='bold')
    else:
        n      = len(data)
        crval1 = float(header.get('CRVAL1', 0.0))
        cdelt1 = float(header.get('CDELT1', header.get('CD1_1', 1.0)))
        crpix1 = float(header.get('CRPIX1', 1.0))
        cunit1 = str(header.get('CUNIT1', '')).strip().lower()
        wl = crval1 + (np.arange(n) - (crpix1 - 1)) * cdelt1
        if 'nm' in cunit1:
            wl *= 10.0
        has_calib = abs(wl[0]) > 1.0
        x = wl if has_calib else np.arange(n)
        print(f'  Plotting 1D spectrum: {n} pixels'
              + (f'  [{wl[0]:.0f}-{wl[-1]:.0f} A]' if has_calib else '  (no wavelength calibration)'))
        fig, ax = plt.subplots(figsize=(13, 5))
        ax.plot(x, data, color='midnightblue', linewidth=0.8)
        ax.set_xlabel('Wavelength (A)' if has_calib else 'Pixel')
        ax.set_ylabel('Intensity')
        ax.set_title(f'Assembled spectrum, {obj}', fontweight='bold')

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f'  Plot saved: {save_path}')
    else:
        plt.show()


########## Main program ##########

def main():
    args = parse_args()

    all_files = []

    for input_str in args.folders:
        input_path = pathlib.Path(input_str)
        if not input_path.exists():
            print(f'ERROR: path not found: {input_path}')
            continue

        # If it is a zip file -> extract it into a folder next to it
        if input_path.suffix.lower() == '.zip':
            dest = input_path.parent / input_path.stem
            if dest.exists() and any(dest.glob('*.fits')):
                if args.verbose:
                    print(f'Already unzipped: {input_path.name} -> {dest}/')
            else:
                dest.mkdir(exist_ok=True)
                with zipfile.ZipFile(input_path, 'r') as z:
                    z.extractall(dest)
                if args.verbose:
                    print(f'Unzipped: {input_path.name} -> {dest}/')
            folder = dest
        else:
            folder = input_path

        if args.verbose:
            print(f'\nFolder: {folder}')

        ########## Unzipping internal zips ##########
        if not args.no_unzip:
            unzip_folder(folder, verbose=args.verbose)

        ########## Collecting FITS files ##########
        files = collect_fits(folder, verbose=args.verbose)
        files = sort_files(files, args.sort)
        all_files.extend(files)

    if not all_files:
        print('ERROR: no FITS file found.')
        return

    # Determine the output file ahead of time so it can be excluded from the tiles
    if args.output:
        output_resolved = pathlib.Path(args.output).resolve()
    else:
        folder_name = all_files[0].parent.name
        output_resolved = (all_files[0].parent / f'{folder_name}_assemblé.fits').resolve()
    all_files = [f for f in all_files if f.resolve() != output_resolved]

    if not all_files:
        print('ERROR: no FITS file found (after excluding the output file).')
        return

    print(f'\n{len(all_files)} tile(s) to assemble:')
    for f in all_files:
        print(f'  {f}')

    ########## Loading ##########
    tiles   = []
    headers = []
    errors  = []

    for f in all_files:
        try:
            data, header = load_tile(f, verbose=args.verbose)
            tiles.append(data)
            headers.append(header)
            shape_str = str(data.shape)
            if data.ndim == 1:
                n      = len(data)
                crval1 = float(header.get('CRVAL1', 0.0))
                cdelt1 = float(header.get('CDELT1', header.get('CD1_1', 1.0)))
                crpix1 = float(header.get('CRPIX1', 1.0))
                cunit1 = str(header.get('CUNIT1', '')).strip().lower()
                wl_start = crval1 + (0 - (crpix1 - 1)) * cdelt1
                wl_end   = crval1 + (n - 1 - (crpix1 - 1)) * cdelt1
                if 'nm' in cunit1:
                    wl_start *= 10; wl_end *= 10
                wl_str = f'  [{wl_start:.0f}-{wl_end:.0f} A]' if crval1 != 0 else '  (no wavelength calibration)'
                print(f'  Loaded: {f.name}  {shape_str}{wl_str}')
            elif args.verbose:
                print(f'  Loaded: {f.name}  {shape_str}')
        except Exception as e:
            errors.append(f)
            print(f'  Skipped: {f.name}  ({e})')

    if not tiles:
        print('ERROR: no valid tile.')
        return

    if errors:
        print(f'  {len(errors)} file(s) skipped out of {len(all_files)}')

    ########## Assembly ##########
    is_1d = all(t.ndim == 1 for t in tiles)

    if is_1d:
        print(f'\n1D spectra detected, mode: {args.combine}')
        lengths = [len(t) for t in tiles]

        if args.combine == 'concat':
            # Rebuild the wavelength array for each tile and sort the
            # tiles by increasing wavelength. If we skipped this step,
            # the final assembled spectrum's header would end up
            # claiming the wavelength calibration of only the first
            # tile for the whole spectrum, which is wrong whenever we
            # are combining several echelle orders (see the note above
            # normalize_tile_continuum) that each cover a different
            # wavelength range.
            wl_arrays = []
            for t, h in zip(tiles, headers):
                n      = len(t)
                crval1 = float(h.get('CRVAL1', 0.0))
                cdelt1 = float(h.get('CDELT1', h.get('CD1_1', 1.0)))
                crpix1 = float(h.get('CRPIX1', 1.0))
                cunit1 = str(h.get('CUNIT1', '')).strip().lower()
                wl = crval1 + (np.arange(n) - (crpix1 - 1)) * cdelt1
                if 'nm' in cunit1:
                    wl *= 10.0
                wl_arrays.append(wl)

            # If every tile has a valid wavelength calibration, sort by wavelength
            has_calib = all(abs(w[0]) > 1.0 for w in wl_arrays)
            if has_calib:
                order = sorted(range(len(tiles)), key=lambda i: wl_arrays[i][0])
                tiles      = [tiles[i]     for i in order]
                wl_arrays  = [wl_arrays[i] for i in order]
                headers    = [headers[i]   for i in order]

                # BUG FIX : the 2D image path above already calls
                # detect_tile_overlap and crops overlapping pixels
                # before joining tiles together. This 1D branch used to
                # be missing that step: it only applied
                # match_tile_edges (which just rescales brightness
                # levels to match, it doesn't remove any actual
                # duplicated data), and never cropped a real wavelength
                # overlap between neighboring tiles. This matters
                # exactly in the case --normalize-tiles is meant for:
                # overlapping echelle orders (see the note above
                # normalize_tile_continuum). Without cropping, the
                # overlapping wavelength range gets duplicated in the
                # output: the same wavelengths appear twice, so the
                # wavelength values are no longer strictly increasing
                # in that spot ("locally non-monotonic"), even though
                # the header we write further below claims a single,
                # clean, evenly-spaced ("linear") wavelength scale for
                # the whole spectrum. So here we detect and crop real
                # overlaps directly on the tiles' own 1D brightness
                # (flux) data (there's no need for the 2D
                # _tile_edge_profile averaging used for images, since
                # these are already 1D).
                if not args.no_overlap_detect:
                    cropped_tiles, cropped_wl = [tiles[0]], [wl_arrays[0]]
                    for i in range(1, len(tiles)):
                        prev_wl, cur_wl, cur_tile = cropped_wl[-1], wl_arrays[i], tiles[i]
                        if cur_wl[0] < prev_wl[-1]:
                            # The tiles' own wavelength arrays already
                            # give us a good estimate of how big the
                            # overlap should be, so we search a window
                            # sized around that estimate (with some
                            # margin), instead of using an arbitrary
                            # fixed default size. Using a wider window
                            # than needed is risky here because the data
                            # is "quasi-periodic" (it has a repeating,
                            # wave-like pattern from the blaze shape and
                            # spectral lines): the FFT cross-correlation
                            # could then lock onto a false match that
                            # spans almost the whole window instead of
                            # the real, smaller overlap.
                            n_overlap_est = int(np.searchsorted(cur_wl, prev_wl[-1]))
                            search_px = min(len(prev_wl), len(cur_wl),
                                             max(20, int(n_overlap_est * 1.5)))
                            overlap_px, confident = detect_tile_overlap(
                                cropped_tiles[-1][-search_px:].astype(np.float64),
                                cur_tile[:search_px].astype(np.float64),
                                search_px,
                            )
                            # As a sanity check against the wavelength-
                            # based estimate: we distrust a candidate
                            # overlap that is wildly larger than what the
                            # tiles' own wavelength calibration predicts,
                            # rather than risk trimming too much and
                            # cutting into the next tile's part that does
                            # NOT actually overlap.
                            if confident and overlap_px > 0 and overlap_px <= 2 * max(n_overlap_est, 1):
                                cur_tile = cur_tile[overlap_px:]
                                cur_wl   = cur_wl[overlap_px:]
                                if args.verbose:
                                    print(f'  Overlap detected: {overlap_px} px '
                                          f'(wavelength estimate: {n_overlap_est} px), '
                                          f'tile cropped before concatenation')
                            elif confident and overlap_px > 0 and args.verbose:
                                print(f'  Overlap candidate {overlap_px} px looks unreliable vs. '
                                      f'the wavelength-based estimate ({n_overlap_est} px), not cropping')
                        cropped_tiles.append(cur_tile)
                        cropped_wl.append(cur_wl)
                    tiles, wl_arrays = cropped_tiles, cropped_wl

                # Continuum normalization of each tile (optional) to
                # remove the blaze function of echelle orders.
                if args.normalize_tiles:
                    tiles = [normalize_tile_continuum(t) for t in tiles]
                    if args.verbose:
                        print('  Continuum normalization applied to each tile.')

                # Edge matching: each tile is scaled to resume at the
                # same level where the previous tile left off, avoiding
                # jumps at the junctions.
                if not args.no_edge_match:
                    tiles = [t.astype(np.float32) for t in match_tile_edges(tiles)]
                    print('  Tile edges matched (continuity at junctions).')

                result     = np.concatenate(tiles)
                wl_concat  = np.concatenate(wl_arrays)
                # Approximate the result with a simple evenly-spaced
                # ("linear") wavelength calibration: CDELT1 is the FITS
                # header keyword for "wavelength change per pixel", so
                # here we compute its average value across the whole
                # assembled spectrum.
                if len(wl_concat) > 1:
                    cdelt_out  = float((wl_concat[-1] - wl_concat[0]) / (len(wl_concat) - 1))
                    crval_out  = float(wl_concat[0])
                else:
                    cdelt_out = 1.0
                    crval_out = float(wl_concat[0]) if len(wl_concat) else 0.0
                print(f'Final spectrum: {len(result)} pixels  '
                      f'[{wl_concat[0]:.0f}-{wl_concat[-1]:.0f} A]')
            else:
                result = np.concatenate(tiles)
                cdelt_out = float(headers[0].get('CDELT1', 1.0))
                crval_out = float(headers[0].get('CRVAL1', 0.0))
                print(f'Final spectrum: {len(result)} pixels  '
                      f'(no wavelength calibration, pixel indices)')

        elif args.combine == 'stack':
            min_len = min(lengths)
            result  = np.stack([t[:min_len] for t in tiles], axis=0)
            print(f'Final cube: {result.shape}  (spectra x pixels)')

        elif args.combine == 'sum':
            min_len = min(lengths)
            result  = np.sum([t[:min_len] for t in tiles], axis=0)
            print(f'Final spectrum (sum): {len(result)} pixels')

        else:  # mean (default)
            min_len = min(lengths)
            if len(set(lengths)) > 1:
                print(f'  Different lengths {set(lengths)} -> truncated to {min_len} px')
            result = np.mean(np.stack([t[:min_len] for t in tiles], axis=0), axis=0)
            print(f'Final spectrum (average of {len(tiles)}): {len(result)} pixels')

    else:
        profile = match_instrument_profile(args.bss_inst)
        detect_overlap = bool(profile) and not args.no_overlap_detect
        if profile and args.verbose:
            print(f"  Instrument profile recognized: {profile['label']}"
                  + ('' if detect_overlap else ' (overlap detection disabled, --no-overlap-detect)'))
        print(f'\nAssembling 2D along axis {args.axis}...')
        result = assemble(tiles, axis=args.axis, verbose=args.verbose,
                           detect_overlap=detect_overlap,
                           overlap_search_px=args.overlap_search_px)
        print(f'Final image: {result.shape}')

        # ---- Size check done after assembly, just a warning ----
        if profile and profile.get('plate_sizes_mm'):
            xpixsz = float(headers[0].get('XPIXSZ', 0.0)) / 1000.0  # um -> mm
            ypixsz = float(headers[0].get('YPIXSZ', xpixsz * 1000.0)) / 1000.0
            if xpixsz > 0:
                w_mm = result.shape[1] * xpixsz
                h_mm = result.shape[0] * ypixsz
                best = min(profile['plate_sizes_mm'],
                           key=lambda wh: (wh[0] - w_mm) ** 2 + (wh[1] - h_mm) ** 2)
                tol = 0.1  # 10% tolerance
                if (abs(w_mm - best[0]) > tol * best[0]
                        or abs(h_mm - best[1]) > tol * best[1]):
                    print(f"  Warning: assembled size {w_mm:.1f}x{h_mm:.1f} mm "
                          f"does not match any known format of {profile['label']} "
                          f"(closest: {best[0]}x{best[1]} mm), "
                          f"possible missing tile or incorrect cropping.")
                elif args.verbose:
                    print(f"  Assembled size {w_mm:.1f}x{h_mm:.1f} mm consistent "
                          f"with {profile['label']} ({best[0]}x{best[1]} mm expected).")

    ########## Saving ##########
    if args.output:
        output = pathlib.Path(args.output)
    else:
        # Folder of the first loaded file
        folder_name = all_files[0].parent.name
        output = all_files[0].parent / f'{folder_name}_assemblé.fits'
    header_out = headers[0].copy()

    if result.ndim == 1:
        header_out['NAXIS']  = 1
        header_out['NAXIS1'] = len(result)
        header_out.pop('NAXIS2', None)
        if args.combine == 'concat' and len(tiles) > 1:
            header_out['CRVAL1'] = crval_out
            header_out['CDELT1'] = cdelt_out
            header_out['CRPIX1'] = 1.0
            header_out['CUNIT1'] = 'Angstrom'
    else:
        header_out['NAXIS']  = 2
        header_out['NAXIS1'] = result.shape[1]
        header_out['NAXIS2'] = result.shape[0]

    header_out['COMMENT'] = f'Assembly of {len(tiles)} tiles ({args.combine})'

    hdu = fits.PrimaryHDU(result, header=header_out)
    hdu.writeto(output, overwrite=True)
    print(f'Saved: {output}')

    ########## Plotting ##########
    if args.plot or args.save_plot:
        plot_result(result, header_out, save_path=args.save_plot)


if __name__ == '__main__':
    main()
