import numpy as np
from astropy.io import fits

class naroo_plate:
    def __init__(self, filename):
        self.filename    = filename
        self._data       = None
        self._header     = None
        # Metadata read from the FITS header (the block of key/value
        # information stored inside a FITS astronomical image file,
        # alongside the actual pixel data)
        self.xpixsz      = 6.5   # um (NAROO default value)
        self.ypixsz      = 6.5
        self.obs_id      = ''
        self.object_name = ''
        self.obs_date    = ''
        self.orientation = 'unknown'

    def load_data(self):
        # memmap=True (memory-mapping) keeps the plate's pixel data on
        # disk instead of loading the whole thing into RAM at once; the
        # data is read from disk on demand as it's accessed. We allocate
        # the destination float32 array first, then copy into it from the
        # memory-mapped file, so we never end up holding both the
        # original data and the float32 copy in RAM at the same time,
        # doing that ran out of memory (allocation error) on a 664 MB
        # plate.
        with fits.open(self.filename, memmap=True) as hdul:
            self._header = hdul[0].header.copy()
            raw = hdul[0].data          # mmap view, not in RAM

            if raw.ndim < 2:
                raise ValueError(
                    f'{self.filename} is a 1D spectrum, not a 2D plate. '
                    'Use Redesign/compare.py directly with this file.'
                )

            # Read geometric metadata from the header
            naxis1 = int(self._header.get('NAXIS1', raw.shape[1]))
            naxis2 = int(self._header.get('NAXIS2', raw.shape[0]))
            self.xpixsz      = float(self._header.get('XPIXSZ', 6.5))
            self.ypixsz      = float(self._header.get('YPIXSZ', 6.5))
            self.obs_id      = str(self._header.get('OBS_ID',   ''))
            self.object_name = str(self._header.get('OBJECT',   ''))
            self.obs_date    = str(self._header.get('DATE',      ''))

            # Orientation
            SQUARE_TOL = 1.2
            aspect = naxis1 / max(naxis2, 1)

            def _alloc_copy(src):
                """Allocate a float32 copy if there's enough RAM available,
                otherwise fall back to keeping the original data type
                (dtype)."""
                needed_mib = src.size * 4 / (1024 * 1024)
                try:
                    out = np.empty(src.shape, dtype=np.float32)
                    np.copyto(out, src)
                    return out
                except MemoryError:
                    # Falling back to the original data type only helps if
                    # that type takes up less memory per pixel than
                    # float32 (e.g. int16/uint16). Plenty of NAROO plates
                    # are already stored as float32 (sometimes in
                    # big-endian byte order, marked '>f4'), so in that
                    # case retrying at the same size would just fail
                    # again and would hide what's really going on.
                    if src.dtype.itemsize < 4:
                        try:
                            return np.array(src)
                        except MemoryError:
                            pass
                    try:
                        import psutil
                        avail_gib = psutil.virtual_memory().available / (1024 ** 3)
                        mem_hint = f' (RAM currently available: {avail_gib:.2f} GB)'
                    except Exception:
                        mem_hint = ''
                    raise MemoryError(
                        f"Unable to allocate {needed_mib:.0f} MB to load "
                        f"'{self.filename}' (data already in {src.dtype}, no "
                        f'fallback to a smaller dtype possible){mem_hint}. '
                        'Close some applications to free up RAM, or '
                        'process this plate in a dedicated process (without '
                        'keeping another large plate loaded in memory).'
                    )

            if aspect < 1.0 / SQUARE_TOL:
                self.orientation = 'portrait'
                self._data = _alloc_copy(raw.T)
            elif aspect > SQUARE_TOL:
                self.orientation = 'landscape'
                self._data = _alloc_copy(raw)
            else:
                self._data = _alloc_copy(raw)
                self.orientation = self._detect_orientation_from_content()

    def _detect_orientation_from_content(self):
        """
        For (roughly) square plates, we can't tell orientation just from
        the image's width vs height, so we look at the pixel values
        instead. The "spectral axis" (the direction along which light is
        spread out by wavelength) is the one whose average brightness
        profile is the most uniform (low variance, i.e. values don't
        change much from point to point), because the star's overall
        brightness across wavelengths (its continuum) changes only
        slowly. The other axis, perpendicular to the spectrum (called the
        cross-dispersion axis), instead shows a narrow bright peak where
        the star's light falls, which means high variance.
        """
        # self._data is already float32, no need to convert
        var_rows = np.var(np.mean(self._data, axis=1))
        var_cols = np.var(np.mean(self._data, axis=0))

        if var_cols > var_rows:
            self._data = np.ascontiguousarray(self._data.T)
            return 'square-transposed'
        return 'square-kept'

    def get_data(self):
        if self._data is None:
            self.load_data()
        return self._data

    def set_data(self, data):
        self._data = data

    def get_header(self):
        if self._header is None:
            self.load_data()
        return self._header

    def save_spectrum(self, wavelengths, flux, output_filename, reliable_mask=None,
                       normaliser_desc=None,
                       date_obs=None, exptime=None, observer=None,
                       bss_inst=None, telescope=None, instrume=None, detnam=None,
                       bss_site=None):
        """Save a calibrated 1D spectrum (light intensity as a function of
        wavelength, stored as a single row of numbers) to a FITS file,
        including a wavelength axis in the header.

        reliable_mask: optional 1D boolean array (True/False values), the
            same length as flux. True means that pixel falls within the
            range that the ETA staircase calibration actually measured
            directly; False means the value there was extrapolated
            (estimated by extending the trend) beyond that range, see
            IntensityCalibration.apply for why: you can't recreate
            information that was never actually present in the
            measurements. When this mask is given, it's saved as a
            separate 'ETA_RELIABLE' FITS extension (an additional data
            block within the same file), rather than silently folding
            that uncertainty into a value that would otherwise look like
            a normal, fully-measured data point.

        BeSS keywords (see the BeSS FITS spec, BeSS is the spectroscopy
        database/archive this data may eventually be submitted to, and it
        expects certain standard header fields):
        Some of these fields we can fill in reliably because the
        pipeline knows exactly what processing it did (CTYPE1, OBJNAME,
        BSS_VHEL/TELL/COSM/NORM), so those are always written. The rest
        describe the original HISTORICAL observation (from the 1960s-80s,
        when the plate was first photographed), which isn't recorded in
        the NAROO header, that header only documents the digital scan
        of the plate, not the original observation. So we only write
        those fields if they're explicitly passed in (via main.py's
        --date-obs/--exptime/--observer/--bss-inst/--telescope/
        --instrume/--detnam/--bss-site command-line options). We never
        invent values: if an argument is missing, its keyword is simply
        skipped, and we print a warning listing what's still needed
        before this file could be submitted to the real BeSS archive.
        """
        header = self.get_header().copy()
        n = len(flux)
        if wavelengths is not None and len(wavelengths) == n:
            header['CRVAL1'] = float(wavelengths[0])
            header['CDELT1'] = float((wavelengths[-1] - wavelengths[0]) / max(n - 1, 1))
            header['CRPIX1'] = 1.0
            header['CUNIT1'] = 'Angstrom'
        header['NAXIS']  = 1
        header['NAXIS1'] = n
        header.pop('NAXIS2', None)

        # ---- BeSS keywords we can fill in from what the pipeline itself knows ----
        header['CTYPE1']  = 'Wavelength'  # the BeSS standard requires this exact word, not 'WAVE'
        header['OBJNAME'] = header.get('OBJECT', '')
        header['BSS_VHEL'] = 0.0     # no heliocentric velocity correction was applied
        # (heliocentric velocity correction adjusts wavelengths for the
        # Earth's motion relative to the Sun)
        header['BSS_TELL'] = 'none'  # no telluric correction applied (telluric
        # correction removes absorption caused by Earth's own atmosphere)
        header['BSS_COSM'] = 'none'  # no cosmic ray cleaning applied (removing
        # bright specks caused by cosmic rays hitting the detector/plate)
        header['BSS_NORM'] = normaliser_desc if normaliser_desc else 'none'

        # ---- Historical metadata: written only if provided ----
        missing = []
        if date_obs:
            header['DATE-OBS'] = date_obs
        else:
            missing.append('DATE-OBS (--date-obs)')
        if exptime is not None:
            header['EXPTIME'] = float(exptime)
        else:
            missing.append('EXPTIME (--exptime)')
        if observer:
            header['OBSERVER'] = observer
        else:
            missing.append('OBSERVER (--observer)')
        if bss_inst:
            header['BSS_INST'] = bss_inst
        elif telescope or instrume or detnam:
            if telescope: header['TELESCOP'] = telescope
            if instrume:  header['INSTRUME'] = instrume
            if detnam:    header['DETNAM']   = detnam
        else:
            missing.append('BSS_INST (--bss-inst, or --telescope/--instrume/--detnam)')
        if bss_site:
            header['BSS_SITE'] = bss_site
        else:
            missing.append('BSS_SITE (--bss-site)')

        if missing:
            print('Warning: missing historical BeSS metadata, this '
                  'FITS is locally valid but would be rejected by an actual BeSS '
                  'repository until the following fields are provided:')
            for m in missing:
                print(f'    - {m}')

        hdu = fits.PrimaryHDU(flux.astype(np.float32), header=header)
        extensions = [hdu]

        # BUG FIX : the CRVAL1/CDELT1/CRPIX1 header values set above
        # describe a strictly linear mapping from pixel position to
        # wavelength (i.e. they assume wavelength increases by the same
        # fixed amount for every pixel). But waves_calibration.
        # fe_calibration can instead choose a polynomial fit of degree up
        # to 3 (a curved, non-linear relationship, which is realistic for
        # prism-like light dispersion; degree 3 has actually been chosen
        # on real plates during this session). Without the extra data
        # saved below, that non-linearity used to get silently lost: any
        # tool reconstructing wavelengths from the standard linear WCS
        # header keywords (WCS = World Coordinate System, the standard
        # FITS convention for mapping pixel positions to physical units;
        # this includes this pipeline's own average_spectra.py and
        # compare.py) would compute wrong wavelength values for the
        # pixels in the middle of the range whenever the fit wasn't
        # actually degree 1 (linear). So here we save the real, exact
        # per-pixel wavelength array as well, so the true wavelength axis
        # always stays recoverable; CRVAL1/CDELT1/CRPIX1 remain only a
        # best-effort linear approximation, kept for tools that only
        # understand the standard WCS keywords.
        if wavelengths is not None and len(wavelengths) == n:
            wl_hdu = fits.ImageHDU(np.asarray(wavelengths, dtype=np.float64), name='WAVELENGTH')
            wl_hdu.header['COMMENT'] = (
                'Real per-pixel wavelength in Angstrom, exact (possibly non-linear) '
                'axis, prefer this over CRVAL1/CDELT1/CRPIX1, which are only a '
                'linear approximation between the first and last pixel.'
            )
            extensions.append(wl_hdu)

        if reliable_mask is not None and len(reliable_mask) == n:
            mask_hdu = fits.ImageHDU(reliable_mask.astype(np.uint8), name='ETA_RELIABLE')
            mask_hdu.header['COMMENT'] = ('1 = pixel within the range measured by '
                                           'the ETA staircase; 0 = extrapolated beyond it')
            extensions.append(mask_hdu)

        if len(extensions) > 1:
            fits.HDUList(extensions).writeto(output_filename, overwrite=True)
        else:
            hdu.writeto(output_filename, overwrite=True)
