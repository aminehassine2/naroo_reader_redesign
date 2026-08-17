from astropy.io.fits import open
import cv2
import numpy as np

### This module is meant to be reused from other files. It contains
### general-purpose helper functions for image and data processing,
### things like shrinking (compressing) an image, rotating it, and
### searching for peaks in a 1D signal.

# Wavelengths (in Angstrom, a unit of length used for light wavelengths)
# of the Balmer series, a set of specific wavelengths at which hydrogen
# atoms absorb or emit light, commonly seen as dark or bright lines in a
# star's spectrum. These are "air wavelengths": light travels very
# slightly slower through air than through vacuum, which shifts the
# measured wavelength by a tiny, well-known amount, so there are two
# close but different standard values (air vs vacuum) for each line,
# this file consistently uses the air convention.
#
# This dictionary is meant to be the single source of truth for these
# values. They used to be duplicated independently in main.py (in a
# plot-marker dictionary covering Hbeta-Hzeta, and separately in a
# BALMER_LINES_A list used for continuum exclusion, covering Halpha
# through H10) and again in compare.py (another plot-marker dictionary).
# Keeping separate copies let two of the values (Hepsilon and Hzeta)
# drift very slightly apart between copies (3970.07 vs 3970.08, and
# 3889.05 vs 3889.06 Angstrom). The values below come from the standard
# tables of air-wavelength Balmer values, and match the same AIR
# convention already used by the iron (Fe) calibration reference tables
# (calibration/OHP_Fe*.calib).
BALMER_LINES_AIR_A = {
    'Hα': 6562.79,
    'Hβ': 4861.35,
    'Hγ': 4340.47,
    'Hδ': 4101.74,
    'Hε': 3970.08,
    'Hζ': 3889.06,
    'Hη': 3835.38,
    'Hθ': 3797.90,
}


class utils:
    def __init__( self ):
        pass

    def compress( self , data , factor ): 
        """
        Shrink the data by a factor of 2**factor (e.g. factor=1 halves
        the size, factor=2 quarters it), by dropping every other row and
        column, `factor` times in a row.
        """
        if not isinstance( data , np.ndarray ) and not isinstance( data , list ):
            raise ValueError( 'data must be a list, ' + type( data ) + ' given' )
        if not isinstance( factor , int ):
            raise ValueError( 'factor must be an integer, ' + type( factor ) + ' given' )

        for _ in range( factor ):
            data = np.compress( [ True , False ] * ( data.shape[1] // 2 ) , data , axis = 1 )
            data = np.compress( [ True , False ] * ( data.shape[0] // 2 ) , data , axis = 0 )

        return data
    def big_to_small( self , indexes , factor ): ## remap point coordinates from the original (large) scale to the compressed (small) scale
        """
        Convert the coordinate of a point in the original, uncompressed
        data into the matching coordinate in the compressed data (i.e.
        after compress() was applied with the same factor). Note that
        this loses some precision, since several original coordinates
        can map to the same compressed one!
        """
        if not isinstance( indexes , int ) and not isinstance( indexes , list ) and not isinstance( indexes , np.ndarray ):
            raise ValueError( 'indexes must be an integer or a list, ' + type( indexes ) + ' given' )
        if not isinstance( factor , int ):
            raise ValueError( 'factor must be an integer' )

        if isinstance( indexes , int ) or isinstance( indexes , np.ndarray ):
            return indexes // ( 2 ** factor )

        for i in range( len( indexes ) ):
            indexes[i] = self.big_to_small( indexes[i] , factor )

        return indexes
    def small_to_big( self , indexes , factor ): ## remap point coordinates from the compressed (small) scale back to the original (large) scale
        """
        Convert the coordinate of a point in the compressed data into
        the matching coordinate in the original, uncompressed data.
        """
        if not isinstance( indexes , int ) and not isinstance( indexes , list ) and not isinstance( indexes , np.ndarray ):
            raise ValueError( 'indexes must be an integer or a list, ' + type( indexes ) + ' given' )
        if not isinstance( factor , int ):
            raise ValueError( 'factor must be an integer' )

        if isinstance( indexes , int ):
            return int( indexes * 2 ** factor )
        if isinstance( indexes , np.ndarray ):
            return ( indexes * 2 ** factor ).astype( int )

        for i in range( len( indexes ) ):
            indexes[i] = self.small_to_big( indexes[i] , factor )

        return indexes
    
    def check_side( self,data , point , tolerance ): ## check the intensity of the neighboring points
        """
        Return the coordinates of the neighboring points (up, down,
        left, right) of the given point whose intensity is within
        `tolerance` of the given point's own intensity.
        """
        if not isinstance( data , np.ndarray ) and not isinstance( data , list ):
            raise ValueError( 'data must be a list, ' + type( data ) + ' given' )
        if not isinstance( point , np.ndarray ) and not isinstance( point , tuple ) and not isinstance( point , list ):
            raise ValueError( 'point must be a tuple, ' + type( point ) + ' given' )
        if not isinstance( tolerance , int ) and not isinstance( tolerance , float ):
            raise ValueError( 'tolerance must be a number, ' + type( tolerance ) + ' given' )
        # A point outside the data's own bounds has no neighbors to check
        if not (0 <= point[0] < data.shape[0] and 0 <= point[1] < data.shape[1]):
            return []
        positions , intensity = [] , data[ tuple( point ) ]
        if 0 <= point[0] < data.shape[0] - 1 and intensity - tolerance <= data[ point[0] + 1 , point[1] ] <= intensity + tolerance:
            positions.append( [ point[0] + 1 , point[1] ] )
        if 0 < point[0] < data.shape[0] and intensity - tolerance <= data[ point[0] - 1 , point[1] ] <= intensity + tolerance:
            positions.append( [ point[0] - 1 , point[1] ] )
        if 0 <= point[1] < data.shape[1] - 1 and intensity - tolerance <= data[ point[0] , point[1] + 1 ] <= intensity + tolerance:
            positions.append( [ point[0] , point[1] + 1 ] )
        if 0 < point[1] < data.shape[1] and intensity - tolerance <= data[ point[0] , point[1] - 1 ] <= intensity + tolerance:
            positions.append( [ point[0] , point[1] - 1 ] )
        return positions
    def fill( self, data , point , tolerance , limit = 100000 ):
        """
        Flood fill: starting from `point`, repeatedly spread out to
        neighboring points whose intensity is within `tolerance` of
        their neighbor's, and return the coordinates of every point
        reached this way. This effectively finds the connected region
        of similar-intensity pixels around the starting point. Stops
        early after `limit` points to avoid running forever on a huge
        or poorly-bounded region.
        """
        if not isinstance( data , np.ndarray ) and not isinstance( data , list ):
            raise ValueError( 'data must be a list, ' + type( data ) + ' given' )
        if not isinstance( point , np.ndarray ) and not isinstance( point , tuple ) and not isinstance( point , list ):
            raise ValueError( 'point must be a tuple, ' + type( point ) + ' given' )
        if not isinstance( tolerance , int ) and not isinstance( tolerance , float ):
            raise ValueError( 'tolerance must be a number, ' + type( tolerance ) + ' given' )
        if not isinstance( limit , int ):
            raise ValueError( 'limit must be an integer, ' + type( limit ) + ' given' )

        taken_point = []
        new_points  = [ point ]
        i           = 0
        while len( new_points ) != 0 and i < limit:
            point = new_points.pop(0)
            taken_point.append( point )
            for position in self.check_side( data , point , tolerance ):
                if not position in new_points and not position in taken_point:
                    new_points.append( position )
            i += 1
        return np.array( taken_point )
    def point( self, index_1 , index_2 , axis = 'x' ): 
        """
        Combine index_1 and index_2 into a [row, column]-style coordinate
        pair, in the order that matches the given axis convention (i.e.
        which of the two indexes represents "x" and which represents "y").
        """
        if not isinstance( index_1 , int ):
            raise ValueError( 'index_1 must be an integer, ' + type( index_1 ) + ' given' )
        if not isinstance( index_2 , int ):
            raise ValueError( 'index_2 must be an integer, ' + type( index_2 ) + ' given' )
        if not isinstance( axis , str ):
            raise ValueError( 'axis must be a string, ' + type( axis ) + ' given' )
        if axis not in [ 'x' , 'y' ]:
            raise ValueError( 'axis must be "x" or "y", ' + axis + ' given' )
        if axis == 'x':
            return [ index_2 , index_1 ]
        return [ index_1 , index_2 ]
    def find_point(self, list_ , index , axis = 'x' , threshold = 0.5 ):
        """
        Given a 1D profile of values (list_) along one line of the data,
        find the position(s) where a fill/flood-fill operation should
        start along that line, based on where the (smoothed) profile
        crosses the given threshold.
        """
        if not isinstance( list_ , list ) and not isinstance( list_ , np.ndarray ):
            raise ValueError( 'list_ must be a list, ' + type( list_ ) + ' given' )
        if not isinstance( index , int ):
            raise ValueError( 'index must be an integer, ' + type( index ) + ' given' )
        if not isinstance( axis , str ):
            raise ValueError( 'axis must be a string, ' + type( axis ) + ' given' )
        if axis not in [ 'x' , 'y' ]:
            raise ValueError( 'axis must be "x" or "y", ' + axis + ' given' )
        if not isinstance( threshold , float ):
            raise ValueError( 'threshold must be a float, ' + type( threshold ) + ' given' )

        mean = np.mean( list_ )
        ampl = np.max( list_ ) - np.min( list_ )

        if ampl < mean / 2:
            return [ self.point( index , 0 , axis ) ]
        else:
            points = []

            list_  = np.convolve( list_ , np.ones( 100 ) , 'same' )
            list_ -= np.min( list_ )
            list_ /= np.max( list_ )

            i , inside , size = 0 , False , 0
            while i < len( list_ ):
                if list_[ i ] > threshold and not inside:
                    points.append( self.point( index , i , axis ) )
                    inside = True
                    size   = 0
                elif list_[ i ] < threshold and inside:
                    size += 1
                    if size > 0.01 * len( list_ ): # low sensitivity: ignore short dips below the threshold
                        inside = False
                i += 1
        return points
    def consecutive( self, list_ ):
        """
        Split a sorted list of integers into groups, where each group is
        a run of consecutive integers (each one exactly 1 more than the
        previous), e.g. [1, 2, 3, 7, 8] becomes [[1, 2, 3], [7, 8]].
        """
        if not isinstance( list_ , list ) and not isinstance( list_ , np.ndarray ):
            raise ValueError( 'list_ must be a list, ' + type( list_ ) + ' given' )
        if len( list_ ) == 0:
            return list_
        index = self.last_consecutive( list_ )
        if index == len( list_ ) - 1:
            return [ list_ ]
        return [ list_[ : index + 1 ] ] + self.consecutive( list_[ index + 1 : ] ) # happy recursion \o/
    def last_consecutive( self, list_ ):
        """
        Return the index of the last element of the first run of
        consecutive integers at the start of the (sorted) list, i.e.
        where that first run stops being consecutive. Uses a binary
        search (repeatedly halving the search range) instead of scanning
        one by one, since a value at index i is consecutive with the
        start of the list exactly when list_[i] - list_[0] == i.
        """
        if not isinstance( list_ , list ) and not isinstance( list_ , np.ndarray ):
            raise ValueError( 'list_ must be a list, ' + type( list_ ) + ' given' )
        first , lower , greater = list_[0] , 0 , len( list_ )
        i = lower + ( greater - lower ) // 2
        while greater - lower != 0:
            i = lower + ( greater - lower ) // 2
            if list_[ i ] - first != i: # this index is past the end of the consecutive run
                greater = i
            else:
                if i != len( list_ ) - 1:
                    if list_[ i ] + 1 != list_[ i + 1 ]: # next value breaks the run, so we've found the end
                        break
                    lower = i
                else: # still consecutive and this is the last element, so the whole list is consecutive
                    break
        return i
    
    def same_value( self, list_ ):
        """
        Split a sorted list into groups where each group contains one
        repeated value, e.g. [1, 1, 2, 2, 2, 3] becomes
        [[1, 1], [2, 2, 2], [3]].
        """
        if not isinstance( list_ , list ) and not isinstance( list_ , np.ndarray ):
            raise ValueError( 'list_ must be a list, ' + type( list_ ) + ' given' )
        if len( list_ ) == 0:
            return list_
        counter = np.arange( 1 , len( list_ ) )
        return np.split( list_ , counter[ list_[ 1 : ] != list_[ : - 1 ] ] )
    
    def last_same_value( self, list_ ):
        """
        Return the index of the last element in the first run of equal
        values at the start of the (sorted) list.
        """
        if not isinstance( list_ , list ) and not isinstance( list_ , np.ndarray ):
            raise ValueError( 'list_ must be a list, ' + type( list_ ) + ' given' )
        value = list_[0]
        return np.argwhere( list_ == value ).max()
    
    def rotate( self,image , angle ): 
        """
        Rotate the given image by the given angle (in degrees), around
        its own center, keeping the image the same size.
        """
        height , width = image.shape[ : 2 ]
        cX , cY        = ( width // 2 , height // 2 )
        matrix         = cv2.getRotationMatrix2D( ( cX , cY ) , angle , 1 )
        return cv2.warpAffine( image , matrix , ( width , height ) , flags = cv2.INTER_NEAREST )
    
    def retrieve_peaks( self, data , window_size = 5 , error_coef = 1.05 , max_window_size = 30 , min_successive = 2 ):
        """
        Find the approximate positions of peaks in a 1D signal (data),
        such as a spectrum. Works by smoothing the signal's log-energy
        (a measure of how strong the signal is at each point) with a
        moving-average window and picking out the regions that stand out
        clearly above the average. The window size is grown step by step
        until the detected peaks stop changing for `min_successive`
        window sizes in a row (or `max_window_size` is reached), so the
        result isn't overly sensitive to the exact smoothing window used.
        """
        spectral_energy    = np.log( data ** 2 )
        error_thr          = error_coef / np.median( spectral_energy )

        average_window = np.convolve(
            spectral_energy       ,
            np.ones( window_size ),
            'same'                ,
        ) / window_size
        average_energy = np.mean( average_window )
        peaks          = np.where(
            average_window / average_energy ** 2 > error_thr
        )[0]
        peaks          = [
            np.mean( peak ) for peak in self.consecutive( peaks )
        ]
        successive = 0

        while successive < min_successive and window_size < max_window_size:
            average_window = np.convolve(
                spectral_energy       ,
                np.ones( window_size ),
                'same'                ,
            ) / window_size
            average_energy = np.mean( average_window )
            new_peaks      = np.where(
                average_window / average_energy ** 2 > error_thr
            )[0]
            new_peaks = [
                np.mean( peak ) for peak in self.consecutive( new_peaks )
            ]

            if len( peaks ) == len( new_peaks ):
                successive += 1
            else:
                successive = 0
                peaks      = new_peaks
            window_size += 1
        return peaks
    def near_value( self, list_ , value ):
        """
        Find where the list's values cross the given value, i.e. where
        two consecutive values in the list go from below `value` to
        above it, or vice versa. For each crossing, the returned index
        is linearly interpolated between the two neighboring list
        positions (so it can fall between two integers, marking where
        exactly between them the crossing happens). Points where the
        list is exactly equal to `value` are also included. Returns all
        of these indexes, sorted.
        """
        change = np.where( np.diff( np.sign( list_ - value ) ) != 0 ) # where the sign of (list_ - value) flips: a crossing point
        index  = change + (
            value - list_[ change ]
        ) / (
            list_[ change + np.ones_like( change ) ] - list_[ change ]
        ) # linear interpolation to get a fractional index at the crossing
        index = np.append( index , np.where( list_ == value ) )
        return np.round( np.sort( index ) ).astype( int ) # sort

    