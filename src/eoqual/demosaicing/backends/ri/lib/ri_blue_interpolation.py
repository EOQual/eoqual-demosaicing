import numpy as np
import cv2

from .ri_guided_filter_3gf import guidedfilter3gf


def filter_2d(im, ker):
    """
    convolve the 2d  image (im) with the 2d kernel (ker) and return a 2d  image
    pads the image to preserve the shape by replicating boundaries
    """
    return cv2.filter2D(im,  -1, kernel=ker, borderType=cv2.BORDER_REPLICATE)



def blue_interpolation(green, mosaic, mask, pattern, h, v, eps, dif, algorithm):
    """ 
    blue interpolation implementing Residual Interpolation demosaicking
    algorithms ('GBTF', 'RI', 'MLRI', 'WMLRI')  
    Arguments: 
        green: image containing the interpolated green channel
        mosaic: 3 channel image containing the R G B mosaic
        mask: 3 channel image indicating where the mosaic is set
        pattern: Bayer pattern 'grbg', 'rggb', 'gbrg', 'bggr'
        h,v: support of the guided filter
        eps: guided filter regularization (use 0) 
        dif: green residual image (from RIXgreen_interpolation)
        Algorithm: one of 'GBTF', 'RI', 'MLRI', 'WMLRI'
    Returns: 
        blue: the interpolated blue channel 
    """
    if algorithm == 'GBTF':
        # This functions implements Algorithm 4
        P_rb = np.array([[0, 0, -1, 0, -1, 0, 0], 
                        [0, 0, 0, 0, 0, 0, 0], 
                        [-1, 0, 10, 0, 10, 0, -1],
                        [0, 0, 0, 0, 0, 0, 0], 
                        [-1, 0, 10, 0, 10, 0, -1], 
                        [0, 0, 0, 0, 0, 0, 0],
                        [0, 0, -1, 0, -1, 0, 0]]) / 32
        A_knl = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]]) / 4

        blue = mosaic[:, :, 2] + mask[:, :, 0] * (green - filter_2d(dif, P_rb))
        tempimg = mosaic[:, :, 1] - mask[:, :, 1] * filter_2d(green, A_knl)\
                  + mask[:, :, 1] * filter_2d(blue, A_knl)
        blue = blue + tempimg

    else:
        # This functions implements Algorithm 6
        F = np.array([[0, 0, -1, 0, 0], 
                      [0, 0, 0, 0, 0], 
                      [-1, 0, 4, 0, -1], 
                      [0, 0, 0, 0, 0], 
                      [0, 0, -1, 0, 0]])
        H = np.array([[1/4, 1/2, 1/4], [1/2, 1, 1/2], [1/4, 1/2, 1/4]])

        tentative_B = guidedfilter3gf(green, mosaic[:, :, 2], mask[:, :, 2], h, v, eps, algorithm, F)
        tentative_B = np.clip(tentative_B, 0, 255)
        residual_B = mask[:, :, 2] * (mosaic[:, :, 2] - tentative_B)
        residual_B = filter_2d(residual_B, H)
        blue = residual_B + tentative_B

    # blue interpolation
    blue = np.clip(blue, 0, 255)

    return blue




