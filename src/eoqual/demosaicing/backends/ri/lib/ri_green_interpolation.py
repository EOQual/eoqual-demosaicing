import numpy as np
import cv2

from ....core.bayer import get_mosaic_masks_ggrb
from .ri_ha_residual import haresidual  # used by GBTF
from .ri_guide_filter_residual import guide_filter_residual  # used by RI, MLRI, and WMLRI


def filter_2d(im, ker):
    """
    convolve the 2d  image (im) with the 2d kernel (ker) and return a 2d  image
    pads the image to preserve the shape by replicating boundaries
    """
    return cv2.filter2D(im,  -1, kernel=ker, borderType=cv2.BORDER_REPLICATE)


def get_gaussian_kernel(sz,sigma):
    """
    returns a 1d Gaussian kernel with standard deviation sigma and support sz 
    """
    return cv2.getGaussianKernel(sz, sigma)


#  Directional weights
def directs_smooth4_kernel(algorithm, sigma):
    """
    outputs the directional smoothing kernels for different 
    demosaicing Algorithms (GBTF, RI, MLRI, WMLRI)
    sigma is ignored by GBTF 
    """
    if algorithm == 'GBTF':
        Ke = np.array([[0, 0, 0, 0, 26, 24, 21, 17, 12]]) / 100
        Kw = np.array([[12, 17, 21, 24, 26, 0, 0, 0, 0]]) / 100
    elif algorithm == 'RI':
        h = get_gaussian_kernel(9, sigma).T
        Ke = np.array([[0, 0, 0, 0, 1, 1, 1, 1, 1]]) * h
        Kw = np.array([[1, 1, 1, 1, 1, 0, 0, 0, 0]]) * h
        Ke = Ke / np.sum(Ke, 1)
        Kw = Kw / np.sum(Kw, 1)
    elif algorithm == 'MLRI':
        h = get_gaussian_kernel(9, sigma).T
        Ke = np.array([[0, 0, 0, 0, 1, 1, 1, 1, 1]]) * h
        Kw = np.array([[1, 1, 1, 1, 1, 0, 0, 0, 0]]) * h
        Ke = Ke / np.sum(Ke, 1)
        Kw = Kw / np.sum(Kw, 1)
    elif algorithm == 'WMLRI':
        h = get_gaussian_kernel(9, sigma).T
        Ke = np.array([[0, 0, 0, 0, 1, 1, 1, 1, 1]]) * h
        Kw = np.array([[1, 1, 1, 1, 1, 0, 0, 0, 0]]) * h
        Ke = Ke / np.sum(Ke, 1)
        Kw = Kw / np.sum(Kw, 1)

    Ks = Ke.T
    Kn = Kw.T
    return Kn, Ks, Ke, Kw


#  Directional weights
def means4_weights(algorithm, difh2, difv2):
    """
    computes the weights used for the directional propagation (S,N,W,E) 
    for different demosaicing Algorithms (GBTF, RI, MLRI, WMLRI) 
    """    
    if algorithm == 'GBTF':
        K = np.multiply(get_gaussian_kernel(5, 2), (get_gaussian_kernel(5, 2)).T)
        Kw = np.array([[1, 0, 0]])
        Ke = np.array([[0, 0, 1]])
    elif algorithm == "RI":
        K = np.ones((5, 5))
        Kw = np.array([[1, 0, 0, 0, 0]])
        Ke = np.array([[0, 0, 0, 0, 1]])
        # 3-tap filters also work quite well
        #Kw = np.array([[1, 0, 0, 0, 0]])
        #Ke = np.array([[0, 0, 0, 0, 1]])
    elif algorithm == "MLRI":
        K = np.ones((3, 3))
        Kw = np.array([[1, 0, 0]])
        Ke = np.array([[0, 0, 1]])
    elif algorithm == "WMLRI":
        K = np.multiply(get_gaussian_kernel(5, 2), (get_gaussian_kernel(5, 2)).T)
        Kw = np.array([[1, 0, 0]])
        Ke = np.array([[0, 0, 1]])

    wh = filter_2d(difh2, K)
    wv = filter_2d(difv2, K)

    Ks = Ke.T
    Kn = Kw.T

    Ww = filter_2d(wh, Kw)
    We = filter_2d(wh, Ke)
    Wn = filter_2d(wv, Kn)
    Ws = filter_2d(wv, Ks)

    Ww = 1 / (Ww * Ww + 1e-32)
    We = 1 / (We * We + 1e-32)
    Ws = 1 / (Ws * Ws + 1e-32)
    Wn = 1 / (Wn * Wn + 1e-32)
 
    return Wn, Ws, We, Ww


def green_interpolation(mosaic, mask, pattern, sigma, algorithm):
    """ 
    green interpolation implementing Residual Interpolation demosaicking 
    algorithms ('GBTF', 'RI', 'MLRI', 'WMLRI')  
    Arguments: 
        mosaic: 3 channel image containing the R G B mosaic
        mask: 3 channel image indicating where the mosaic is set
        pattern: Bayer pattern 'grbg', 'rggb', 'gbrg', 'bggr'
        sigma: directional weight smoothing (ignored by GBTF)
        Algorithm: one of 'GBTF', 'RI', 'MLRI', 'WMLRI'
    Returns: 
        green: the interpolated green channel 
        dif: green residual image
    """
    # raw CFA data
    rawq = np.sum(mosaic, axis=2)

    ### Calculate Horizontal and Vertical Color Differences ###
    # mask
    mask_Gr, mask_Gb, _, _ = get_mosaic_masks_ggrb(pattern, rawq.shape)

    # Algorithm = 'GBTF'
    # Algorithm = 'RI'
    if algorithm == 'GBTF':
        # This functions implements Algorithm 3
        difh, difv, difh2, difv2 = haresidual(rawq, mask, mask_Gr, mask_Gb, mosaic)
    else:
        # This functions implements Algorithm 5
        difh, difv, difh2, difv2 = guide_filter_residual(rawq, mask, mask_Gr, mask_Gb, mosaic, algorithm)

    ## final color differece estimate (last part of the 3rd step)
    # directional weight. These lines implement line 19 of Algorithm 5
    Kn, Ks, Ke, Kw = directs_smooth4_kernel(algorithm, sigma)
    Wn, Ws, We, Ww = means4_weights(algorithm, difh2, difv2)

    # combine directional color differences
    difn = filter_2d(difv, Kn)
    difs = filter_2d(difv, Ks)
    dife = filter_2d(difh, Ke)
    difw = filter_2d(difh, Kw)

    Wt = Ww + We + Wn + Ws
    dif = (Wn * difn + Ws * difs + Ww * difw + We * dife) / Wt

    # Calculate Green by adding bayer raw data (4th step)
    green = dif + rawq

    green = green * (1-mask[:, :, 1]) + rawq * mask[:, :, 1]

    # clip to 0-255
    green = np.clip(green, 0, 255)

    return green, dif

#EOF