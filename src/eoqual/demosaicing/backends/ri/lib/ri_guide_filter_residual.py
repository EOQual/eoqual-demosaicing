import numpy as np
import cv2

from .ri_guided_filter_3gf import guidedfilter3gf


def filter_2d(im, ker):
    """
    convolve the 2d  image (im) with the 2d kernel (ker) and return a 2d  image
    pads the image to preserve the shape by replicating boundaries
    """
    return cv2.filter2D(im,  -1, kernel=ker, borderType=cv2.BORDER_REPLICATE)


def guide_filter_residual(rawq, mask, mask_Gr, mask_Gb, mosaic, algorithm):
    """
    Guided filter processing used for the green channel interpolation by residual 
    interpolation algorithms ('GBTF', 'RI', 'MLRI', 'WMLRI')  
    (Algorithm 5)
    """
    mask_R = mask[:, :, 0]
    mask_B = mask[:, :, 2]

    # compute horizontal and vertical interpolations

    ## Due to the particular forms for the filters Kv and Kh 
    ## rawh and rawv always mix values from the same channel. 
    ## This implies that the same convolution can be used for 
    ## each channel by multiplying with the mask. The same 
    ## result could be obtained with the following lines but it's less efficient.
    #guide_R_h = mosaic[:, :, 0] + filter_2d(mosaic[:, :, 0], Kh)  
    #guide_G_h = mosaic[:, :, 1] + filter_2d(mosaic[:, :, 1], Kh) 
    #guide_B_h = mosaic[:, :, 2] + filter_2d(mosaic[:, :, 2], Kh)  
    #
    #guide_R_v = mosaic[:, :, 0] + filter_2d(mosaic[:, :, 0], Kv)  
    #guide_G_v = mosaic[:, :, 1] + filter_2d(mosaic[:, :, 1], Kv)  
    #guide_B_v = mosaic[:, :, 2] + filter_2d(mosaic[:, :, 2], Kv)  
    Kh = np.array([[1/2, 0, 1/2]])
    Kv = Kh.T
    rawh = filter_2d(rawq, Kh)
    rawv = filter_2d(rawq, Kv)

    guide_G_h = mosaic[:, :, 1] + rawh * mask[:, :, 0] + rawh * mask[:, :, 2]
    guide_R_h = mosaic[:, :, 0] + rawh * mask_Gr
    guide_B_h = mosaic[:, :, 2] + rawh * mask_Gb

    guide_G_v = mosaic[:, :, 1] + rawv * mask[:, :, 0] + rawv * mask[:, :, 2]
    guide_R_v = mosaic[:, :, 0] + rawv * mask_Gb
    guide_B_v = mosaic[:, :, 2] + rawv * mask_Gr

    # tentative image
    # Algorithm = 'WMLRI'
    if algorithm == 'RI':
        h = 5
        v = 0
    elif algorithm == 'MLRI':
        h = 3
        v = 3
    elif algorithm == 'WMLRI':
        h = 3
        v = 3

    eps = 0
    F = np.array([[-1, 0, 2, 0, -1]])
    FT = F.T

    # apply the guided filtering algorithm to each directional inteprolation
    tentative_R_h  = guidedfilter3gf(guide_G_h, mosaic[:, :, 0]         , mask_R , h, v, eps, algorithm, F)
    tentative_Gr_h = guidedfilter3gf(guide_R_h, mosaic[:, :, 1] * mask_Gr, mask_Gr, h, v, eps, algorithm, F)
    tentative_Gb_h = guidedfilter3gf(guide_B_h, mosaic[:, :, 1] * mask_Gb, mask_Gb, h, v, eps, algorithm, F)
    tentative_B_h  = guidedfilter3gf(guide_G_h, mosaic[:, :, 2]         , mask_B , h, v, eps, algorithm, F)

    tentative_R_v  = guidedfilter3gf(guide_G_v, mosaic[:, :, 0]         , mask_R , v, h, eps, algorithm, FT)
    tentative_Gr_v = guidedfilter3gf(guide_R_v, mosaic[:, :, 1] * mask_Gb, mask_Gb, v, h, eps, algorithm, FT)
    tentative_Gb_v = guidedfilter3gf(guide_B_v, mosaic[:, :, 1] * mask_Gr, mask_Gr, v, h, eps, algorithm, FT)
    tentative_B_v  = guidedfilter3gf(guide_G_v, mosaic[:, :, 2]         , mask_B , v, h, eps, algorithm, FT)

    tentative_Gr_h = np.clip(tentative_Gr_h, 0, 255)
    tentative_Gr_v = np.clip(tentative_Gr_v, 0, 255)
    tentative_Gb_h = np.clip(tentative_Gb_h, 0, 255)
    tentative_Gb_v = np.clip(tentative_Gb_v, 0, 255)
    tentative_R_h = np.clip(tentative_R_h, 0, 255)
    tentative_R_v = np.clip(tentative_R_v, 0, 255)
    tentative_B_h = np.clip(tentative_B_h, 0, 255)
    tentative_B_v = np.clip(tentative_B_v, 0, 255)

    # residual
    residual_Gr_h = (mosaic[:, :, 1] - tentative_Gr_h) * mask_Gr
    residual_Gb_h = (mosaic[:, :, 1] - tentative_Gb_h) * mask_Gb
    residual_R_h = (mosaic[:, :, 0] - tentative_R_h) * mask_R
    residual_B_h = (mosaic[:, :, 2] - tentative_B_h) * mask_B
    residual_Gr_v = (mosaic[:, :, 1] - tentative_Gr_v) * mask_Gb
    residual_Gb_v = (mosaic[:, :, 1] - tentative_Gb_v) * mask_Gr
    residual_R_v = (mosaic[:, :, 0] - tentative_R_v) * mask_R
    residual_B_v = (mosaic[:, :, 2] - tentative_B_v) * mask_B

    # residual interpolation
    residual_Gr_h = filter_2d(residual_Gr_h, Kh)
    residual_Gb_h = filter_2d(residual_Gb_h, Kh)
    residual_R_h = filter_2d(residual_R_h, Kh)
    residual_B_h = filter_2d(residual_B_h, Kh)

    residual_Gr_v = filter_2d(residual_Gr_v, Kv)
    residual_Gb_v = filter_2d(residual_Gb_v, Kv)
    residual_R_v = filter_2d(residual_R_v, Kv)
    residual_B_v = filter_2d(residual_B_v, Kv)

    # add tentative image
    Gr_h = (tentative_Gr_h + residual_Gr_h) * mask_R
    Gb_h = (tentative_Gb_h + residual_Gb_h) * mask_B
    Rh = (tentative_R_h + residual_R_h) * mask_Gr
    Bh = (tentative_B_h + residual_B_h) * mask_Gb
    Gr_v = (tentative_Gr_v + residual_Gr_v) * mask_R
    Gb_v = (tentative_Gb_v + residual_Gb_v) * mask_B
    Rv = (tentative_R_v + residual_R_v) * mask_Gb
    Bv = (tentative_B_v + residual_B_v) * mask_Gr

    Gr_h = np.clip(Gr_h, 0, 255)
    Gr_v = np.clip(Gr_v, 0, 255)
    Gb_h = np.clip(Gb_h, 0, 255)
    Gb_v = np.clip(Gb_v, 0, 255)
    Rh = np.clip(Rh, 0, 255)
    Rv = np.clip(Rv, 0, 255)
    Bh = np.clip(Bh, 0, 255)
    Bv = np.clip(Bv, 0, 255)

    # vertical and horizontal color difference
    difh = mosaic[:, :, 1] + Gr_h + Gb_h - mosaic[:, :, 0] - mosaic[:, :, 2] - Rh - Bh
    difv = mosaic[:, :, 1] + Gr_v + Gb_v - mosaic[:, :, 0] - mosaic[:, :, 2] - Rv - Bv

    ###  Combine Vertical and Horizontal Color Differences ###
    # color difference gradient
    Kh = np.array([[1, 0, -1]])
    Kv = Kh.T
    difh2 = abs(filter_2d(difh, Kh))
    difv2 = abs(filter_2d(difv, Kv))

    return difh, difv, difh2, difv2

#EOF