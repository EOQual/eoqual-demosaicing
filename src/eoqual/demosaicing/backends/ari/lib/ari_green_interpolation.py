import numpy as np
import cv2

from ....core.bayer import get_mosaic_masks_ggrb
from .ari_guided_filter import guidedfilter
from .ari_guided_filter_mlri import guidedfilter_mlri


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


# This functions implements Algorithm 7 and 8
def ari_green_interpolation(mosaic, mask, pattern, eps):
    """
    green interpolation for the ARI (Adaptive Residual Interpolation) demosaicking algorithm
    Arguments: 
        mosaic: 3 channel image containing the R G B mosaic
        mask: 3 channel image indicating where the mosaic is set
        pattern: Bayer pattern 'grbg', 'rggb', 'gbrg', 'bggr'
        eps: regularization parameter (recommended: 1e-10)
    Returns: 
        green: the interpolated green channel 
    """
    # raw CFA data
    rawq = np.sum(mosaic, axis=2)

    # mask 
    mask_Gr, mask_Gb, mask_R, mask_B = get_mosaic_masks_ggrb(pattern, rawq.shape)

    M_rh = mask_R  + mask_Gr
    M_bh = mask_B  + mask_Gb
    M_rv = mask_R  + mask_Gb
    M_bv = mask_B  + mask_Gr

    # Step (i): iterative directional interpolation (Algo 7 line 8-10)
    ## Due to the particular forms for the filters Kv and Kh 
    ## rawh and rawv always mix values from the same channel. 
    ## This implies that the same filtering can be used for 
    ## each channel by multiplying with the mask.
    Kh = np.array([[1/2, 0, 1/2]])
    Kv = Kh.T

    rawh = filter_2d(rawq, Kh)
    rawv = filter_2d(rawq, Kv)

    # horizontal direction  (Algo 7 line 8)
    guide_Gr_h = mosaic[:, :, 1] * mask_Gr + rawh * mask_R 
    guide_Gb_h = mosaic[:, :, 1] * mask_Gb + rawh * mask_B 
    guide_R_h = mosaic[:, :, 0] + rawh * mask_Gr
    guide_B_h = mosaic[:, :, 2] + rawh * mask_Gb

    # vertical direction
    guide_Gr_v = mosaic[:, :, 1] * mask_Gb + rawv * mask_R 
    guide_Gb_v = mosaic[:, :, 1] * mask_Gr + rawv * mask_B 
    guide_R_v = mosaic[:, :, 0] + rawv * mask_Gb
    guide_B_v = mosaic[:, :, 2] + rawv * mask_Gr

    # initial guided filter window size for RI
    h = 2
    v = 1

    # initial guided filter window size for MLRI
    h2 = 4
    v2 = 0

    # maximum iteration number
    itnum = 11

    # initialization of horizontal and vertical iteration criteria (Algo 7 line 11)
    RI_w2h = np.ones(mask_Gr.shape) * 1e32
    RI_w2v = np.ones(mask_Gr.shape) * 1e32

    MLRI_w2h = np.ones(mask_Gr.shape) * 1e32
    MLRI_w2v = np.ones(mask_Gr.shape) * 1e32

    # initial guide image for RI  (Algo 7 line 8)
    RI_guide_Gr_h = guide_Gr_h
    RI_guide_Gb_h = guide_Gb_h
    RI_guide_R_h = guide_R_h
    RI_guide_B_h = guide_B_h
    RI_guide_Gr_v = guide_Gr_v
    RI_guide_Gb_v = guide_Gb_v
    RI_guide_R_v = guide_R_v
    RI_guide_B_v = guide_B_v

    # initial guide image for MLRI
    MLRI_guide_Gr_h = guide_Gr_h
    MLRI_guide_Gb_h = guide_Gb_h
    MLRI_guide_R_h = guide_R_h
    MLRI_guide_B_h = guide_B_h
    MLRI_guide_Gr_v = guide_Gr_v
    MLRI_guide_Gb_v = guide_Gb_v
    MLRI_guide_R_v = guide_R_v
    MLRI_guide_B_v = guide_B_v

    # initialization of interpolated G values  (Algo 7 line 10)
    RI_Gh = guide_Gr_h + guide_Gb_h
    RI_Gv = guide_Gr_v + guide_Gb_v
    MLRI_Gh = guide_Gr_h + guide_Gb_h
    MLRI_Gv = guide_Gr_v + guide_Gb_v

    # Iterative horizontal and vertical interpolation
    for ittime in range(itnum):
        # generate horizontal and vertical tentative estimate (Algo 7 line 17)
        RI_tentative_Gr_h = guidedfilter(RI_guide_R_h, RI_guide_Gr_h, M_rh, h, v, eps, direction='HV')
        RI_tentative_Gb_h = guidedfilter(RI_guide_B_h, RI_guide_Gb_h, M_bh, h, v, eps, direction='HV')
        RI_tentative_R_h = guidedfilter(RI_guide_Gr_h, RI_guide_R_h, M_rh, h, v, eps, direction='HV')
        RI_tentative_B_h = guidedfilter(RI_guide_Gb_h, RI_guide_B_h, M_bh, h, v, eps, direction='HV')
        RI_tentative_Gr_v = guidedfilter(RI_guide_R_v, RI_guide_Gr_v, M_rv, v, h, eps, direction='HV')
        RI_tentative_Gb_v = guidedfilter(RI_guide_B_v, RI_guide_Gb_v, M_bv, v, h, eps, direction='HV')
        RI_tentative_R_v = guidedfilter(RI_guide_Gr_v, RI_guide_R_v, M_rv, v, h, eps, direction='HV')
        RI_tentative_B_v = guidedfilter(RI_guide_Gb_v, RI_guide_B_v, M_bv, v, h, eps, direction='HV')

        # generate horizontal tentative estimate by MLRI (Algo 7 line 17)
        Fh = -np.array([[-1, 0, 2, 0, -1]])
        MLRI_tentative_R_h = guidedfilter_mlri(MLRI_guide_Gr_h, MLRI_guide_R_h, M_rh, mask_R , h2, v2, eps, direction='HV', F=Fh)
        MLRI_tentative_B_h = guidedfilter_mlri(MLRI_guide_Gb_h, MLRI_guide_B_h, M_bh, mask_B , h2, v2, eps, direction='HV', F=Fh)
        MLRI_tentative_Gr_h = guidedfilter_mlri(MLRI_guide_R_h, MLRI_guide_Gr_h, M_rh, mask_Gr, h2, v2, eps, direction='HV', F=Fh)
        MLRI_tentative_Gb_h = guidedfilter_mlri(MLRI_guide_B_h, MLRI_guide_Gb_h, M_bh, mask_Gb, h2, v2, eps, direction='HV', F=Fh)

        # generate vertical tentative estimate by MLRI (Algo 7 line 17)
        Fv = Fh.T
        MLRI_tentative_R_v = guidedfilter_mlri(MLRI_guide_Gr_v, MLRI_guide_R_v, M_rv, mask_R , v2, h2, eps, direction='HV', F=Fv)
        MLRI_tentative_B_v = guidedfilter_mlri(MLRI_guide_Gb_v, MLRI_guide_B_v, M_bv, mask_B , v2, h2, eps, direction='HV', F=Fv)
        MLRI_tentative_Gr_v = guidedfilter_mlri(MLRI_guide_R_v, MLRI_guide_Gr_v, M_rv, mask_Gb, v2, h2, eps, direction='HV', F=Fv)
        MLRI_tentative_Gb_v = guidedfilter_mlri(MLRI_guide_B_v, MLRI_guide_Gb_v, M_bv, mask_Gr, v2, h2, eps, direction='HV', F=Fv)

        # calculate residuals of RI and MLRI (Algo 7 line 18)
        RI_residual_Gr_h = (mosaic[:, :, 1] - RI_tentative_Gr_h) * mask_Gr
        RI_residual_Gb_h = (mosaic[:, :, 1] - RI_tentative_Gb_h) * mask_Gb
        RI_residual_R_h = (mosaic[:, :, 0] - RI_tentative_R_h) * mask_R 
        RI_residual_B_h = (mosaic[:, :, 2] - RI_tentative_B_h) * mask_B 
        RI_residual_Gr_v = (mosaic[:, :, 1] - RI_tentative_Gr_v) * mask_Gb
        RI_residual_Gb_v = (mosaic[:, :, 1] - RI_tentative_Gb_v) * mask_Gr
        RI_residual_R_v = (mosaic[:, :, 0] - RI_tentative_R_v) * mask_R 
        RI_residual_B_v = (mosaic[:, :, 2] - RI_tentative_B_v) * mask_B 
        MLRI_residual_Gr_h = (mosaic[:, :, 1] - MLRI_tentative_Gr_h) * mask_Gr
        MLRI_residual_Gb_h = (mosaic[:, :, 1] - MLRI_tentative_Gb_h) * mask_Gb
        MLRI_residual_R_h = (mosaic[:, :, 0] - MLRI_tentative_R_h) * mask_R 
        MLRI_residual_B_h = (mosaic[:, :, 2] - MLRI_tentative_B_h) * mask_B 
        MLRI_residual_Gr_v = (mosaic[:, :, 1] - MLRI_tentative_Gr_v) * mask_Gb
        MLRI_residual_Gb_v = (mosaic[:, :, 1] - MLRI_tentative_Gb_v) * mask_Gr
        MLRI_residual_R_v = (mosaic[:, :, 0] - MLRI_tentative_R_v) * mask_R 
        MLRI_residual_B_v = (mosaic[:, :, 2] - MLRI_tentative_B_v) * mask_B 

        # horizontal and vertical linear interpolation of residuals (Algo 7 line 19)
        Kh = np.array([[1 / 2, 1, 1 / 2]])
        RI_residual_Gr_h = filter_2d(RI_residual_Gr_h, Kh )
        RI_residual_Gb_h = filter_2d(RI_residual_Gb_h, Kh )
        RI_residual_R_h = filter_2d(RI_residual_R_h, Kh )
        RI_residual_B_h = filter_2d(RI_residual_B_h, Kh )
        MLRI_residual_Gr_h = filter_2d(MLRI_residual_Gr_h, Kh )
        MLRI_residual_Gb_h = filter_2d(MLRI_residual_Gb_h, Kh )
        MLRI_residual_R_h = filter_2d(MLRI_residual_R_h, Kh )
        MLRI_residual_B_h = filter_2d(MLRI_residual_B_h, Kh )

        Kv = Kh.T
        RI_residual_Gr_v = filter_2d(RI_residual_Gr_v, Kv )
        RI_residual_Gb_v = filter_2d(RI_residual_Gb_v, Kv )
        RI_residual_R_v = filter_2d(RI_residual_R_v, Kv )
        RI_residual_B_v = filter_2d(RI_residual_B_v, Kv )
        MLRI_residual_Gr_v = filter_2d(MLRI_residual_Gr_v, Kv )
        MLRI_residual_Gb_v = filter_2d(MLRI_residual_Gb_v, Kv )
        MLRI_residual_R_v = filter_2d(MLRI_residual_R_v, Kv )
        MLRI_residual_B_v = filter_2d(MLRI_residual_B_v, Kv )

        # add tentative estimate (Algo 7 line 20)
        RI_Gr_h = (RI_tentative_Gr_h + RI_residual_Gr_h) * mask_R 
        RI_Gb_h = (RI_tentative_Gb_h + RI_residual_Gb_h) * mask_B 
        RI_Rh = (RI_tentative_R_h + RI_residual_R_h) * mask_Gr
        RI_Bh = (RI_tentative_B_h + RI_residual_B_h) * mask_Gb
        RI_Gr_v = (RI_tentative_Gr_v + RI_residual_Gr_v) * mask_R 
        RI_Gb_v = (RI_tentative_Gb_v + RI_residual_Gb_v) * mask_B 
        RI_Rv = (RI_tentative_R_v + RI_residual_R_v) * mask_Gb
        RI_Bv = (RI_tentative_B_v + RI_residual_B_v) * mask_Gr
        MLRI_Gr_h = (MLRI_tentative_Gr_h + MLRI_residual_Gr_h) * mask_R 
        MLRI_Gb_h = (MLRI_tentative_Gb_h + MLRI_residual_Gb_h) * mask_B 
        MLRI_Rh = (MLRI_tentative_R_h + MLRI_residual_R_h) * mask_Gr
        MLRI_Bh = (MLRI_tentative_B_h + MLRI_residual_B_h) * mask_Gb
        MLRI_Gr_v = (MLRI_tentative_Gr_v + MLRI_residual_Gr_v) * mask_R 
        MLRI_Gb_v = (MLRI_tentative_Gb_v + MLRI_residual_Gb_v) * mask_B 
        MLRI_Rv = (MLRI_tentative_R_v + MLRI_residual_R_v) * mask_Gr
        MLRI_Bv = (MLRI_tentative_B_v + MLRI_residual_B_v) * mask_Gr

        # Step(ii): adaptive selection of iteration at each pixel
        # calculate iteration criteria  (Algo 7 line 4)
        RI_cri_Gr_h = (RI_guide_Gr_h - RI_tentative_Gr_h) * M_rh
        RI_cri_Gb_h = (RI_guide_Gb_h - RI_tentative_Gb_h) * M_bh
        RI_cri_R_h = (RI_guide_R_h - RI_tentative_R_h) * M_rh
        RI_cri_B_h = (RI_guide_B_h - RI_tentative_B_h) * M_bh
        RI_cri_Gr_v = (RI_guide_Gr_v - RI_tentative_Gr_v) * M_rv
        RI_cri_Gb_v = (RI_guide_Gb_v - RI_tentative_Gb_v) * M_bv
        RI_cri_R_v = (RI_guide_R_v - RI_tentative_R_v) * M_rv
        RI_cri_B_v = (RI_guide_B_v - RI_tentative_B_v) * M_bv
        MLRI_cri_Gr_h = (MLRI_guide_Gr_h - MLRI_tentative_Gr_h) * M_rh
        MLRI_cri_Gb_h = (MLRI_guide_Gb_h - MLRI_tentative_Gb_h) * M_bh
        MLRI_cri_R_h = (MLRI_guide_R_h - MLRI_tentative_R_h) * M_rh
        MLRI_cri_B_h = (MLRI_guide_B_h - MLRI_tentative_B_h) * M_bh
        MLRI_cri_Gr_v = (MLRI_guide_Gr_v - MLRI_tentative_Gr_v) * M_rv
        MLRI_cri_Gb_v = (MLRI_guide_Gb_v - MLRI_tentative_Gb_v) * M_bv
        MLRI_cri_R_v = (MLRI_guide_R_v - MLRI_tentative_R_v) * M_rv
        MLRI_cri_B_v = (MLRI_guide_B_v - MLRI_tentative_B_v) * M_bv

        # calculate gradient of iteration criteria (Algo 8 line 5)
        Fh = np.array([[-1, 0, 1]])
        RI_difcri_Gr_h = abs(filter_2d(RI_cri_Gr_h, Fh ))
        RI_difcri_Gb_h = abs(filter_2d(RI_cri_Gb_h, Fh ))
        RI_difcri_R_h = abs(filter_2d(RI_cri_R_h, Fh ))
        RI_difcri_B_h = abs(filter_2d(RI_cri_B_h, Fh ))
        MLRI_difcri_Gr_h = abs(filter_2d(MLRI_cri_Gr_h, Fh ))
        MLRI_difcri_Gb_h = abs(filter_2d(MLRI_cri_Gb_h, Fh ))
        MLRI_difcri_R_h = abs(filter_2d(MLRI_cri_R_h, Fh ))
        MLRI_difcri_B_h = abs(filter_2d(MLRI_cri_B_h, Fh ))

        Fv = Fh.T
        RI_difcri_Gr_v = abs(filter_2d(RI_cri_Gr_v, Fv ))
        RI_difcri_Gb_v = abs(filter_2d(RI_cri_Gb_v, Fv ))
        RI_difcri_R_v = abs(filter_2d(RI_cri_R_v, Fv ))
        RI_difcri_B_v = abs(filter_2d(RI_cri_B_v, Fv ))
        MLRI_difcri_Gr_v = abs(filter_2d(MLRI_cri_Gr_v, Fv ))
        MLRI_difcri_Gb_v = abs(filter_2d(MLRI_cri_Gb_v, Fv ))
        MLRI_difcri_R_v = abs(filter_2d(MLRI_cri_R_v, Fv ))
        MLRI_difcri_B_v = abs(filter_2d(MLRI_cri_B_v, Fv ))

        # absolute value of iteration criteria
        RI_cri_Gr_h = abs(RI_cri_Gr_h)
        RI_cri_Gb_h = abs(RI_cri_Gb_h)
        RI_cri_R_h = abs(RI_cri_R_h)
        RI_cri_B_h = abs(RI_cri_B_h)
        RI_cri_Gr_v = abs(RI_cri_Gr_v)
        RI_cri_Gb_v = abs(RI_cri_Gb_v)
        RI_cri_R_v = abs(RI_cri_R_v)
        RI_cri_B_v = abs(RI_cri_B_v)
        MLRI_cri_Gr_h = abs(MLRI_cri_Gr_h)
        MLRI_cri_Gb_h = abs(MLRI_cri_Gb_h)
        MLRI_cri_R_h = abs(MLRI_cri_R_h)
        MLRI_cri_B_h = abs(MLRI_cri_B_h)
        MLRI_cri_Gr_v = abs(MLRI_cri_Gr_v)
        MLRI_cri_Gb_v = abs(MLRI_cri_Gb_v)
        MLRI_cri_R_v = abs(MLRI_cri_R_v)
        MLRI_cri_B_v = abs(MLRI_cri_B_v)

        # add Gr and R (Gb and B) criteria residuals (Algo 8 line 6)
        RI_cri_GR_h = (RI_cri_Gr_h + RI_cri_R_h) * M_rh
        RI_cri_GB_h = (RI_cri_Gb_h + RI_cri_B_h) * M_bh
        RI_cri_GR_v = (RI_cri_Gr_v + RI_cri_R_v) * M_rv
        RI_cri_GB_v = (RI_cri_Gb_v + RI_cri_B_v) * M_bv
        MLRI_cri_GR_h = (MLRI_cri_Gr_h + MLRI_cri_R_h) * M_rh
        MLRI_cri_GB_h = (MLRI_cri_Gb_h + MLRI_cri_B_h) * M_bh
        MLRI_cri_GR_v = (MLRI_cri_Gr_v + MLRI_cri_R_v) * M_rv
        MLRI_cri_GB_v = (MLRI_cri_Gb_v + MLRI_cri_B_v) * M_bv

        # add Gr and R (Gb and B) gradient of criteria residuals
        RI_difcri_GR_h = (RI_difcri_Gr_h + RI_difcri_R_h) * M_rh
        RI_difcri_GB_h = (RI_difcri_Gb_h + RI_difcri_B_h) * M_bh
        RI_difcri_GR_v = (RI_difcri_Gr_v + RI_difcri_R_v) * M_rv
        RI_difcri_GB_v = (RI_difcri_Gb_v + RI_difcri_B_v) * M_bv
        MLRI_difcri_GR_h = (MLRI_difcri_Gr_h + MLRI_difcri_R_h) * M_rh
        MLRI_difcri_GB_h = (MLRI_difcri_Gb_h + MLRI_difcri_B_h) * M_bh
        MLRI_difcri_GR_v = (MLRI_difcri_Gr_v + MLRI_difcri_R_v) * M_rv
        MLRI_difcri_GB_v = (MLRI_difcri_Gb_v + MLRI_difcri_B_v) * M_bv

        # directional map of iteration criteria (Algo 8 line 7)
        RI_crih = RI_cri_GR_h + RI_cri_GB_h
        RI_criv = RI_cri_GR_v + RI_cri_GB_v
        MLRI_crih = MLRI_cri_GR_h + MLRI_cri_GB_h
        MLRI_criv = MLRI_cri_GR_v + MLRI_cri_GB_v

        # directional gradient map of iteration criteria
        RI_difcrih = RI_difcri_GR_h + RI_difcri_GB_h
        RI_difcriv = RI_difcri_GR_v + RI_difcri_GB_v
        MLRI_difcrih = MLRI_difcri_GR_h + MLRI_difcri_GB_h
        MLRI_difcriv = MLRI_difcri_GR_v + MLRI_difcri_GB_v

        # smoothing of iteration criteria (Algo 8 line 8-9)
        sigma = 2
        Fh = get_gaussian_kernel(5, sigma) * get_gaussian_kernel(5, sigma).T
        RI_crih = filter_2d(RI_crih, Fh )
        MLRI_crih = filter_2d(MLRI_crih, Fh )
        RI_difcrih = filter_2d(RI_difcrih, Fh )
        MLRI_difcrih = filter_2d(MLRI_difcrih, Fh )

        Fv = Fh 
        RI_criv = filter_2d(RI_criv, Fv )
        MLRI_criv = filter_2d(MLRI_criv, Fv )
        RI_difcriv = filter_2d(RI_difcriv, Fv )
        MLRI_difcriv = filter_2d(MLRI_difcriv, Fv )

        # calcualte iteration criteria  (Algo 8 line 10)
        RI_wh = (RI_crih ** 2) * (RI_difcrih)
        RI_wv = (RI_criv ** 2) * (RI_difcriv)
        MLRI_wh = (MLRI_crih ** 2) * (MLRI_difcrih)
        MLRI_wv = (MLRI_criv ** 2) * (MLRI_difcriv)

        # find smaller criteria pixels (criteria used in Algo 7 line 24)
        RI_pih = np.where(RI_wh < RI_w2h)
        RI_piv = np.where(RI_wv < RI_w2v)
        MLRI_pih = np.where(MLRI_wh < MLRI_w2h)
        MLRI_piv = np.where(MLRI_wv < MLRI_w2v)

        # guide updating  (Algo 7 line 22)
        RI_guide_Gr_h = mosaic[:, :, 1] * mask_Gr + RI_Gr_h
        RI_guide_Gb_h = mosaic[:, :, 1] * mask_Gb + RI_Gb_h
        RI_guide_G_h = RI_guide_Gr_h + RI_guide_Gb_h
        RI_guide_R_h = mosaic[:, :, 0] + RI_Rh
        RI_guide_B_h = mosaic[:, :, 2] + RI_Bh
        RI_guide_Gr_v = mosaic[:, :, 1] * mask_Gb + RI_Gr_v
        RI_guide_Gb_v = mosaic[:, :, 1] * mask_Gr + RI_Gb_v
        RI_guide_G_v = RI_guide_Gr_v + RI_guide_Gb_v
        RI_guide_R_v = mosaic[:, :, 0] + RI_Rv
        RI_guide_B_v = mosaic[:, :, 2] + RI_Bv
        MLRI_guide_Gr_h = mosaic[:, :, 1] * mask_Gr + MLRI_Gr_h
        MLRI_guide_Gb_h = mosaic[:, :, 1] * mask_Gb + MLRI_Gb_h
        MLRI_guide_G_h = MLRI_guide_Gr_h + MLRI_guide_Gb_h
        MLRI_guide_R_h = mosaic[:, :, 0] + MLRI_Rh
        MLRI_guide_B_h = mosaic[:, :, 2] + MLRI_Bh
        MLRI_guide_Gr_v = mosaic[:, :, 1] * mask_Gb + MLRI_Gr_v
        MLRI_guide_Gb_v = mosaic[:, :, 1] * mask_Gr + MLRI_Gb_v
        MLRI_guide_G_v = MLRI_guide_Gr_v + MLRI_guide_Gb_v
        MLRI_guide_R_v = mosaic[:, :, 0] + MLRI_Rv
        MLRI_guide_B_v = mosaic[:, :, 2] + MLRI_Bv

        # select smallest iteration criteria at each pixel (Algo 7 line 24)
        RI_Gh[RI_pih[0], RI_pih[1]] = RI_guide_G_h[RI_pih[0], RI_pih[1]]
        MLRI_Gh[MLRI_pih[0], MLRI_pih[1]] = MLRI_guide_G_h[MLRI_pih[0], MLRI_pih[1]]
        RI_Gv[RI_piv[0], RI_piv[1]] = RI_guide_G_v[RI_piv[0], RI_piv[1]]
        MLRI_Gv[MLRI_piv[0], MLRI_piv[1]] = MLRI_guide_G_v[MLRI_piv[0], MLRI_piv[1]]

        # update minimum iteration criteria (Algo 7 line 25)
        RI_w2h[RI_pih[0], RI_pih[1]] = RI_wh[RI_pih[0], RI_pih[1]]
        RI_w2v[RI_piv[0], RI_piv[1]] = RI_wv[RI_piv[0], RI_piv[1]]
        MLRI_w2h[MLRI_pih[0], MLRI_pih[1]] = MLRI_wh[MLRI_pih[0], MLRI_pih[1]]
        MLRI_w2v[MLRI_piv[0], MLRI_piv[1]] = MLRI_wv[MLRI_piv[0], MLRI_piv[1]]

        # guided filter window size update (Algo 7 line 26)
        h = h + 1
        v = v + 1
        h2 = h2 + 1
        v2 = v2 + 1

    #  Step(iii): adaptive combining 
    #  combining weight
    RI_w2h = 1 / (RI_w2h + 1e-10)
    RI_w2v = 1 / (RI_w2v + 1e-10)
    MLRI_w2h = 1 / (MLRI_w2h + 1e-10)
    MLRI_w2v = 1 / (MLRI_w2v + 1e-10)
    w = RI_w2h + RI_w2v + MLRI_w2h + MLRI_w2v

    # combining (Algo 7 line 30)
    green = (RI_w2h * RI_Gh + RI_w2v * RI_Gv + MLRI_w2h * MLRI_Gh + MLRI_w2v * MLRI_Gv) / (w + 1e-32)

    # final output
    green = green * (1-mask)[:, :, 1] + mosaic[:, :, 1]
    green = np.clip(green, 0, 255)

    return green

#EOF