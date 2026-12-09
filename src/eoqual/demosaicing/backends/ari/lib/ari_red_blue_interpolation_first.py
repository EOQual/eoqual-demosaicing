import numpy as np
import cv2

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


# This functions implements Algorithm 9
def ari_red_blue_interpolation_first(green, mosaic, mask, eps):
    """
    red and blue interpolation for the ARI (Adaptive Residual Interpolation) demosaicking algorithm
    Arguments: 
        green: image containing the interpolated green channel
        mosaic: 3 channel image containing the R G B mosaic
        mask: 3 channel image indicating where the mosaic is set
        eps: regularization parameter (recommended: 1e-10)
    Returns: 
        red,blue: the interpolated red and blue channels    
    """
    # inverse mask
    imask = (mask == 0)
    imask = imask.astype('float32')

    # ##### Iterpolate R at B pixels and B at R pixels
    # Step (i): iterative directional interpolation
    # initial linear interpolation
    F1 = np.array([[1, 0, 0], [0, 0, 0], [0, 0, 1]]) / 2
    guide_R1 = mosaic[:, :, 0] + filter_2d(mosaic[:, :, 0], F1 ) * mask[:, :, 2]
    guide_G1 = green * imask[:, :, 1]
    guide_B1 = mosaic[:, :, 2] + filter_2d(mosaic[:, :, 2], F1 ) * mask[:, :, 0]

    F2 = np.array([[0, 0, 1], [0, 0, 0], [1, 0, 0]]) / 2
    guide_R2 = mosaic[:, :, 0] + filter_2d(mosaic[:, :, 0], F2 ) * mask[:, :, 2]
    guide_G2 = green * imask[:, :, 1]
    guide_B2 = mosaic[:, :, 2] + filter_2d(mosaic[:, :, 2], F2 ) * mask[:, :, 0]

    # initial guided filter window size for RI
    h = 2
    v = 2
    # initial guided filter window size for MLRI
    h2 = 2
    v2 = 0
    # maximum iteration number
#HACK: 2 --> 1 pour contourner pb saturation
    itnum = 1

    # initialization of iteration criteria
    RI_w2_R1   = np.ones(mask[:, :, 0].shape) * 1e32
    RI_w2_R2   = np.ones(mask[:, :, 0].shape) * 1e32
    MLRI_w2_R1 = np.ones(mask[:, :, 0].shape) * 1e32
    MLRI_w2_R2 = np.ones(mask[:, :, 0].shape) * 1e32
    RI_w2_B1   = np.ones(mask[:, :, 0].shape) * 1e32
    RI_w2_B2   = np.ones(mask[:, :, 0].shape) * 1e32
    MLRI_w2_B1 = np.ones(mask[:, :, 0].shape) * 1e32
    MLRI_w2_B2 = np.ones(mask[:, :, 0].shape) * 1e32
    
    # initial guide image for RI/MLRI
    RI_guide_G1   = guide_G1
    RI_guide_R1   = guide_R1
    RI_guide_B1   = guide_B1
    RI_guide_G2   = guide_G2
    RI_guide_R2   = guide_R2
    RI_guide_B2   = guide_B2
    MLRI_guide_G1 = guide_G1
    MLRI_guide_R1 = guide_R1
    MLRI_guide_B1 = guide_B1
    MLRI_guide_G2 = guide_G2
    MLRI_guide_R2 = guide_R2
    MLRI_guide_B2 = guide_B2

    # initialization of interpolated R and B values
    RI_R1   = guide_R1
    RI_R2   = guide_R2
    MLRI_R1 = guide_R1
    MLRI_R2 = guide_R2
    RI_B1   = guide_B1
    RI_B2   = guide_B2
    MLRI_B1 = guide_B1
    MLRI_B2 = guide_B2

    # Iterative diagonal interpolation
    for ittime in range(itnum):
        # generate diagonal tentative estimate by RI
        RI_tentative_R1 = guidedfilter(RI_guide_G1, RI_guide_R1, imask[:, :, 1], h, v, eps, direction='diag')
        RI_tentative_R2 = guidedfilter(RI_guide_G2, RI_guide_R2, imask[:, :, 1], v, h, eps, direction='diag')
        RI_tentative_B1 = guidedfilter(RI_guide_G1, RI_guide_B1, imask[:, :, 1], h, v, eps, direction='diag')
        RI_tentative_B2 = guidedfilter(RI_guide_G2, RI_guide_B2, imask[:, :, 1], v, h, eps, direction='diag')

        # generate diagonal tentative estimate by MLRI
        F1 = np.array([[-1, 0, 0, 0, 0], [0, 0, 0, 0, 0], [0, 0, 2, 0, 0], [0, 0, 0, 0, 0], [0, 0, 0, 0, -1]])
        MLRI_tentative_R1 = guidedfilter_mlri(MLRI_guide_G1, MLRI_guide_R1, imask[:, :, 1], mask[:, :, 0], h2, v2, eps, direction='diag', F=F1)
        MLRI_tentative_B1 = guidedfilter_mlri(MLRI_guide_G1, MLRI_guide_B1, imask[:, :, 1], mask[:, :, 2], h2, v2, eps, direction='diag', F=F1)

        F2 = np.array([[0, 0, 0, 0, -1], [0, 0, 0, 0, 0], [0, 0, 2, 0, 0], [0, 0, 0, 0, 0], [-1, 0, 0, 0, 0]])
        MLRI_tentative_R2 = guidedfilter_mlri(MLRI_guide_G2, MLRI_guide_R2, imask[:, :, 1], mask[:, :, 0], v2, h2, eps, direction='diag', F=F2)
        MLRI_tentative_B2 = guidedfilter_mlri(MLRI_guide_G2, MLRI_guide_B2, imask[:, :, 1], mask[:, :, 2], v2, h2, eps, direction='diag', F=F2)

        # calculate residuals of RI and MLRI
        RI_residual_R1   = (mosaic[:, :, 0] - RI_tentative_R1) * mask[:, :, 0]
        RI_residual_B1   = (mosaic[:, :, 2] - RI_tentative_B1) * mask[:, :, 2]
        RI_residual_R2   = (mosaic[:, :, 0] - RI_tentative_R2) * mask[:, :, 0]
        RI_residual_B2   = (mosaic[:, :, 2] - RI_tentative_B2) * mask[:, :, 2]
        MLRI_residual_R1 = (mosaic[:, :, 0] - MLRI_tentative_R1) * mask[:, :, 0]
        MLRI_residual_B1 = (mosaic[:, :, 2] - MLRI_tentative_B1) * mask[:, :, 2]
        MLRI_residual_R2 = (mosaic[:, :, 0] - MLRI_tentative_R2) * mask[:, :, 0]
        MLRI_residual_B2 = (mosaic[:, :, 2] - MLRI_tentative_B2) * mask[:, :, 2]

        K1 = np.array([[1, 0, 0], [0, 0, 0], [0, 0, 1]]) / 2
        RI_residual_R1   = filter_2d(RI_residual_R1, K1 )
        RI_residual_B1   = filter_2d(RI_residual_B1, K1 )
        MLRI_residual_R1 = filter_2d(MLRI_residual_R1, K1 )
        MLRI_residual_B1 = filter_2d(MLRI_residual_B1, K1 )

        K2 = np.array([[0, 0, 1], [0, 0, 0], [1, 0, 0]]) / 2
        RI_residual_R2   = filter_2d(RI_residual_R2, K2 )
        RI_residual_B2   = filter_2d(RI_residual_B2, K2 )
        MLRI_residual_R2 = filter_2d(MLRI_residual_R2, K2 )
        MLRI_residual_B2 = filter_2d(MLRI_residual_B2, K2 )

        # add tentative estimate
        RI_R1   = (RI_tentative_R1 + RI_residual_R1) * mask[:, :, 2]
        RI_B1   = (RI_tentative_B1 + RI_residual_B1) * mask[:, :, 0]
        RI_R2   = (RI_tentative_R2 + RI_residual_R2) * mask[:, :, 2]
        RI_B2   = (RI_tentative_B2 + RI_residual_B2) * mask[:, :, 0]
        MLRI_R1 = (MLRI_tentative_R1 + MLRI_residual_R1) * mask[:, :, 2]
        MLRI_B1 = (MLRI_tentative_B1 + MLRI_residual_B1) * mask[:, :, 0]
        MLRI_R2 = (MLRI_tentative_R2 + MLRI_residual_R2) * mask[:, :, 2]
        MLRI_B2 = (MLRI_tentative_B2 + MLRI_residual_B2) * mask[:, :, 0]

        # Step(ii): adaptive selection of iteration at each pixel
        # calculate iteration criteria
        RI_cri_R1   = (RI_guide_R1 - RI_tentative_R1) * imask[:, :, 1]
        RI_cri_B1   = (RI_guide_B1 - RI_tentative_B1) * imask[:, :, 1]
        RI_cri_R2   = (RI_guide_R2 - RI_tentative_R2) * imask[:, :, 1]
        RI_cri_B2   = (RI_guide_B2 - RI_tentative_B2) * imask[:, :, 1]
        MLRI_cri_R1 = (MLRI_guide_R1 - MLRI_tentative_R1) * imask[:, :, 1]
        MLRI_cri_B1 = (MLRI_guide_B1 - MLRI_tentative_B1) * imask[:, :, 1]
        MLRI_cri_R2 = (MLRI_guide_R2 - MLRI_tentative_R2) * imask[:, :, 1]
        MLRI_cri_B2 = (MLRI_guide_B2 - MLRI_tentative_B2) * imask[:, :, 1]

        F1 = np.array([[1, 0, 0], [0, 0, 0], [0, 0, -1]])
        RI_difcri_R1   = abs(filter_2d(RI_cri_R1, F1 ))
        RI_difcri_B1   = abs(filter_2d(RI_cri_B1, F1 ))
        MLRI_difcri_R1 = abs(filter_2d(MLRI_cri_R1, F1 ))
        MLRI_difcri_B1 = abs(filter_2d(MLRI_cri_B1, F1 ))

        F2 = np.array([[0, 0, -1], [0, 0, 0], [1, 0, 0]])
        RI_difcri_R2   = abs(filter_2d(RI_cri_R2, F2 ))
        RI_difcri_B2   = abs(filter_2d(RI_cri_B2, F2 ))
        MLRI_difcri_R2 = abs(filter_2d(MLRI_cri_R2, F2 ))
        MLRI_difcri_B2 = abs(filter_2d(MLRI_cri_B2, F2 ))

        # absolute value of iteration criteria
        RI_cri_R1   = abs(RI_cri_R1)
        RI_cri_B1   = abs(RI_cri_B1)
        RI_cri_R2   = abs(RI_cri_R2)
        RI_cri_B2   = abs(RI_cri_B2)
        MLRI_cri_R1 = abs(MLRI_cri_R1)
        MLRI_cri_B1 = abs(MLRI_cri_B1)
        MLRI_cri_R2 = abs(MLRI_cri_R2)
        MLRI_cri_B2 = abs(MLRI_cri_B2)

        # directional map of iteration criteria
        RI_cri_R1   = RI_cri_R1 + RI_cri_B1
        RI_cri_B1   = RI_cri_B1 + RI_cri_R1
        RI_cri_R2   = RI_cri_R2 + RI_cri_B2
        RI_cri_B2   = RI_cri_B2 + RI_cri_R2
        MLRI_cri_R1 = MLRI_cri_R1 + MLRI_cri_B1
        MLRI_cri_B1 = MLRI_cri_B1 + MLRI_cri_R1
        MLRI_cri_R2 = MLRI_cri_R2 + MLRI_cri_B2
        MLRI_cri_B2 = MLRI_cri_B2 + MLRI_cri_R2

        # directional gradient map of iteration criteria
        RI_difcri_R1   = RI_difcri_R1 + RI_difcri_B1
        RI_difcri_B1   = RI_difcri_B1 + RI_difcri_R1
        RI_difcri_R2   = RI_difcri_R2 + RI_difcri_B2
        RI_difcri_B2   = RI_difcri_B2 + RI_difcri_R2
        MLRI_difcri_R1 = MLRI_difcri_R1 + MLRI_difcri_B1
        MLRI_difcri_B1 = MLRI_difcri_B1 + MLRI_difcri_R1
        MLRI_difcri_R2 = MLRI_difcri_R2 + MLRI_difcri_B2
        MLRI_difcri_B2 = MLRI_difcri_B2 + MLRI_difcri_R2

        # smoothing of iteration criteria
        sigma = 2
        F1 = get_gaussian_kernel(5, sigma) * get_gaussian_kernel(5, sigma).T
        M1 = filter_2d(imask[:, :, 1], F1 )
        RI_cri_R1      = filter_2d(RI_cri_R1, F1 ) / M1 * imask[:, :, 1]
        MLRI_cri_R1    = filter_2d(MLRI_cri_R1, F1 ) / M1 * imask[:, :, 1]
        RI_cri_B1      = filter_2d(RI_cri_B1, F1 ) / M1 * imask[:, :, 1]
        MLRI_cri_B1    = filter_2d(MLRI_cri_B1, F1 ) / M1 * imask[:, :, 1]
        RI_difcri_R1   = filter_2d(RI_difcri_R1, F1 ) / M1 * imask[:, :, 1]
        MLRI_difcri_R1 = filter_2d(MLRI_difcri_R1, F1 ) / M1 * imask[:, :, 1]
        RI_difcri_B1   = filter_2d(RI_difcri_B1, F1 ) / M1 * imask[:, :, 1]
        MLRI_difcri_B1 = filter_2d(MLRI_difcri_B1, F1 ) / M1 * imask[:, :, 1]

        F2 = get_gaussian_kernel(5, sigma) * get_gaussian_kernel(5, sigma).T
        M2 = filter_2d(imask[:, :, 1], F2 )
        RI_cri_R2      = filter_2d(RI_cri_R2, F2 ) / M2 * imask[:, :, 1]
        MLRI_cri_R2    = filter_2d(MLRI_cri_R2, F2 ) / M2 * imask[:, :, 1]
        RI_cri_B2      = filter_2d(RI_cri_B2, F2 ) / M2 * imask[:, :, 1]
        MLRI_cri_B2    = filter_2d(MLRI_cri_B2, F2 ) / M2 * imask[:, :, 1]
        RI_difcri_R2   = filter_2d(RI_difcri_R2, F2 ) / M2 * imask[:, :, 1]
        MLRI_difcri_R2 = filter_2d(MLRI_difcri_R2, F2 ) / M2 * imask[:, :, 1]
        RI_difcri_B2   = filter_2d(RI_difcri_B2, F2 ) / M2 * imask[:, :, 1]
        MLRI_difcri_B2 = filter_2d(MLRI_difcri_B2, F2 ) / M2 * imask[:, :, 1]

        # calcualte iteration criteria
        RI_w_R1   = (RI_cri_R1 ** 2) * RI_difcri_R1
        RI_w_R2   = (RI_cri_R2 ** 2) * RI_difcri_R2
        MLRI_w_R1 = (MLRI_cri_R1 ** 2) * MLRI_difcri_R1
        MLRI_w_R2 = (MLRI_cri_R2 ** 2) * MLRI_difcri_R2
        RI_w_B1   = (RI_cri_B1 ** 2) * RI_difcri_B1
        RI_w_B2   = (RI_cri_B2 ** 2) * RI_difcri_B2
        MLRI_w_B1 = (MLRI_cri_B1 ** 2) * MLRI_difcri_B1
        MLRI_w_B2 = (MLRI_cri_B2 ** 2) * MLRI_difcri_B2

        # find smaller criteria pixels
        RI_pi_R1   = np.where(RI_w_R1 < RI_w2_R1)
        RI_pi_R2   = np.where(RI_w_R2 < RI_w2_R2)
        MLRI_pi_R1 = np.where(MLRI_w_R1 < MLRI_w2_R1)
        MLRI_pi_R2 = np.where(MLRI_w_R2 < MLRI_w2_R2)
        RI_pi_B1   = np.where(RI_w_B1 < RI_w2_B1)
        RI_pi_B2   = np.where(RI_w_B2 < RI_w2_B2)
        MLRI_pi_B1 = np.where(MLRI_w_B1 < MLRI_w2_B1)
        MLRI_pi_B2 = np.where(MLRI_w_B2 < MLRI_w2_B2)

        # guide updating
        RI_guide_R1   = mosaic[:, :, 0] + RI_R1
        RI_guide_B1   = mosaic[:, :, 2] + RI_B1
        RI_guide_R2   = mosaic[:, :, 0] + RI_R2
        RI_guide_B2   = mosaic[:, :, 2] + RI_B2
        MLRI_guide_R1 = mosaic[:, :, 0] + MLRI_R1
        MLRI_guide_B1 = mosaic[:, :, 2] + MLRI_B1
        MLRI_guide_R2 = mosaic[:, :, 0] + MLRI_R2
        MLRI_guide_B2 = mosaic[:, :, 2] + MLRI_B2

        # select smallest iteration criteria at each pixel
        RI_R1[RI_pi_R1[0], RI_pi_R1[1]] = RI_guide_R1[RI_pi_R1[0], RI_pi_R1[1]]
        MLRI_R1[MLRI_pi_R1[0], MLRI_pi_R1[1]] = MLRI_guide_R1[MLRI_pi_R1[0], MLRI_pi_R1[1]]
        RI_R2[RI_pi_R2[0], RI_pi_R2[1]] = RI_guide_R2[RI_pi_R2[0], RI_pi_R2[1]]
        MLRI_R2[MLRI_pi_R2[0], MLRI_pi_R2[1]] = MLRI_guide_R2[MLRI_pi_R2[0], MLRI_pi_R2[1]]
        RI_B1[RI_pi_B1[0], RI_pi_B1[1]] = RI_guide_B1[RI_pi_B1[0], RI_pi_B1[1]]
        MLRI_B1[MLRI_pi_B1[0], MLRI_pi_B1[1]] = MLRI_guide_B1[MLRI_pi_B1[0], MLRI_pi_B1[1]]
        RI_B2[RI_pi_B2[0], RI_pi_B2[1]] = RI_guide_B2[RI_pi_B2[0], RI_pi_B2[1]]
        MLRI_B2[MLRI_pi_B2[0], MLRI_pi_B2[1]] = MLRI_guide_B2[MLRI_pi_B2[0], MLRI_pi_B2[1]]

        # update minimum iteration criteria
        RI_w2_R1[RI_pi_R1[0], RI_pi_R1[1]] = RI_w_R1[RI_pi_R1[0], RI_pi_R1[1]]
        RI_w2_R2[RI_pi_R2[0], RI_pi_R2[1]] = RI_w_R2[RI_pi_R2[0], RI_pi_R2[1]]
        RI_w2_B1[RI_pi_B1[0], RI_pi_B1[1]] = RI_w_B1[RI_pi_B1[0], RI_pi_B1[1]]
        RI_w2_B2[RI_pi_B2[0], RI_pi_B2[1]] = RI_w_B2[RI_pi_B2[0], RI_pi_B2[1]]
        MLRI_w2_R1[MLRI_pi_R1[0], MLRI_pi_R1[1]] = MLRI_w_R1[MLRI_pi_R1[0], MLRI_pi_R1[1]]
        MLRI_w2_R2[MLRI_pi_R2[0], MLRI_pi_R2[1]] = MLRI_w_R2[MLRI_pi_R2[0], MLRI_pi_R2[1]]
        MLRI_w2_B1[MLRI_pi_B1[0], MLRI_pi_B1[1]] = MLRI_w_B1[MLRI_pi_B1[0], MLRI_pi_B1[1]]
        MLRI_w2_B2[MLRI_pi_B2[0], MLRI_pi_B2[1]] = MLRI_w_B2[MLRI_pi_B2[0], MLRI_pi_B2[1]]

        # guided filter window size update
        h  = h + 1
        v  = v + 1
        h2 = h2 + 1
        v2 = v2 + 1

    # Step(iii): adaptive combining
    # combining weight
    RI_w2_R1   = 1 / (RI_w2_R1 + 1e-10)
    RI_w2_R2   = 1 / (RI_w2_R2 + 1e-10)
    MLRI_w2_R1 = 1 / (MLRI_w2_R1 + 1e-10)
    MLRI_w2_R2 = 1 / (MLRI_w2_R2 + 1e-10)
    RI_w2_B1   = 1 / (RI_w2_B1 + 1e-10)
    RI_w2_B2   = 1 / (RI_w2_B2 + 1e-10)
    MLRI_w2_B1 = 1 / (MLRI_w2_B1 + 1e-10)
    MLRI_w2_B2 = 1 / (MLRI_w2_B2 + 1e-10)

    w_R = RI_w2_R1 + RI_w2_R2 + MLRI_w2_R1 + MLRI_w2_R2
    w_B = RI_w2_B1 + RI_w2_B2 + MLRI_w2_B1 + MLRI_w2_B2

    # combining
    pre_red = RI_w2_R1 * RI_R1 + RI_w2_R2 * RI_R2 + MLRI_w2_R1 * MLRI_R1 + MLRI_w2_R2 * MLRI_R2
    pre_red[(-1e-8 < pre_red) & (pre_red < 1e-8)] = 0
    red = pre_red / (w_R + 1e-32)

    pre_blue = RI_w2_B1 * RI_B1 + RI_w2_B2 * RI_B2 + MLRI_w2_B1 * MLRI_B1 + MLRI_w2_B2 * MLRI_B2
    pre_blue[(-1e-8 < pre_blue) & (pre_blue < 1e-8)] = 0
    blue = pre_blue / (w_B + 1e-32)

    # output of the first step
    red  = red * mask[:, :, 2] + mosaic[:, :, 0]
    blue = blue * mask[:, :, 0] + mosaic[:, :, 2]

#    red  = np.clip(red, 0, 255)
#    blue = np.clip(blue, 0, 255)

    return red, blue

#EOF