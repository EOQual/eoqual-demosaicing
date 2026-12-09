##### GuidedFilter ##################################################################
# This functions implements Algorithm 11
#
#    - guidance image: I
#    - filtering input image: p
#    - binary mask: M
#    - local directional window radius: h, v
#    - regularization parameter: eps
#
#####################################################################################
import numpy as np
import cv2


def filter_2d(im, ker):
    """
    convolve the 2d  image (im) with the 2d kernel (ker) and return a 2d  image
    pads the image to preserve the shape by replicating boundaries
    """
    return cv2.filter2D(im,  -1, kernel=ker, borderType=cv2.BORDER_REPLICATE)


def box_filter(im, sz):
    """
    convolve the 2d  image (im) with a box filter of diameter sz (tuple)
    pads the image to preserve the shape by replicating boundaries
    """
    return cv2.boxFilter(im,  -1, sz, normalize=False, borderType=cv2.BORDER_CONSTANT)


def guidedfilter3gf(I, p, M, h, v, eps, algorithm, F):
    """
    implements 3 variants of the Guided Filter (GF) including Minimized-Laplacian Guided Filter (MLGF) 
    which are used by the RI, MLRI, and WMLRI demosaicing algorithms
    Arguments: 
        I: guidance image
        p: input image 
        M: Mask image 
        (h,v) size of the filter
        eps: regularization
        Algorithm: RI,MLRI,WMLRI
        F: laplacian kernel
    Returns: 
        q: filtered version of p 
    """   
    # threshold parameter
    th = 0.00001 * 255 * 255

    # Image size
    I_size = I.shape

    # The number of the sammpled pixels in each local patch
    # In MATLAB, h and v are radii, but in opencv, diameter is required
    boxsz = (2*h+1, 2*v+1)
    N = box_filter(M, boxsz)
    # this avoids 0/0 in rectangles where the mask is null, and the result should be 0.
    N[N == 0] = 1

    # these are weighted box means because N is computed from M
    mean_I = box_filter(I * M, boxsz) / N  
    mean_p = box_filter(p * M, boxsz) / N

    # Algorithm='MLRI'
    if algorithm == 'MLRI' or algorithm =='WMLRI':
        dif_IF = filter_2d(I*M, F) 
        dif_p_F = filter_2d(p, F)
        mean_Ip = box_filter(dif_IF * dif_p_F * M, boxsz) / N
        mean_II = box_filter(dif_IF * dif_IF * M, boxsz) / N
        mean_II[mean_II < th] = th   
        a = mean_Ip / (mean_II + eps)
    else:  # Algorithm='RI'
        mean_Ip = box_filter(I * p * M, boxsz) / N
        # The covariance of (I, p) in each local patch
        mean_II = box_filter(I * I * M, boxsz) / N
        cov_Ip = mean_Ip - mean_I * mean_p
        var_I = mean_II - mean_I * mean_I
        var_I[var_I < th] = th

        # linear coefficients
        a = cov_Ip / (var_I + eps)

    b = mean_p - a * mean_I

    if algorithm =='WMLRI':
        # computes the denominator of line 16 in Algorithm 11
        dif = box_filter(I * I * M, boxsz) * a * a \
              + b * b * N + box_filter(p * p * M, boxsz) \
              + 2 * a * b * box_filter(I * M, boxsz)\
              - 2 * b * box_filter(p * M, boxsz) \
              - 2 * a * box_filter(p * I * M, boxsz)
        dif = dif / N
        dif[dif < 0] = 0
        dif[dif < 0.001] = 0.001
        dif = 1 / dif
        wdif = box_filter(dif, boxsz)
        wdif[wdif < 0.001] = 0.001
        mean_a = box_filter(a * dif, boxsz) / wdif
        mean_b = box_filter(b * dif, boxsz) / wdif

    else:
        # The size of each local patch; N=(2h+1)*(2v+1) except for boundary pixels.
        N2 = box_filter(np.ones((I_size[0], I_size[1])), boxsz)

        mean_a = box_filter(a, boxsz) / N2
        mean_b = box_filter(b, boxsz) / N2

    # output
    q = mean_a * I + mean_b

    return q

#EOF