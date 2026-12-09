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

def guidedfilter(I, p, M, h, v, eps, direction):
    """
    implements the Guided Filter (GF) used by the ARI demosaicing algorithm
    Arguments: 
        I: guidance image
        p: input image
        M: Mask image
        (h,v) size of the filter
        eps: regularization
        direction: HV (horizontal-vertical) or diag (diagonal, used for Red and Blue)
    Returns: 
        q: filtered version of p
    """
    M = M.astype('float32')

    # horizontal and vertical MLGF guided filtering 
    if direction == 'HV':
        # The number of the sammpled pixels in each local patch
        boxsz = (2*h+1, 2*v+1)   # in matlab boxfilter uses h,v as radius, opencv needs the diameter
        N = box_filter(M, boxsz ) 
        N[N == 0] = 1

        mean_I = box_filter(I * M, boxsz ) / N
        mean_p = box_filter(p, boxsz ) / N
        mean_Ip = box_filter(I * p, boxsz ) / N

        # The covariance of (I, p) in each local patch
        cov_Ip = mean_Ip - mean_I * mean_p
        mean_II = box_filter(I * I * M, boxsz ) / N
        var_I = mean_II - mean_I * mean_I

        # linear coefficients
        a = cov_Ip / (var_I + eps)
        b = mean_p - a * mean_I

        # weighted average
        dif = box_filter(I * I * M, boxsz ) * a * a \
              + b * b * N + box_filter(p * p * M, boxsz ) \
              + 2 * a * b * box_filter(I * M, boxsz ) \
              - 2 * b * box_filter(p * M, boxsz ) \
              - 2 * a * box_filter(p * I * M, boxsz )
        dif = dif / N
        dif[dif < 0] = 0
        dif = np.sqrt(dif)
        dif = np.nan_to_num(dif)
        dif[dif < 0.001] = 0.001
        dif = 1 / dif
        wdif = box_filter(dif, boxsz )

        mean_a = box_filter(a * dif, boxsz ) / (wdif + 1e-4)
        mean_b = box_filter(b * dif, boxsz ) / (wdif + 1e-4)

    # diagonal and anti-diagonal MLGF guided filtering 
    else:
        # define the diagonal "boxFilter" window
        r = h + v
        diag_box = np.ones((2 * r + 1, 2 * r + 1))
        w = 2 * r + 1

        for i in range(1, v+1):
            for t in range(1, 2 * i):
                diag_box[t-1, 2*i-t-1] = 0
                diag_box[w+1-t-1, w+1-2*i+t-1] = 0

        for i in range(1, h+1):
            for t in range(1, 2*i):
                diag_box[t-1, w+1-2*i+t-1] = 0
                diag_box[w+1-t-1, 2*i-t-1] = 0 

        tmp = np.zeros((2*r+1, 2*r+1))
        tmp[0::2, 0::2] = 1
        tmp[1::2, 1::2] = 1
        diag_box = diag_box * tmp

        # number of sampled pixels in each local patch
        N = filter_2d(M, diag_box)
        N[(-1e-8 < N) == (N < 1e-8)] = 0
        N[N == 0] = 1
    
        mean_I = filter_2d(I * M, diag_box) / N
        mean_I[(-1e-8 < mean_I) == (mean_I < 1e-8)] = 0.0
        mean_p = filter_2d(p * M, diag_box) / N
        mean_p[(-1e-8 < mean_p) == (mean_p < 1e-8)] = 0.0
        mean_Ip = filter_2d(I * p * M, diag_box) / N
        mean_Ip[(-1e-8 < mean_Ip) == (mean_Ip < 1e-8)] = 0.0

        cov_Ip = mean_Ip - mean_I * mean_p
        cov_Ip[(-1e-8 < cov_Ip) == (cov_Ip < 1e-8)] = 0.0
        mean_II = filter_2d(I * I * M, diag_box) / N
        mean_II[(-1e-8 < mean_II) == (mean_II < 1e-8)] = 0.0
        var_I = mean_II - mean_I * mean_I
        var_I[(-1e-8 < var_I) == (var_I < 1e-8)] = 0.0

        # linear coefficients
        a = cov_Ip / (var_I + eps)
        a[(-1e-8 < a) == (a < 1e-8)] = 0.0
        b = mean_p - a * mean_I
        b[(-1e-8 < b) == (b < 1e-8)] = 0.0

        # weighted average
        dif = filter_2d(I * I * M,diag_box) * a * a \
              + b * b * N + filter_2d(p * p * M, diag_box)\
              + 2 * a * b * filter_2d(I * M, diag_box)\
              - 2 * b * filter_2d(p * M, diag_box)\
              - 2 * a * filter_2d(p * I * M, diag_box)

        dif = dif / N
        dif[dif < 1e-8] = 0.0
        dif = dif ** 0.5
        dif = np.nan_to_num(dif)
        dif[dif < 0.001] = 0.001
        dif = 1.0 / dif
        wdif = filter_2d(dif, diag_box)

        adif = filter_2d(a * dif, diag_box)
        adif[(-1e-8 < adif) == (adif < 1e-8)] = 0
        mean_a = adif / (wdif + 1e-4)

        bdif = filter_2d(b * dif, diag_box)
        bdif[(-1e-8 < bdif) == (bdif < 1e-8)] = 0
        mean_b = bdif / (wdif + 1e-4)


    # output
    q = mean_a * I + mean_b

    return q
