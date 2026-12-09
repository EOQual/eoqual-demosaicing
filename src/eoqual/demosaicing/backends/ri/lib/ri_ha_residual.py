import numpy as np
import cv2


def filter_2d(im, ker):
    """
    convolve the 2d  image (im) with the 2d kernel (ker) and return a 2d  image
    pads the image to preserve the shape by replicating boundaries
    """
    return cv2.filter2D(im,  -1, kernel=ker, borderType=cv2.BORDER_REPLICATE)


def haresidual(rawq, mask, mask_Gr, mask_Gb, mosaic):
    """
    This functions implements Algorithm 3 
    Hamilton-Adams residual used in the GBTF algorithm
    """
    # (1st step of GBTF: HA interpolation - line 11)
    # The filter f is:  1/2 K_H - 1/4 Delta_H 
    f = np.array([[-1/4, 1/2, 1/2, 1/2, -1/4]])
    rawh = filter_2d(rawq, f)
    rawv = filter_2d(rawq, f.T)

    mask_R = mask[:, :, 0]
    mask_B = mask[:, :, 2]

    # tentative image
    Gr_h = rawh * mask_R
    Gb_h = rawh * mask_B
    Rh = rawh * mask_Gr
    Bh = rawh * mask_Gb
    Gr_v = rawv * mask_R
    Gb_v = rawv * mask_B
    Rv = rawv * mask_Gb
    Bv = rawv * mask_Gr

    # vertical and horizontal color difference (2nd step of GBTF - line 12)
    # {Gr,Gb,R,B}h  are \tilde Q in the paper, restricted to the different mosaic phases.
    # mosaic[:,:,i] are  Q in the paper the combination below.
    # Note that the phases of {Gr,Gb,R,B}h/v are not evident from the names, for instance Rh is on mask_Gr
    difh = (Gr_h - mosaic[:, :, 0]) + (Gb_h - mosaic[:, :, 2]) + (- Rh - Bh + mosaic[:, :, 1])
    difv = (Gr_v - mosaic[:, :, 0]) + (Gb_v - mosaic[:, :, 2]) + (- Rv - Bv + mosaic[:, :, 1])
#    difh = mosaic[:, :, 1] + Gr_h + Gb_h - mosaic[:, :, 0] - mosaic[:, :, 2] - Rh - Bh
#    difv = mosaic[:, :, 1] + Gr_v + Gb_v - mosaic[:, :, 0] - mosaic[:, :, 2] - Rv - Bv

    ### Combine Vertical and Horizontal Color Differences ###
    # color difference gradient (first half of 3rd step of GBTF)
    Kh = np.array([[1, 0, -1]])
    Kv = Kh.T
    Av_K = np.array([[1, 1, 1]])
    difh2 = filter_2d ( abs(filter_2d(difh, Kh)), Av_K.T )
    difv2 = filter_2d ( abs(filter_2d(difv, Kv)), Av_K   )

    return difh, difv, difh2, difv2

#EOF