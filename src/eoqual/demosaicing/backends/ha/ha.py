#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Hamilton & Adams — interpolation directionnelle (Hamilton-Adams, HA).

Référence :
    Hamilton, J. Jr., Adams, J. Jr. (1997). "Adaptive color plan
    interpolation in single sensor color electronic camera." US Patent
    5,629,734.

Adapté du code de Gabriele Facciolo, Yu Guo et Qiyu Jin
(https://gist.github.com/gfacciol/48d946731e8cdac0693b3b4b3ea6d6c1,
même équipe et même licence BSD 2-Clause modifiée que les backends
``ari`` et ``ri`` — voir ``THIRD_PARTY_LICENSES.md``), modifié par
Olivier Amram (CNES).
"""
from __future__ import annotations

from typing import Literal

import cv2
import numpy as np

from ...core.bayer import get_mosaic_masks_rgb, get_mosaic_masks_ggrb

__all__ = ["ha_demosaic"]


def conv_optimized(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """
    Convolve the 2D image with the 2D kernel and return a 2D image.
    Pads the image to preserve the shape of the input image by replicating boundaries.
    Optimized version using cv2.filter2D and kernel inversion.

    Parameters
    ----------
    image : np.ndarray
        The input 2D image.
    kernel : np.ndarray
        The 2D convolution kernel.

    Returns
    -------
    np.ndarray
        The convolved 2D image.

    Examples
    --------
    >>> image = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]], dtype=np.float32)
    >>> kernel = np.array([[1, 0, -1], [1, 0, -1], [1, 0, -1]], dtype=int)
    >>> result = conv_optimized(image, kernel)
    >>> print(result)
    [[ -4.  -4.  -4.]
     [  0.   0.   0.]
     [  4.   4.   4.]]
    """
    # Invert the kernel
    ker_inverted = kernel[::-1, ::-1]

    # Apply convolution using cv2.filter2D
    return cv2.filter2D(image,  -1, kernel=ker_inverted, borderType=cv2.BORDER_REPLICATE)


def ha_green_interpolation(mosaic: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """
    Hamilton-Adams green channel interpolation.
    This function implements Algorithm 1 for green channel interpolation.

    Parameters
    ----------
    mosaic : np.ndarray
        The Bayer mosaic image.
    mask : np.ndarray
        The corresponding mask for the mosaic.

    Returns
    -------
    np.ndarray
        The interpolated green channel.
    """
    Kh = np.array([[1/2, 0, 1/2]], dtype=np.float32)
    Kv = Kh.T
    delta_h = np.array([[1, 0, -2, 0, 1]], dtype=int)
    delta_v = delta_h.T

    diff_h = np.array([[1, 0, -1]], dtype=int)
    diff_v = diff_h.T

    # Get raw CFA data
    rawq = np.sum(mosaic, axis=2)

    rawh = conv_optimized(rawq, Kh) - conv_optimized(rawq, delta_h / 4)
    rawv = conv_optimized(rawq, Kv) - conv_optimized(rawq, delta_v / 4)

    CL_h = np.abs(conv_optimized(rawq, diff_h)) + np.abs(conv_optimized(rawq, delta_h))
    CL_v = np.abs(conv_optimized(rawq, diff_v)) + np.abs(conv_optimized(rawq, delta_v))

    # Implement the logic to assign:
    #    rawh when CL_v > CL_h
    #    rawv when CL_v < CL_h
    #    (rawh+rawv)/2 otherwise
    CL_location = np.sign(CL_h - CL_v)
    green = (1 + CL_location) * rawv / 2 + (1 - CL_location) * rawh / 2

    # Inverse mask
    imask = (mask == 0)
    # Apply mask to the interpolated green channel
    green = green * imask[:, :, 1] + rawq * mask[:, :, 1]

    return green


def ha_blue_interpolation(green: np.ndarray, mosaic_B: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """
    Hamilton-Adams blue channel processing.
    This function implements Algorithm 2 for blue channel interpolation.

    Parameters
    ----------
    green : np.ndarray
        The interpolated green channel.
    mosaic_B : np.ndarray
        The blue channel of Bayer mosaic image).
    mask : np.ndarray
        The mask corresponding to the mosaic.

    Returns
    -------
    np.ndarray
        The interpolated blue channel.
    """
    mask_Gr, mask_Gb, mask_R, _ = mask

    Kh = np.array([[1, 0, 1]], dtype=int)
    Kv = Kh.T
    Kp = np.array([[1, 0, 0], [0, 0, 0], [0, 0, 1]], dtype=np.int8)
    Kn = np.array([[0, 0, 1], [0, 0, 0], [1, 0, 0]], dtype=np.int8)

    delta_p = np.array([[1, 0, 0], [0, -2, 0], [0, 0, 1]], dtype=np.int8)
    delta_n = np.array([[0, 0, 1], [0, -2, 0], [1, 0, 0]], dtype=np.int8)

    delta_h = np.array([[1, -2, 1]], dtype=int)
    delta_v = delta_h.T

    diff_p = np.array([[-1, 0, 0], [0, 0, 0], [0, 0, 1]], dtype=np.int8)
    diff_n = np.array([[0, 0, -1], [0, 0, 0], [1, 0, 0]], dtype=np.int8)

    Bh = mask_Gb * (0.5 * conv_optimized(mosaic_B, Kh) - 0.25 * conv_optimized(green, delta_h))
    Bv = mask_Gr * (0.5 * conv_optimized(mosaic_B, Kv) - 0.25 * conv_optimized(green, delta_v))
    Bp = mask_R  * (0.5 * conv_optimized(mosaic_B, Kp) - 0.25 * conv_optimized(green, delta_p))
    Bn = mask_R  * (0.5 * conv_optimized(mosaic_B, Kn) - 0.25 * conv_optimized(green, delta_n))

    CL_p = mask_R * (np.abs(conv_optimized(mosaic_B, diff_p)) + np.abs(conv_optimized(green, delta_p)))
    CL_n = mask_R * (np.abs(conv_optimized(mosaic_B, diff_n)) + np.abs(conv_optimized(green, delta_n)))

    CL_location = np.sign(CL_p - CL_n)
    blue = (1 + CL_location) * Bn / 2 + (1 - CL_location) * Bp / 2
    blue = blue + Bh + Bv + mosaic_B

    return blue


def ha_red_interpolation(green: np.ndarray, mosaic_R: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """
    Hamilton-Adams red channel processing.
    This function implements Algorithm 2 for red channel interpolation.

    Parameters
    ----------
    green : np.ndarray
        The interpolated green channel.
    mosaic_R : np.ndarray
        The red channel of Bayer mosaic image.
    mask : np.ndarray
        The mask corresponding to the mosaic.

    Returns
    -------
    np.ndarray
        The interpolated red channel.
    """
    mask_Gr, mask_Gb, _, mask_B = mask

    Kh = np.array([[1, 0, 1]], dtype=int)
    Kv = Kh.T
    Kp = np.array([[1, 0, 0], [0, 0, 0], [0, 0, 1]], dtype=int)
    Kn = np.array([[0, 0, 1], [0, 0, 0], [1, 0, 0]], dtype=int)

    delta_p = np.array([[1, 0, 0], [0, -2, 0], [0, 0, 1]], dtype=int)
    delta_n = np.array([[0, 0, 1], [0, -2, 0], [1, 0, 0]], dtype=int)

    delta_h = np.array([[1, -2, 1]], dtype=int)
    delta_v = delta_h.T

    diff_p = np.array([[-1, 0, 0], [0, 0, 0], [0, 0, 1]], dtype=int)
    diff_n = np.array([[0, 0, -1], [0, 0, 0], [1, 0, 0]], dtype=int)

    Rh = mask_Gr * (0.5 * conv_optimized(mosaic_R, Kh) - 0.25 * conv_optimized(green, delta_h))
    Rv = mask_Gb * (0.5 * conv_optimized(mosaic_R, Kv) - 0.25 * conv_optimized(green, delta_v))
    Rp = mask_B  * (0.5 * conv_optimized(mosaic_R, Kp) - 0.25 * conv_optimized(green, delta_p))
    Rn = mask_B  * (0.5 * conv_optimized(mosaic_R, Kn) - 0.25 * conv_optimized(green, delta_n))

    CL_p = mask_B * (np.abs(conv_optimized(mosaic_R, diff_p)) + np.abs(conv_optimized(green, delta_p)))
    CL_n = mask_B * (np.abs(conv_optimized(mosaic_R, diff_n)) + np.abs(conv_optimized(green, delta_n)))

    CL_location = np.sign(CL_p - CL_n)
    red = (1 + CL_location) * Rn / 2 + (1 - CL_location) * Rp / 2
    red = red + Rh + Rv + mosaic_R

    return red


def ha_demosaic(image: np.ndarray, pattern: Literal['RGGB', 'BGGR', 'GRBG', 'GBRG'] = 'RGGB') -> np.ndarray:
    """
    Dématriçe une image Bayer par la méthode de Hamilton-Adams.

    Parameters
    ----------
    image : np.ndarray
        Image Bayer 2D (mosaïque brute, un seul canal).
    pattern : Literal['RGGB', 'BGGR', 'GRBG', 'GBRG']
        Motif de Bayer. Par défaut ``'RGGB'``.

    Returns
    -------
    np.ndarray
        Image RGB démosaïquée, forme ``(H, W, 3)``.
    """
    # Masque RGB de la mosaïque
    mask_rgb = np.stack(get_mosaic_masks_rgb(pattern, image.shape), -1)

    # Génération de la mosaïque par canal
    mosaic = (image[..., None] * mask_rgb).astype(np.float32)

    # Interpolation du vert (Algorithme 1)
    green = ha_green_interpolation(mosaic, mask_rgb)
    del mask_rgb

    # Masque Gr/Gb/R/B de la mosaïque
    mask = get_mosaic_masks_ggrb(pattern, image.shape)

    # Interpolation rouge et bleue (Algorithme 2)
    red = ha_red_interpolation(green, mosaic[:, :, 0], mask)
    blue = ha_blue_interpolation(green, mosaic[:, :, 2], mask)

    rgb = np.zeros((*mosaic.shape[:2], 3), dtype=np.float32)
    rgb[:, :, 0] = red
    rgb[:, :, 1] = green
    rgb[:, :, 2] = blue

    return rgb