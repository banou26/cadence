"""Explicitly inferred trimap-model completion of an observed cohort matte."""
import cv2
import numpy as np


def model_trimap(alpha, known, core, domain):
    """Keep exact observed endpoints and prior cores; leave soft evidence unknown.

    Outside-domain background and opaque cores are supplied priors, not new
    physical measurements. The model never creates additional known evidence.
    """
    alpha, known, core, domain = map(np.asarray, (alpha, known, core, domain))
    if (alpha.ndim != 2 or min(alpha.shape) < 2
            or any(value.shape != alpha.shape or value.dtype != bool
                   for value in (known, core, domain))
            or np.any(known & ~np.isfinite(alpha))
            or np.any(known & ((alpha < 0) | (alpha > 1)))
            or np.any(core & (~known | (alpha != 1)))
            or np.any(known & (alpha > 0) & ~domain)):
        raise ValueError('matching valid observed alpha, core and domain required')
    trimap = np.full(alpha.shape, 128, np.uint8)
    trimap[~domain | (known & (alpha == 0))] = 0
    trimap[core | (known & (alpha == 1))] = 255
    return trimap


def opaque_contour_trimap(image, coarse, alpha, known, core, domain, *, edge_radius=2, iterations=5):
    """A separate opaque-cel prior, using image-color GrabCut and a narrow edge.

    No predicted alpha threshold determines the silhouette. GraphCut operates
    on original image colors with strict endpoint seeds and a coarse proposal.
    All newly fixed labels remain assumed, including the apparent background.
    """
    base = model_trimap(alpha, known, core, domain)
    image, coarse = np.asarray(image), np.asarray(coarse)
    if (image.shape != (*base.shape, 3) or image.dtype != np.uint8
            or coarse.shape != base.shape or coarse.dtype != bool
            or not isinstance(edge_radius, int) or edge_radius < 1
            or not isinstance(iterations, int) or iterations < 1
            or not np.any(base == 0) or not np.any(base == 255)):
        raise ValueError('native uint8 guide, boolean coarse mask and positive integer settings required')
    labels = np.where(coarse, cv2.GC_PR_FGD, cv2.GC_PR_BGD).astype(np.uint8)
    labels[base == 0] = cv2.GC_BGD
    labels[base == 255] = cv2.GC_FGD
    cv2.setRNGSeed(0)
    cv2.grabCut(image, labels, None, np.zeros((1, 65)), np.zeros((1, 65)),
                iterations, cv2.GC_INIT_WITH_MASK)
    silhouette = (labels == cv2.GC_FGD) | (labels == cv2.GC_PR_FGD)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * edge_radius + 1, 2 * edge_radius + 1))
    inner = cv2.erode(silhouette.astype(np.uint8), kernel, borderType=cv2.BORDER_REPLICATE).astype(bool)
    outer = cv2.dilate(silhouette.astype(np.uint8), kernel).astype(bool)
    result = np.full(base.shape, 128, np.uint8)
    result[~outer] = 0
    result[inner] = 255
    result[base == 0] = 0
    result[base == 255] = 255
    return result, silhouette


def finish_model_matte(prediction, alpha, known, core, domain, *, inferred_trimap=None):
    """Retain every strict value; all other finite output is inference only."""
    trimap = model_trimap(alpha, known, core, domain)
    if inferred_trimap is not None:
        inferred_trimap = np.asarray(inferred_trimap)
        if (inferred_trimap.shape != trimap.shape or inferred_trimap.dtype != np.uint8
                or not np.isin(inferred_trimap, [0, 128, 255]).all()
                or np.any((trimap != 128) & (trimap != inferred_trimap))):
            raise ValueError('inferred trimap must preserve every supplied endpoint')
        trimap = inferred_trimap
    prediction = np.asarray(prediction)
    if (prediction.shape != trimap.shape or not np.isfinite(prediction).all()
            or np.any(prediction < 0) or np.any(prediction > 1)):
        raise ValueError('native finite model alpha in [0,1] required')
    result = prediction.astype(np.float32).copy()
    result[trimap == 0] = 0
    result[trimap == 255] = 1
    result[known] = alpha[known]
    return dict(alpha=result, known=known.copy(), assumed=~known,
                model_prediction=prediction.astype(np.float32).copy(), trimap=trimap,
                opaque_core=core.copy(), search_domain=domain.copy())
