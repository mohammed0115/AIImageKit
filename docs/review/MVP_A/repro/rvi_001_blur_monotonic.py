"""RVI-001. Re-blur score is not monotone in Gaussian sigma, and heavy blur passes the default gate.

Oracle: Laplacian variance (OpenCV), which falls as sigma rises. The library score does not.
"""

from __future__ import annotations

import sys

import cv2
import numpy as np

sys.path.insert(0, "/home/mohammed/AIImageKit-review")

from aiimagekit.quality.blur import assess_blur, laplacian_variance

checker = (np.indices((96, 96)).sum(axis=0) // 4 % 2).astype(np.uint8) * 255
print("sigma score verdict laplacian")
for sigma in (0.0, 0.4, 0.8, 1.2, 2.0, 3.0, 4.0, 6.0):
    img = checker if sigma == 0 else cv2.GaussianBlur(checker, (0, 0), sigma)
    report = assess_blur(img)
    print(
        f"{sigma:3.1f} {report.score.value:.4f} {report.verdict.value:4} "
        f"{laplacian_variance(img):.1f}"
    )
