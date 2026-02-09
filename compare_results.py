"""
Comparison of Spatial and Frequency Domain Blurring
Author: Purna Chandu
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt

# Load results
spatial = cv2.imread("output/spatial_blur.png", cv2.IMREAD_GRAYSCALE)
frequency = cv2.imread("output/frequency_blur.png", cv2.IMREAD_GRAYSCALE)

spatial = spatial.astype(np.float32)
frequency = frequency.astype(np.float32)

# Difference
difference = np.abs(spatial - frequency)

# Error metrics
print("Maximum difference:", np.max(difference))
print("Mean difference:", np.mean(difference))

# Save difference image
cv2.imwrite("output/difference.png", difference.astype(np.uint8))

# Display comparison
plt.figure(figsize=(12,4))

plt.subplot(1,3,1)
plt.title("Spatial Blur")
plt.imshow(spatial, cmap='gray')
plt.axis("off")

plt.subplot(1,3,2)
plt.title("Frequency Blur")
plt.imshow(frequency, cmap='gray')
plt.axis("off")

plt.subplot(1,3,3)
plt.title("Difference Image")
plt.imshow(difference, cmap='gray')
plt.axis("off")

plt.show()
