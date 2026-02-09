"""
Spatial Domain Image Blurring using Convolution
Author: Purna Chandu
Description:
This script applies Gaussian blurring to an image
using spatial domain convolution.
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt

# Load image (grayscale)
image = cv2.imread("input/myimage.jpg", cv2.IMREAD_GRAYSCALE)
image = image.astype(np.float32) / 255.0

# Create Gaussian kernel
kernel_size = 11
sigma = 2
gaussian_kernel = cv2.getGaussianKernel(kernel_size, sigma)
gaussian_kernel = gaussian_kernel @ gaussian_kernel.T

# Apply spatial convolution
blurred_spatial = cv2.filter2D(image, -1, gaussian_kernel)

# Save result
cv2.imwrite("output/spatial_blur.png", (blurred_spatial * 255).astype(np.uint8))

# Display
plt.figure(figsize=(10,4))
plt.subplot(1,2,1)
plt.title("Original Image")
plt.imshow(image, cmap='gray')
plt.axis("off")

plt.subplot(1,2,2)
plt.title("Spatial Domain Blur")
plt.imshow(blurred_spatial, cmap='gray')
plt.axis("off")

plt.show()
