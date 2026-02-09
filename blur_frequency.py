"""
Frequency Domain Image Blurring
Author: Purna Chandu
Description:
This script applies Gaussian blurring using
multiplication in the Fourier domain.
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt

# Load image
image = cv2.imread("input/myimage.jpg", cv2.IMREAD_GRAYSCALE)
image = image.astype(np.float32) / 255.0

rows, cols = image.shape

# Create Gaussian kernel
kernel_size = 11
sigma = 2
kernel = cv2.getGaussianKernel(kernel_size, sigma)
kernel = kernel @ kernel.T

# Pad kernel to image size
kernel_padded = np.zeros_like(image)
k_rows, k_cols = kernel.shape
kernel_padded[:k_rows, :k_cols] = kernel

# Shift kernel center
kernel_padded = np.fft.ifftshift(kernel_padded)

# FFT of image and kernel
F = np.fft.fft2(image)
H = np.fft.fft2(kernel_padded)

# Multiply in frequency domain
G = F * H

# Inverse FFT
blurred_frequency = np.fft.ifft2(G)
blurred_frequency = np.real(blurred_frequency)

# Save result
cv2.imwrite("output/frequency_blur.png", (blurred_frequency * 255).astype(np.uint8))

# Display
plt.figure(figsize=(10,4))
plt.subplot(1,2,1)
plt.title("Frequency Domain Blur")
plt.imshow(blurred_frequency, cmap='gray')
plt.axis("off")

plt.subplot(1,2,2)
plt.title("Magnitude Spectrum of Filter")
plt.imshow(np.log(1 + np.abs(np.fft.fftshift(H))), cmap='gray')
plt.axis("off")

plt.show()
