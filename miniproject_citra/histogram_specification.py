import cv2
import numpy as np
import matplotlib.pyplot as plt

# Fungsi untuk menghitung CDF (Cumulative Distribution Function)
def calculate_cdf(hist):
    cdf = hist.cumsum()
    cdf_normalized = cdf / cdf.max()
    return cdf_normalized

# Fungsi Histogram Specification
def histogram_specification(source, reference):
    # Hitung histogram
    hist_src, bins = np.histogram(source.flatten(), 256, [0,256])
    hist_ref, bins = np.histogram(reference.flatten(), 256, [0,256])

    # Hitung CDF
    cdf_src = calculate_cdf(hist_src)
    cdf_ref = calculate_cdf(hist_ref)

    # Buat mapping
    mapping = np.zeros(256, dtype=np.uint8)
    for i in range(256):
        diff = np.abs(cdf_src[i] - cdf_ref)
        mapping[i] = np.argmin(diff)

    # Terapkan mapping ke citra sumber
    matched = mapping[source]

    return matched

# Baca gambar
source = cv2.imread('source.jpg', 0)     # gambar yang akan diperbaiki
reference = cv2.imread('reference.jpg', 0)  # gambar acuan

# Proses histogram specification
result = histogram_specification(source, reference)

print("=== PILIH FILTER ===")
print("1. Histogram Specification")
print("2. Histogram Equalization")
print("3. Gaussian Blur")
print("4. Edge Detection")

pilihan = input("Masukkan pilihan (1-4): ")

if pilihan == '1':
    result = histogram_specification(source, reference)
    title = "Histogram Specification"

elif pilihan == '2':
    result = cv2.equalizeHist(source)
    title = "Histogram Equalization"

elif pilihan == '3':
    result = cv2.GaussianBlur(source, (5,5), 0)
    title = "Gaussian Blur"

elif pilihan == '4':
    result = cv2.Canny(source, 100, 200)
    title = "Edge Detection"

else:
    print("Pilihan tidak valid!")
    exit()

# Tampilkan hasil
plt.figure(figsize=(12,6))

plt.subplot(1,3,1)
plt.title("Source Image")
plt.imshow(source, cmap='gray')

plt.subplot(1,3,2)
plt.title("Reference Image")
plt.imshow(reference, cmap='gray')

plt.subplot(1,3,3)
plt.title("Result Image")
plt.imshow(result, cmap='gray')

plt.show()