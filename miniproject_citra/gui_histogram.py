import cv2
import numpy as np
import tkinter as tk
from tkinter import filedialog, ttk
from PIL import Image, ImageTk

# =============================
# Fungsi Histogram Specification
# =============================
def calculate_cdf(hist):
    cdf = hist.cumsum()
    return cdf / cdf.max()

def histogram_specification(source, reference):
    hist_src, _ = np.histogram(source.flatten(), 256, [0,256])
    hist_ref, _ = np.histogram(reference.flatten(), 256, [0,256])

    cdf_src = calculate_cdf(hist_src)
    cdf_ref = calculate_cdf(hist_ref)

    mapping = np.zeros(256, dtype=np.uint8)
    for i in range(256):
        diff = np.abs(cdf_src[i] - cdf_ref)
        mapping[i] = np.argmin(diff)
 
    return mapping[source]

# =============================
# Global variable
# =============================
source_img = None
reference_img = None

# =============================
# Load Image Functions
# =============================
def load_source():
    global source_img
    path = filedialog.askopenfilename()
    if path:
        source_img = cv2.imread(path, 0)
        show_image(source_img, panel_source)

def load_reference():
    global reference_img
    path = filedialog.askopenfilename()
    if path:
        reference_img = cv2.imread(path, 0)
        show_image(reference_img, panel_ref)

# =============================
# Display Image
# =============================
def show_image(img, panel):
    img = cv2.resize(img, (250, 250))
    img = Image.fromarray(img)
    img = ImageTk.PhotoImage(img)
    panel.config(image=img)
    panel.image = img

# =============================
# Process Image
# =============================
def process():
    global source_img, reference_img

    if source_img is None:
        print("Upload source image dulu!")
        return

    pilihan = combo.get()

    if pilihan == "Histogram Specification":
        if reference_img is None:
            print("Upload reference image dulu!")
            return
        result = histogram_specification(source_img, reference_img)

    elif pilihan == "Histogram Equalization":
        result = cv2.equalizeHist(source_img)

    elif pilihan == "Gaussian Blur":
        result = cv2.GaussianBlur(source_img, (5,5), 0)

    elif pilihan == "Edge Detection":
        result = cv2.Canny(source_img, 100, 200)

    else:
        print("Pilih filter dulu!")
        return

    show_image(result, panel_result)

# =============================
# GUI Layout
# =============================
root = tk.Tk()
root.title("Image Processing GUI - Histogram")

# Tombol upload
tk.Button(root, text="Load Source", command=load_source).grid(row=0, column=0)
tk.Button(root, text="Load Reference", command=load_reference).grid(row=0, column=1)

# Dropdown filter
combo = ttk.Combobox(root, values=[
    "Histogram Specification",
    "Histogram Equalization",
    "Gaussian Blur",
    "Edge Detection"
])
combo.grid(row=1, column=0, columnspan=2)
combo.set("Pilih Filter")

# Tombol proses
tk.Button(root, text="Proses", command=process).grid(row=2, column=0, columnspan=2)

# Panel gambar
panel_source = tk.Label(root)
panel_source.grid(row=3, column=0)

panel_ref = tk.Label(root)
panel_ref.grid(row=3, column=1)

panel_result = tk.Label(root)
panel_result.grid(row=3, column=2)

root.mainloop()