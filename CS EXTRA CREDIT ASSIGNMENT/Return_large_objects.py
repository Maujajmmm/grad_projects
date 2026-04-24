import numpy as np
import cv2
import matplotlib.pyplot as plt
from copy import copy, deepcopy
import imageio
import os

file_name = []

hubbleim = cv2.imread('hubble.jpg')
gray_image = cv2.cvtColor(hubbleim, cv2.COLOR_BGR2GRAY)


sobel_x = cv2.Sobel(gray_image, cv2.CV_64F, 1, 0, ksize=11)
sobel_y = cv2.Sobel(gray_image, cv2.CV_64F, 0, 1, ksize=11)
edge_magnitude = np.sqrt(sobel_x**2 + sobel_y**2)
edge_magnitude = edge_magnitude*255/np.max(edge_magnitude)
print(np.max((edge_magnitude)))

peel_1 = gray_image-edge_magnitude

# plt.figure(figsize=(12, 6))
# plt.subplot(131), plt.imshow(cv2.cvtColor(hubbleim, cv2.COLOR_BGR2RGB))
# plt.title('Original Image'), plt.xticks([]), plt.yticks([])
# plt.subplot(132), plt.imshow(gray_image, cmap='gray')
# plt.title('Grayscale Image'), plt.xticks([]), plt.yticks([])
# plt.subplot(133), plt.imshow(edge_magnitude, cmap='gray')
# plt.title('Edges'), plt.xticks([]), plt.yticks([])

#plt.show()


def rescale(img):
    # Ensure all values are non-negative (shift by the minimum value)
    img_shifted = img - img.min()

    # Rescale the image to the range [0, 255]
    max_shifted = img_shifted.max()
    if max_shifted != 0:
        img_rescaled = (img_shifted / max_shifted * 255).astype(np.uint8)
    else:
        img_rescaled = np.zeros_like(img_shifted, dtype=np.uint8)

    return img_rescaled

def peel_off(img, threshold):
    sobel_x = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)
    edge_magnitude = np.sqrt(sobel_x ** 2 + sobel_y ** 2)
    edge_magnitude = edge_magnitude / np.max(edge_magnitude)
    edge_magnitude[edge_magnitude <= threshold] = 0
    edge_magnitude[edge_magnitude > threshold] = 1
    peeled_img = img - img*edge_magnitude
    #peeled_img = rescale(peeled_img)
    return peeled_img
plt.clf()
for i in range(40):
    filename = f'{i}.png'
    plt.imshow(gray_image, cmap='gray')
    plt.title(i)
    plt.savefig(filename)
    file_name.append(filename)
    plt.clf()
    plt.close()
    gray_image = peel_off(gray_image, 1-i/60)



with imageio.get_writer('peel_off_mod.gif', mode ='I') as writer:
    for filename in file_name:
        image = imageio.imread(filename)
        writer.append_data(image)
for filename in set(file_name):
    os.remove(filename)
