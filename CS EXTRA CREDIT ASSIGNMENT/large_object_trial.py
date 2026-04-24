import numpy as np
import cv2
import matplotlib.pyplot as plt
import imageio
import os

# Load the Hubble image
hubbleim = cv2.imread('hubble.jpg')

# Convert the image to grayscale
gray_image = cv2.cvtColor(hubbleim, cv2.COLOR_BGR2GRAY)


# Function to count objects in the image
def count_objects(image, size):
    """
    Count objects in the image based on a minimum size threshold.

    Parameters:
        image (numpy.ndarray): Input image.
        size (int): Minimum size of objects to count.

    Returns:
        int: Number of objects counted.
    """
    image = np.array(image, np.uint8)
    # Threshold the image to separate objects from the background
    _, thresholded_image = cv2.threshold(image, 200, 255, cv2.THRESH_BINARY)

    # Find contours in the thresholded image
    contours, _ = cv2.findContours(thresholded_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    # Filter contours based on area to remove noise
    min_contour_area = size  # Adjust this threshold based on your specific use case
    filtered_contours = [cnt for cnt in contours if cv2.contourArea(cnt) > min_contour_area]

    # Count the objects
    object_count = len(filtered_contours)

    return object_count


# Function to delete small objects
def peel_off(gray_img, color_img, kernal, threshold):
    """
    Peel off small objects from the image using blurring and thresholding.

    Parameters:
        gray_img (numpy.ndarray): Grayscale input image.
        color_img (numpy.ndarray): Color input image.
        kernal (int): Size of the kernel for blurring.
        threshold (float): Threshold value for deleting dim areas.

    Returns:
        tuple: Processed grayscale and color images.
    """
    blurred_image = cv2.blur(gray_img, (kernal, kernal))  # Blur image using nxn grid
    blurred_image = blurred_image / np.max(blurred_image)  # Normalize image range to [0, 1]
    blurred_image[blurred_image <= threshold] = 0  # Delete dim areas in the image
    blurred_image[blurred_image > threshold] = 1  # Preserve bright areas in the image

    # Element-wise multiplication to delete dim items and keep bright items
    processed_gray = gray_img * blurred_image
    processed_color = 0 * color_img  # Create a new image for the processed image
    processed_color[:, :, 0] = color_img[:, :, 0] * blurred_image
    processed_color[:, :, 1] = color_img[:, :, 1] * blurred_image
    processed_color[:, :, 2] = color_img[:, :, 2] * blurred_image

    return processed_gray, processed_color


# Function to find the smallest object size in the image
def find_smallest_size(img):
    """
    Find the smallest object size in the image.

    Parameters:
        img (numpy.ndarray): Input image.

    Returns:
        int: Size of the smallest object.
    """
    min_size = 5  # Starting size for smallest object
    max_size = 1000  # Stopping condition
    num_items = count_objects(img, min_size)  # Initial number of objects

    for i in range(1, max_size):
        if count_objects(img, min_size + i) < num_items:
            smallest_size = min_size + i
            break

    return smallest_size


def return_n_objects(gray_image, color_image, n):
    """
    Generate a GIF showing the process of deleting small objects and leaving the largest n objects

    Parameters:
        gray_image (numpy.ndarray): Grayscale input image.
        color_image (numpy.ndarray): Color input image.
        n (int): Desired number of objects.

    Returns:
        None
    """
    file_name = []  # list for the gif
    threshold = 0.1  # how dim the blured pixel needs to be in order to delete that area
    patience = 5  # how many iterations to wait until making the deletion more aggressive
    counter = 0  # to compare to patience
    kernal = 11  # size of nxn grid that is blurred, we start with a relatively small value
    num_objects = count_objects(gray_image, 5)  # number of objects currently
    epochs = 250  # maximum epochs

    for i in range(epochs):
        # Create the image for the gif
        filename = f'{i}.png'
        plt.imshow(color_image)
        plt.title(str('iteration: ' + str(i) + ' num_objects: ' + str(num_objects) + ' desired num_obj: ' + str(n)))
        plt.savefig(filename)
        file_name.append(filename)
        plt.clf()
        plt.close()

        num_objects = count_objects(gray_image, 5)  # update number of objects
        gray_image, color_image = peel_off(gray_image, color_image, kernal, threshold)  # delete smaller objects

        if num_objects == count_objects(gray_image, 5):  # checks to see if the number of ojbects remains unchanged
            counter += 1  # if it is unchanged, the counter goes up
        else:
            counter = 0  # if not, reset the counter

        if counter >= patience:  # if the counter exceeds the patience, we set the variables to delete more aggressively
            if kernal < 20:  # start by increasing the kernal size
                kernal += 2
            else:  # eventually we need to increase the threshold, in practice increasing the kernal size will eventually stop working in deleting more objects
                threshold += 0.025
            counter = 0

        if num_objects <= n:  # if the number of objects in the image is less than or equal to the n (the desired number of objects), we stop the process
            filename = f'{i+1}.png'
            plt.imshow(color_image)
            plt.title(str('iteration: ' + str(i) + ' num_objects: ' + str(num_objects) + ' desired num_obj: ' + str(n)))
            plt.savefig(filename)
            file_name.append(filename)
            plt.clf()
            plt.close()
            break

    # GIF writing
    with imageio.get_writer(str(n) + ' large object finder.gif', mode='I') as writer:
        for filename in file_name:
            image = imageio.imread(filename)
            writer.append_data(image)
        for i in range(40):  # last image will last longer in the gif to make it more visually impactful
            image = imageio.imread(file_name[-1])
            writer.append_data(image)

    for filename in set(file_name):
        os.remove(filename)


# Function to generate a GIF showing the process of preserving large objects
def return_large_objects(gray_image, color_image, size):
    """
    Generate a GIF showing the process of preserving large objects.

    Parameters:
        gray_image (numpy.ndarray): Grayscale input image.
        color_image (numpy.ndarray): Color input image.
        size (int): Desired size of objects to preserve.

    Returns:
        None
    """
    file_name = []
    threshold = 0.2
    patience = 5
    counter = 0
    kernal = 11
    epochs = 250

    for i in range(epochs):
        filename = f'{i}.png'
        plt.imshow(color_image)
        plt.title(str('iters: ' + str(i) + ' smallest size: ' + str(
            find_smallest_size(gray_image)) + 'desired smallest size: ' + str(size)))
        plt.savefig(filename)
        file_name.append(filename)
        plt.clf()
        plt.close()

        gray_image, color_image = peel_off(gray_image, color_image, kernal, threshold)

        if find_smallest_size(gray_image) < size:
            counter += 1
        else:
            filename = f'{i + 1}.png'
            plt.imshow(gray_image, cmap='gray')
            plt.title(str('iters: ' + str(i) + ' smallest size: ' + str(
                find_smallest_size(gray_image)) + ' desired smallest size: ' + str(size)))
            plt.savefig(filename)
            file_name.append(filename)
            plt.clf()
            plt.close()
            break

        if counter >= patience:
            if kernal > 20:
                threshold += 0.025
            else:
                kernal += 2
            counter = 0

    with imageio.get_writer(str(size) + ' sized object finder.gif', mode='I') as writer:
        for filename in file_name:
            image = imageio.imread(filename)
            writer.append_data(image)
        for i in range(40):  # last image will last longer in the gif
            image = imageio.imread(file_name[-1])
            writer.append_data(image)

    for filename in set(file_name):
        os.remove(filename)


# Trial runs to illustrate the success
hubbleim = cv2.imread('hubble.jpg')
gray_image = cv2.cvtColor(hubbleim, cv2.COLOR_BGR2GRAY)
return_n_objects(gray_image, hubbleim, 10)

hubbleim = cv2.imread('hubble.jpg')
gray_image = cv2.cvtColor(hubbleim, cv2.COLOR_BGR2GRAY)
return_n_objects(gray_image, hubbleim, 20)

hubbleim = cv2.imread('hubble.jpg')
gray_image = cv2.cvtColor(hubbleim, cv2.COLOR_BGR2GRAY)
return_large_objects(gray_image, hubbleim, 7)