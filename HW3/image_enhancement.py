import cv2
import numpy as np


"""
TODO Part 1: Gamma correction
"""
def gamma_correction(img, gamma):
    ret = np.clip((img / 255.0) ** gamma * 255.0, 0, 255).astype(np.uint8)
    return ret

"""
TODO Part 2: Histogram equalization
"""
def histogram_equalization(img):
    channel = list(cv2.split(img))
    for index, _ in enumerate(channel):
        _, counts = np.unique(channel[index], return_counts=True)
        pdf = counts / counts.sum()
        prefix = np.cumsum(pdf)
        translation = 255 * prefix
        new_img = translation[channel[index]]
        channel[index] = new_img.astype(np.uint8)

    return cv2.merge(channel)

"""
Bonus
"""
def other_enhancement_algorithm():
    raise NotImplementedError


"""
Main function
"""
def main():
    img = cv2.imread("data/image_enhancement/input.bmp")

    # TODO: modify the hyperparameter
    gamma_list = [0.2, 0.4, 2.5] # gamma value for gamma correction

    # TODO Part 1: Gamma correction
    for gamma in gamma_list:
        gamma_correction_img = gamma_correction(img, gamma)

        cv2.imshow("Gamma correction | Gamma = {}".format(gamma), np.vstack([img, gamma_correction_img]))
        # cv2.imwrite(f'picture/Gamma correction | Gamma = {gamma}.jpg', gamma_correction_img)
        cv2.waitKey(0)

    # TODO Part 2: Image enhancement using the better balanced image as input
    histogram_equalization_img = histogram_equalization(img)

    cv2.imshow("Histogram equalization", np.vstack([img, histogram_equalization_img]))
    # cv2.imwrite("picture/Histogram equalization.jpg", histogram_equalization_img)
    cv2.waitKey(0)


if __name__ == "__main__":
    main()
