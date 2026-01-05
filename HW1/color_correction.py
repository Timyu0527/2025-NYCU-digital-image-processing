import cv2
import numpy as np
import os


"""
TODO White patch algorithm
"""
def white_patch_algorithm(img):
    b, g, r = cv2.split(img)
    b = b.astype(np.float32)
    g = g.astype(np.float32)
    r = r.astype(np.float32)

    b_max = np.max(b)
    g_max = np.max(g)
    r_max = np.max(r)

    b = np.clip(b * 255 / b_max, 0, 255).astype(np.uint8)
    g = np.clip(g * 255 / g_max, 0, 255).astype(np.uint8)
    r = np.clip(r * 255 / r_max, 0, 255).astype(np.uint8)

    return cv2.merge([b, g, r])

"""
TODO Gray-world algorithm
"""
def gray_world_algorithm(img):
    b, g, r = cv2.split(img)

    b_avg = np.mean(b)
    g_avg = np.mean(g)
    r_avg = np.mean(r)
    avg = (b_avg + g_avg + r_avg) / 3

    b = np.clip(b * avg / b_avg, 0, 255).astype(np.uint8)
    g = np.clip(g * avg / g_avg, 0, 255).astype(np.uint8)
    r = np.clip(r * avg / r_avg, 0, 255).astype(np.uint8)

    return cv2.merge([b, g, r])

"""
Bonus
"""
def other_white_balance_algorithm():
    raise NotImplementedError


"""
Main function
"""
def main():

    os.makedirs("result/color_correction", exist_ok=True)
    for i in range(2):
        img = cv2.imread("data/color_correction/input{}.bmp".format(i + 1))

        # TODO White-balance algorithm
        white_patch_img = white_patch_algorithm(img)
        gray_world_img = gray_world_algorithm(img)

        cv2.imwrite("result/color_correction/white_patch_input{}.bmp".format(i + 1), white_patch_img)
        cv2.imwrite("result/color_correction/gray_world_input{}.bmp".format(i + 1), gray_world_img)

if __name__ == "__main__":
    main()