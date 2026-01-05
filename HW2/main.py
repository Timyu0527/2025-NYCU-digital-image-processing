import numpy as np
import cv2
import argparse

KERNEL_SIZE = 5
SIGMA = 3.0

LAP_KERNEL = np.array([[[0, -1, 0],
                        [-1, 5, -1],
                        [0, -1, 0]],

                       [[-1, -1, -1],
                        [-1, 9, -1],
                        [-1, -1, -1]]])

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--gaussian', action='store_true')
    parser.add_argument('--median', action='store_true')
    parser.add_argument('--laplacian', action='store_true')
    args = parser.parse_args()
    return args

def padding(input_img, kernel_size):
    ############### YOUR CODE STARTS HERE ###############

    hk = kernel_size // 2
    output_img = np.pad(input_img, ((hk, hk), (hk, hk), (0, 0)), mode='reflect')

    ############### YOUR CODE ENDS HERE #################
    return output_img

def convolution(input_img, kernel):
    ############### YOUR CODE STARTS HERE ###############

    H, W, C = input_img.shape
    k = kernel.shape[0]
    output_img = np.zeros_like(input_img, dtype=np.float32)
    padding_img = padding(input_img, k)

    for c in range(C):
        for i in range(H):
            for j in range(W):
                region = padding_img[i:i + k, j:j + k, c]
                output_img[i, j, c] = np.sum(region * kernel)

    output_img = np.clip(output_img, 0, 255).astype(np.uint8)

    ############### YOUR CODE ENDS HERE #################
    return output_img

def gaussian_filter(input_img):
    ############### YOUR CODE STARTS HERE ###############

    center = KERNEL_SIZE // 2

    x = np.arange(-center, center + 1)
    y = np.arange(-center, center + 1)
    xx, yy = np.meshgrid(x, y)

    kernel = (1 / (2 * np.pi * SIGMA**2)) * np.exp(-(xx**2 + yy**2) / (2 * SIGMA**2))
    kernel /= np.sum(kernel)

    ############### YOUR CODE ENDS HERE #################
    return convolution(input_img, kernel)

def median_filter(input_img):
    ############### YOUR CODE STARTS HERE ###############

    H, W ,C = input_img.shape
    k = KERNEL_SIZE
    padding_img = padding(input_img, k)
    output_img = np.zeros_like(input_img)

    for c in range(C):
        for i in range(H):
            for j in range(W):
                region = padding_img[i:i + k, j:j + k, c]
                output_img[i, j, c] = np.median(region)

    ############### YOUR CODE ENDS HERE #################
    return output_img

def laplacian_sharpening(input_img):
    ############### YOUR CODE STARTS HERE ###############

    kernel = LAP_KERNEL[1]
    filtered = convolution(input_img, kernel)

    ############### YOUR CODE ENDS HERE #################
    return filtered

if __name__ == "__main__":
    args = parse_args()

    if args.gaussian:
        input_img = cv2.imread("input_part1.jpg")
        output_img = gaussian_filter(input_img)
        cv2.imwrite("gaussian.jpg", output_img)

    elif args.median:
        input_img = cv2.imread("input_part1.jpg")
        output_img = median_filter(input_img)
        cv2.imwrite("median.jpg", output_img)

    elif args.laplacian:
        input_img = cv2.imread("input_part2.jpg")
        output_img = laplacian_sharpening(input_img)
        cv2.imwrite("laplacian.jpg", output_img)

    else:
        raise ValueError("請指定濾波方式，例如 --gaussian 或 --median")
