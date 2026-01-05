import cv2
import numpy as np

def psf2otf(psf, out_shape):
    psf = np.array(psf, dtype=np.float64)
    otf = np.zeros(out_shape, dtype=np.float64)
    ph, pw = psf.shape[:2]
    otf[:ph, :pw] = psf

    cy, cx = (ph // 2), (pw // 2)
    otf = np.roll(otf, -cy, axis=0)
    otf = np.roll(otf, -cx, axis=1)

    otf = np.fft.fft2(otf)
    return otf

"""
TODO Part 1: Motion blur PSF generation
"""
def generate_motion_blur_psf(length, theta, samples=32):
    theta = np.deg2rad(theta)
    u = np.array([np.cos(theta), np.sin(theta)], dtype=np.float64)
    kernel_size = (length | 1) + 2
    center = ((kernel_size - 1) // 2, (kernel_size - 1) // 2)

    t = np.linspace(0.0, 1.0, samples, endpoint=True)

    offsets = (t - 0.5)[:, None] * length * u[None, :]
    p = np.stack([np.full(samples, center[0]), np.full(samples, center[1])], axis=1) + offsets
    x = p[:, 0]
    y = p[:, 1]

    psf = np.zeros((kernel_size, kernel_size), dtype=np.float64)

    xi = np.rint(x).astype(np.int32)
    yi = np.rint(y).astype(np.int32)
    for i in range(samples):
        if 0 <= yi[i] < kernel_size and 0 <= xi[i] < kernel_size:
                psf[yi[i], xi[i]] += 1

    s = psf.sum()
    if s > 0:
        psf /= s

    return psf


"""
TODO Part 2: Wiener filtering
"""
def wiener_filtering(img, psf, K=0.01, eps=1e-8):
    otf = psf2otf(psf, img.shape[:2])

    img = img.astype(np.float32)
    img /= 255.0

    H_conj = np.conj(otf)
    denom = (np.abs(otf) ** 2) + K

    def _proc(gray):
        y = np.fft.fft2(gray)
        x_hat = (H_conj / (denom + eps)) * y
        x = np.fft.ifft2(x_hat).real
        return x

    if img.ndim == 2:
        out = _proc(img)
    else:
        channels = []
        for c in range(img.shape[2]):
            channels.append(_proc(img[..., c]))
        out = np.stack(channels, axis=2)

    out = np.clip(out, 0.0, 1.0)
    out = (out * 255.0).round().astype(np.uint8)
    return out

"""
TODO Part 3: Constrained least squares filtering
"""
def constrained_least_square_filtering(img, psf):
    img = img.astype(np.float64)
    img /= 255.0
    g = img.copy()
    H = psf2otf(psf, img.shape[:2])
    G = np.fft.fft2(g, axes=(0,1))
    p = np.array([[0, -1, 0],
                  [-1, 4, -1],
                  [0, -1, 0]], dtype=np.float64)
    P = psf2otf(p, img.shape[:2])
    gamma = 1.0
    H_conj = np.conj(H)
    denom = (np.abs(H) ** 2) + (gamma * (np.abs(P) ** 2))

    if img.ndim == 3:
        H = H[:, :, None]
        H_conj = H_conj[:, :, None]   # (H,W,1)
        denom  = denom[:, :, None]   # (H,W,1)
        P = P[:, :, None]

    Fhat = (H_conj / denom) * G
    fhat = np.fft.ifft2(Fhat, axes=(0,1)).real
    fhat = np.clip(fhat, 0.0, 1.0)
    fhat = (fhat * 255.0).round().astype(np.uint8)
    return fhat

"""
Bouns
"""
def other_restoration_algorithm():
    raise NotImplementedError


def compute_PSNR(image_original, image_restored):
    # PSNR = 10 * log10(max_pixel^2 / MSE)
    psnr = 10 * np.log10(255 ** 2 / np.mean((image_original.astype(np.float64) - image_restored.astype(np.float64)) ** 2))

    return psnr


"""
Main function
"""
def main():
    for i in range(2):
        img_original = cv2.imread("data/image_restoration/testcase{}/input_original.png".format(i + 1))
        img_blurred = cv2.imread("data/image_restoration/testcase{}/input_blurred.png".format(i + 1))

        # TODO Part 1: Motion blur PSF generation
        psf = generate_motion_blur_psf(length=40, theta=135)

        # TODO Part 2: Wiener filtering
        wiener_img = wiener_filtering(img_blurred, psf)

        # TODO Part 3: Constrained least squares filtering
        constrained_least_square_img = constrained_least_square_filtering(img_blurred, psf)

        print("\n---------- Testcase {} ----------".format(i))
        print("Method: Wiener filtering")
        print("PSNR = {}\n".format(compute_PSNR(img_original, wiener_img)))

        print("Method: Constrained least squares filtering")
        print("PSNR = {}\n".format(compute_PSNR(img_original, constrained_least_square_img)))

        cv2.imshow("window", np.hstack([img_blurred, wiener_img, constrained_least_square_img]))
        # cv2.imwrite(f'picture/wiener_{i}.jpg', wiener_img)
        # cv2.imwrite(f'picture/clsr_{i}.jpg', constrained_least_square_img)
        cv2.waitKey(0)


if __name__ == "__main__":
   main()