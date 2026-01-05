import cv2
import numpy as np
import os
import queue

OFFSET = [[(-1, 0), (0, -1)],
          [(-1, -1), (-1, 0), (-1, 1), (0, -1)]]  # 8-connectivity

class DisjointSet:
    def __init__(self, size):
        self.parent = [i for i in range(size)]

    def find(self, x):
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])
        return self.parent[x]

    def union(self, a, b):
        root_a = self.find(a)
        root_b = self.find(b)
        if root_a < root_b:
            self.parent[root_b] = root_a
        elif root_a > root_b:
            self.parent[root_a] = root_b

"""
TODO Binary transfer
"""
def to_binary(img):
    binary_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, binary_img = cv2.threshold(binary_img, 127, 255, cv2.THRESH_BINARY)
    binary_img = 1 - (binary_img // 255)
    cv2.imwrite("debug.png", binary_img * 255)
    return binary_img


"""
TODO Two-pass algorithm
"""
def two_pass(binary_img, connectivity):
    index = 1
    offset = OFFSET[connectivity // 4 - 1]
    labels = np.zeros_like(binary_img, dtype=np.int32)
    img_size = binary_img.shape
    ds = DisjointSet(img_size[0] * img_size[1])

    # First pass
    for i in range(img_size[0]):
        for j in range(img_size[1]):
            if binary_img[i, j] == 1:
                has_neighbor = False
                for x, y in offset:
                    if 0 <= i + x and i + x < img_size[0] and 0 <= j + y and j + y < img_size[1]:
                        if binary_img[i + x, j + y] == 1:
                            has_neighbor = True
                            if labels[i + x, j + y] != 0:
                                if labels[i, j] == 0:
                                    labels[i, j] = labels[i + x, j + y]
                                else:
                                    labels[i, j] = min(labels[i, j], labels[i + x, j + y])
                            ds.union(i * img_size[1] + j, (i + x) * img_size[1] + (j + y))

                if not has_neighbor:
                    labels[i, j] = index
                    index += 1

    # Second pass
    for i in range(img_size[0]):
        for j in range(img_size[1]):
            if labels[i, j] != 0:
                f_pos = ds.find(i * img_size[1] + j)
                labels[i, j] = labels[f_pos // img_size[1], f_pos % img_size[1]]
    return labels

"""
TODO Seed filling algorithm
"""
def seed_filling(binary_img, connectivity):
    offset = [(-1, 0), (0, -1), (1, 0), (0, 1)] if connectivity == 4 else [(-1, -1), (-1, 0), (-1, 1),
                                                                           (0, -1),           (0, 1),
                                                                           (1, -1),  (1, 0),  (1, 1)]
    img_size = binary_img.shape
    labels = np.zeros_like(binary_img, dtype=np.int32)
    index = 1
    for i in range(img_size[0]):
        for j in range(img_size[1]):
            if binary_img[i, j] == 1 and labels[i, j] == 0:
                q = queue.Queue()
                q.put((i, j))
                labels[i, j] = index
                while not q.empty():
                    x, y = q.get()
                    for dx, dy in offset:
                        nx, ny = x + dx, y + dy
                        if 0 <= nx and nx < img_size[0] and 0 <= ny and ny < img_size[1]:
                            if binary_img[nx, ny] == 1 and labels[nx, ny] == 0:
                                labels[nx, ny] = index
                                q.put((nx, ny))
                index += 1
    return labels

"""
Bonus
"""
def other_cca_algorithm():
    raise NotImplementedError


"""
TODO Color mapping
"""
def color_mapping(label_img):
    labels = np.unique(label_img)
    palette = [(i * 37 % 256, i * 53 % 256, i * 101 % 256) for i in range(max(labels) + 1)]
    color_map = {label: palette[label] for label in labels}
    color_map[0] = (0, 0, 0)
    color_img = np.array([[color_map[label] for label in row] for row in label_img], dtype=np.uint8)
    return color_img



"""
Main function
"""
def main():

    os.makedirs("result/connected_component/two_pass", exist_ok=True)
    os.makedirs("result/connected_component/seed_filling", exist_ok=True)
    connectivity_type = [4, 8]

    for i in range(2):
        img = cv2.imread("data/connected_component/input{}.png".format(i + 1))

        for connectivity in connectivity_type:

            # TODO Part1: Transfer to binary image
            binary_img = to_binary(img)

            # TODO Part2: CCA algorithm
            two_pass_label = two_pass(binary_img, connectivity)
            seed_filling_label = seed_filling(binary_img, connectivity)

            # TODO Part3: Color mapping
            two_pass_color = color_mapping(two_pass_label)
            seed_filling_color = color_mapping(seed_filling_label)

            cv2.imwrite("result/connected_component/two_pass/input{}_c{}.png".format(i + 1, connectivity), two_pass_color)
            cv2.imwrite("result/connected_component/seed_filling/input{}_c{}.png".format(i + 1, connectivity), seed_filling_color)


if __name__ == "__main__":
    main()