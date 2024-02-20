from PIL import Image
import numpy as np
import matplotlib.pyplot as plt

def get_track(file_path):
    img = Image.open(file_path)
    width, height = img.size
    img_array = np.array(img)
    track = []
    for x in range(width):
        for y in range(height):
            pixel = img.getpixel((x, y))
            if pixel == 255:
                track.append((x, y))

    return track

def get_edge(png_path):
    img = Image.open(png_path)
    img = img.convert("1")
    width, height = img.size
    edge_points = []
    for x in range(1, width - 1):
        for y in range(1, height - 1):
            middle_pixel = img.getpixel((x, y))
            if middle_pixel != 0:
                black_pixel_count = 0
                for dx in range(-1, 2):
                    for dy in range(-1, 2):
                        window = img.getpixel((x + dx, y + dy))
                        if window == 0:
                            black_pixel_count += 1
                if black_pixel_count > 1:
                    edge_points.append((x, y))

    return edge_points

edge_list = get_edge("./maps/circle.png")
print(len(edge_list))
for point in edge_list:
    plt.scatter(point[0], point[1], c='black', s=1)

plt.title('Image with Edge Points')
plt.show()