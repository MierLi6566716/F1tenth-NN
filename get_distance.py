from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import math

def get_track(file_path):
    img = Image.open(file_path)
    img = img.convert("1")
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

def find_distance(x, y):
    res = math.sqrt((x[0]-y[0])**2 + (x[1]-y[1])**2)
    return res

def find_closest_point(point_list, given_point):
    min_distance = float('inf')
    closest_point = None
    for point in point_list:
        distance = find_distance(point, given_point)
        if distance < min_distance:
            min_distance = distance
            closest_point = point
            
    return (closest_point, min_distance)

def get_distance(png_path, point):
    track = get_track(png_path)
    if not (point in track):
         raise Exception("Point not on track")
    else:
        edge_list = get_edge(png_path)

        return find_closest_point(edge_list, point)



edge_list = get_edge("./maps/loop1.png")
track = get_track("./maps/loop1.png")

# print(get_distance("./maps/loop1.png", (102,110)))
for point in edge_list:
    plt.scatter(point[0], point[1], c='black', s=0.1)
# plt.scatter(102, 110, c='red', s=4)
# plt.scatter(112, 125, c='green', s=4)
plt.title('Image with Edge Points')
plt.show()