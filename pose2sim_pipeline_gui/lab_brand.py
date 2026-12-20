"""One scalable mark for the Qt shell, launcher and Windows icon resources."""

from functools import lru_cache


@lru_cache(maxsize=3)
def mark(size=256):
    from PIL import Image, ImageDraw

    scale = 8
    n = 128 * scale
    image = Image.new("RGBA", (n, n))
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((0, 0, n - 1, n - 1), radius=31 * scale, fill="#20221f")

    def shape(color, p, *segments):
        pts = [p]
        for a, b, c in segments:
            for i in range(1, 37):
                t = i / 36
                u = 1 - t
                pts.append(
                    tuple(
                        u**3 * p[j] + 3 * u * u * t * a[j] + 3 * u * t * t * b[j] + t**3 * c[j] for j in (0, 1)
                    )
                )
            p = c
        draw.polygon([(round(x * scale), round(y * scale)) for x, y in pts], color)

    ink = "#fcfcf5"
    # Long split stride, a lifted arm and a separate circular head.
    shape(
        "#adb0a5",
        (14, 96),
        ((37, 93), (51, 79), (58, 63)),
        ((63, 61), (66, 63), (69, 70)),
        ((57, 94), (36, 99), (14, 96)),
    )
    shape(
        ink,
        (18, 58),
        ((31, 36), (48, 30), (67, 38)),
        ((78, 42), (83, 38), (89, 29)),
        ((93, 44), (78, 52), (68, 50)),
        ((65, 50), (62, 52), (59, 57)),
        ((77, 56), (87, 61), (91, 76)),
        ((94, 88), (99, 96), (111, 101)),
        ((96, 103), (85, 97), (79, 81)),
        ((75, 69), (66, 68), (44, 71)),
        ((38, 72), (36, 67), (40, 61)),
        ((43, 55), (48, 49), (52, 46)),
        ((43, 43), (31, 49), (18, 58)),
    )
    draw.ellipse(tuple(v * scale for v in (59, 13, 78, 32)), "#e4c790")
    return image.resize((size, size), Image.Resampling.LANCZOS)


def application_icon():
    from PySide6.QtGui import QIcon, QImage, QPixmap

    result = QIcon()
    for n in (32, 64, 256):
        rgba = mark(n).tobytes()
        picture = QImage(rgba, n, n, n * 4, QImage.Format_RGBA8888)
        result.addPixmap(QPixmap.fromImage(picture.copy()))
    return result
