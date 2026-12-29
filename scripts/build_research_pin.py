"""Build the extension's transparent toolbar PNGs (development only)."""

from pathlib import Path

from PIL import Image, ImageDraw


def main():
    folder = Path(__file__).resolve().parents[1] / "browser/research_capture/icons"
    folder.mkdir(exist_ok=True)
    master = Image.new("RGBA", (256, 256))
    draw = ImageDraw.Draw(master)
    draw.polygon([(39, 226), (103, 123), (132, 148)], fill="#344b59")
    draw.polygon([(67, 100), (104, 91), (145, 51), (138, 42), (157, 23),
                  (227, 93), (208, 112), (198, 104), (157, 145),
                  (147, 181)], fill="#a52c31")
    draw.polygon([(64, 94), (99, 85), (140, 45), (134, 39), (153, 20),
                  (220, 87), (201, 106), (192, 98), (151, 139),
                  (141, 171)], fill="#ed5546")
    draw.line([(147, 38), (201, 92)], fill="#ffafa0", width=9)
    for size in (16, 32, 48, 128):
        master.resize((size, size), Image.Resampling.LANCZOS).save(folder / f"pin-{size}.png")


if __name__ == "__main__":
    main()
