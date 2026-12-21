"""Draw the MapsDrone Suite eagle icon (PNG + multi-size ICO)."""
from pathlib import Path
from PIL import Image, ImageDraw, ImageFilter

S = 2048
k = S / 100.0
P = lambda pts: [(x * k, y * k) for x, y in pts]
img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
d = ImageDraw.Draw(img)
# badge
d.ellipse(P([(2, 2), (98, 98)]), fill=(214, 160, 32, 255))            # gold ring
d.ellipse(P([(6, 6), (94, 94)]), fill=(14, 38, 72, 255))              # deep navy
d.ellipse(P([(8, 8), (92, 92)]), fill=(20, 54, 102, 255))
head = Image.new("RGBA", (S, S), (0, 0, 0, 0))
h = ImageDraw.Draw(head)
# brown neck / shoulder feathers
h.polygon(P([(10, 100), (14, 74), (20, 80), (24, 66), (30, 76), (36, 62), (42, 74), (48, 62), (54, 74), (60, 64),
             (64, 76), (70, 68), (72, 100)]), fill=(112, 66, 30, 255))
# white head
h.polygon(P([(22, 74), (20, 58), (24, 44), (32, 33), (44, 25), (56, 22), (66, 24), (74, 29), (79, 35), (76, 46),
             (74, 52), (78, 56), (72, 60), (64, 64), (58, 70), (52, 66), (46, 72), (40, 64), (34, 72), (28, 64)]),
          fill=(250, 250, 246, 255))
# feather strokes on the head
for pts in ([(30, 50), (38, 44), (46, 41)], [(28, 58), (36, 54), (44, 52)], [(34, 64), (42, 60), (50, 59)]):
    h.line(P(pts), fill=(205, 208, 214, 255), width=int(1.2 * k), joint="curve")
# beak
h.polygon(P([(73, 31), (82, 33), (90, 38), (95, 45), (96, 53), (93, 60), (91, 54), (87, 51), (81, 52), (74, 52),
             (76, 45)]), fill=(246, 184, 24, 255))
h.line(P([(74, 47), (86, 47), (90, 50)]), fill=(176, 112, 8, 255), width=int(1.0 * k))    # mouth line
# eye and brow
h.ellipse(P([(62.5, 34.5), (69.5, 41.5)]), fill=(230, 160, 20, 255))
h.ellipse(P([(64.3, 36.3), (67.9, 39.9)]), fill=(10, 10, 12, 255))
h.ellipse(P([(65.2, 36.8), (66.4, 38.0)]), fill=(255, 255, 255, 255))
h.polygon(P([(55, 33), (63, 31), (73, 32), (70, 35), (62, 35)]), fill=(70, 74, 84, 255))
# clip head to badge interior
mask = Image.new("L", (S, S), 0)
ImageDraw.Draw(mask).ellipse(P([(8, 8), (92, 92)]), fill=255)
head.putalpha(Image.composite(head.getchannel("A"), Image.new("L", (S, S), 0), mask))
shadow = head.getchannel("A").filter(ImageFilter.GaussianBlur(k * 1.2))
sh = Image.new("RGBA", (S, S), (0, 0, 0, 110))
sh.putalpha(Image.composite(shadow.point(lambda v: v * 0.45), Image.new("L", (S, S), 0), mask))
img.alpha_composite(sh, (int(k * 0.8), int(k * 1.0)))
img.alpha_composite(head)
out = Path(__file__).resolve().parent.parent / "mapsdrone" / "ui" / "assets"
big = img.resize((1024, 1024), Image.LANCZOS)
big.save(out / "eagle.png")
big.resize((256, 256), Image.LANCZOS).save(out / "eagle_256.png")
big.save(out / "eagle.ico", sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
print("ok")
