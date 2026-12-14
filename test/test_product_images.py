"""商品图套图测试：抠图、四种模板渲染、文字缩放边界。

按文件路径加载模块，避免 import app.services 连带拉全套依赖；
product_images 本身只依赖 Pillow（loguru 可选）。
"""

import importlib.util
import os
import unittest

from PIL import Image, ImageDraw

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_spec = importlib.util.spec_from_file_location(
    "product_images",
    os.path.join(_ROOT, "app", "services", "product_images.py"),
)
product_images = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(product_images)

_PRODUCT_PHOTO = os.path.expanduser(
    "~/workspace/user/files/"
    "6632C960-B0F5-4C37-A937-DF81EADC6020-photo-3E63B5E2-356C-4ED6-9E5A-5CE95BE5A8C9.jpg"
)


def _synthetic_product():
    """白底合成产品图：黑色阶梯块 + 彩色瓶子块。"""
    img = Image.new("RGB", (800, 600), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.rectangle([100, 350, 700, 520], fill=(20, 20, 20))
    draw.rectangle([100, 260, 520, 350], fill=(30, 30, 30))
    draw.rectangle([160, 140, 220, 260], fill=(200, 150, 60))
    draw.rectangle([300, 110, 370, 260], fill=(120, 70, 30))
    draw.rectangle([480, 200, 560, 350], fill=(180, 120, 50))
    return img


class CutoutTest(unittest.TestCase):
    def test_white_background_cutout_has_transparency(self):
        cutout, ok = product_images.cutout_product(_synthetic_product())
        self.assertTrue(ok)
        alpha = cutout.getchannel("A")
        self.assertLess(alpha.getextrema()[0], 10)
        # 产品内部黑色区域保持不透明。
        self.assertEqual(alpha.getextrema()[1], 255)

    def test_white_cap_on_white_background_survives(self):
        """回归：白底上的白色瓶盖（浅灰 225）不能被当背景抠掉。"""
        img = _synthetic_product()
        draw = ImageDraw.Draw(img)
        # 瓶身 + 白色瓶盖，瓶盖与白背景直接相邻、带深色描边。
        draw.rectangle([600, 180, 660, 350], fill=(160, 100, 40))
        draw.rectangle([612, 120, 648, 180], fill=(225, 225, 225), outline=(90, 90, 90))
        # 底部灰色投影应被清掉。
        draw.ellipse([80, 515, 720, 560], fill=(215, 215, 215))
        cutout, ok = product_images.cutout_product(img)
        self.assertTrue(ok)
        # cutout 已按 bbox 裁剪，瓶盖中心换算到裁剪坐标后应不透明。
        alpha = cutout.getchannel("A")
        # bbox 左上角约 (100,110)，瓶盖中心 (630,150) -> (530,40)
        self.assertGreater(alpha.getpixel((530, 40)), 200)

    def test_edge_decontamination_no_white_halo(self):
        """回归：黑色产品边缘不能残留白色光晕像素。"""
        img = Image.new("RGB", (800, 600), (255, 255, 255))
        ImageDraw.Draw(img).rectangle([100, 150, 700, 520], fill=(15, 15, 15))
        cutout, ok = product_images.cutout_product(img)
        self.assertTrue(ok)
        px = cutout.load()
        halo = 0
        for y in range(cutout.height):
            for x in range(cutout.width):
                r, g, b, a = px[x, y]
                if a > 30 and min(r, g, b) > 200:
                    halo += 1
        self.assertEqual(halo, 0)

    def test_dark_background_falls_back_to_card_mode(self):
        img = Image.new("RGB", (400, 300), (40, 35, 30))
        ImageDraw.Draw(img).rectangle([100, 80, 300, 220], fill=(200, 160, 80))
        _, ok = product_images.cutout_product(img)
        self.assertFalse(ok)


class RenderSetTest(unittest.TestCase):
    def _render(self, image, size=(1080, 1350)):
        return product_images.render_set(
            image,
            product_name="4-Tier Perfume Stand with Drawer",
            headline="Every Bottle, On Display",
            selling_points=[
                "Stepped tiers — see every bottle",
                "One tidy vanity corner",
                "Drawer for watches & jewelry",
            ],
            size=size,
        )

    def test_four_types_size_and_nonempty(self):
        images = self._render(_synthetic_product())
        self.assertEqual(
            list(images.keys()), ["main", "selling_points", "scene", "detail"]
        )
        for kind, image in images.items():
            self.assertEqual(image.size, (1080, 1350), kind)
            colors = image.convert("RGB").getcolors(maxcolors=1000000)
            self.assertGreater(len(colors or []), 50, kind)

    def test_size_options(self):
        for size in [(1080, 1080), (1080, 1920)]:
            images = self._render(_synthetic_product(), size=size)
            for image in images.values():
                self.assertEqual(image.size, size)

    def test_subset_types_and_chinese_headline(self):
        images = product_images.render_set(
            _synthetic_product(),
            product_name="四层香水置物架",
            headline="每一瓶都看得见",
            selling_points=["阶梯陈列", "抽屉收纳手表首饰"],
            types=["main", "detail"],
        )
        self.assertEqual(list(images.keys()), ["main", "detail"])

    @unittest.skipUnless(os.path.isfile(_PRODUCT_PHOTO), "真实产品图不在本机")
    def test_real_product_photo(self):
        images = self._render(Image.open(_PRODUCT_PHOTO))
        for kind, image in images.items():
            self.assertEqual(image.size, (1080, 1350), kind)


class TextFitTest(unittest.TestCase):
    def setUp(self):
        self.draw = ImageDraw.Draw(Image.new("RGB", (1080, 200)))

    def test_fit_font_size_shrinks_long_text(self):
        short = product_images.fit_font_size(
            self.draw, "Hi", "serif", 900, 84
        )
        long = product_images.fit_font_size(
            self.draw,
            "An extremely long headline that cannot fit at full size",
            "serif",
            900,
            84,
        )
        self.assertEqual(short, 84)
        self.assertLess(long, 84)
        self.assertGreaterEqual(long, 18)

    def test_wrap_text_respects_max_lines(self):
        lines = product_images.wrap_text(
            self.draw,
            "Stepped tiers keep every single perfume bottle visible at a glance",
            "sans",
            36,
            380,
            max_lines=2,
        )
        self.assertLessEqual(len(lines), 2)

    def test_wrap_chinese(self):
        lines = product_images.wrap_text(
            self.draw, "阶梯陈列每一瓶香水都看得见", "sans", 36, 300, max_lines=3
        )
        self.assertGreaterEqual(len(lines), 2)


if __name__ == "__main__":
    unittest.main()
