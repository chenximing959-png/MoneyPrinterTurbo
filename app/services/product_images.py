"""商品图套图：产品抠图原样合成 + 本地模板排版，免费生成电商套图。

对标 HookAI 类 AI 作图工具，但做三处优化：
1. 产品不重画：白/浅底照片抠图后原样合成进模板，卖什么样图里就什么样，
   避免 AI 重画改掉产品形状导致货不对版。
2. 卖点不编造：AI 挖卖点只写图上看得见的，禁止编材质/尺寸/承重/容量，
   且生成后填回文本框由用户确认修改，再出图。
3. 文字本地渲染：标题卖点全部 PIL 模板排版，英文拼写零错误，不靠 AI 生字。

BBA 内没有 AI 生图，场景图用本地高级感渐变+柔光形状背景合成，
不调用任何外部生图 API，整套图本地免费生成。
"""

from __future__ import annotations

import io
import json
import re
from collections import deque
from pathlib import Path

try:
    from loguru import logger
except ImportError:  # 本地无依赖环境跑测试时退化为标准 logging
    import logging

    logger = logging.getLogger(__name__)
from PIL import Image, ImageDraw, ImageFilter, ImageFont

IMAGE_TYPES = ("main", "selling_points", "scene", "detail")
TYPE_LABELS = {
    "main": "主图",
    "selling_points": "卖点图",
    "scene": "场景图",
    "detail": "细节图",
}
SIZE_OPTIONS = {
    "1080×1350（4:5，帖子/详情页）": (1080, 1350),
    "1080×1080（1:1，方形）": (1080, 1080),
    "1080×1920（9:16，竖屏）": (1080, 1920),
}

# 试样配色：浅米底 + 深棕字 + 金色细线；卖点图深底。
CREAM_TOP = (250, 246, 238)
CREAM_BOTTOM = (238, 228, 210)
INK = (43, 36, 30)
MUTED = (122, 108, 94)
GOLD = (176, 141, 87)
DARK_TOP = (32, 28, 25)
DARK_BOTTOM = (16, 14, 12)
CREAM_TEXT = (240, 232, 218)


class ProductImageError(Exception):
    """商品图生成失败，消息可直接展示给用户。"""


# ---------------------------------------------------------------- 字体

_REPO_ROOT = Path(__file__).resolve().parents[2]

_SERIF_NAMES = (
    "LiberationSerif-Regular.ttf",
    "DejaVuSerif.ttf",
    "NotoSerif-Regular.ttf",
    "NotoSerifCJK-Regular.ttc",
)
_SANS_NAMES = (
    "LiberationSans-Regular.ttf",
    "DejaVuSans.ttf",
    "NotoSans-Regular.ttf",
)
_CJK_NAMES = ("NotoSansCJK-Regular.ttc", "NotoSansCJK-Regular.otf")


def _font_candidates(names):
    """按优先级找字体文件：仓库 resource/fonts → 系统字体目录递归。

    Streamlit Cloud 上 packages.txt 装了 fonts-noto-cjk，系统目录有
    NotoSansCJK；英文衬线/无衬线不一定有，所以链尾兜底 CJK 字体
    （能渲染英文和中文，只是字形不是衬线）。本地开发机通常有
    Liberation/DejaVu，衬线标题效果对齐试样。
    """
    found = []
    search_roots = [_REPO_ROOT / "resource" / "fonts", Path("/usr/share/fonts")]
    for name in names:
        for root in search_roots:
            if not root.is_dir():
                continue
            direct = root / name
            if direct.is_file():
                found.append(direct)
                break
            hit = next(root.rglob(name), None)
            if hit is not None:
                found.append(hit)
                break
    return found


_FONT_CACHE: dict[str, Path | None] = {}


def _resolve_font(kind: str) -> Path | None:
    if kind in _FONT_CACHE:
        return _FONT_CACHE[kind]
    names = _SERIF_NAMES if kind == "serif" else _SANS_NAMES
    candidates = _font_candidates(names) or _font_candidates(_CJK_NAMES)
    path = candidates[0] if candidates else None
    _FONT_CACHE[kind] = path
    return path


def _font(kind: str, size: int) -> ImageFont.FreeTypeFont:
    path = _resolve_font(kind)
    if path is not None:
        try:
            return ImageFont.truetype(str(path), size)
        except Exception:
            pass
    # 最后兜底：PIL 内置字体（新版 Pillow 支持 size 参数）。
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _has_cjk(text: str) -> bool:
    return any("\u4e00" <= ch <= "\u9fff" for ch in text)


def _text_font(text: str, kind: str, size: int):
    """中文文本优先 CJK 字体，避免衬线英文字体缺字形出方框。"""
    if _has_cjk(text):
        cjk = _font_candidates(_CJK_NAMES)
        if cjk:
            try:
                return ImageFont.truetype(str(cjk[0]), size)
            except Exception:
                pass
    return _font(kind, size)


# ---------------------------------------------------------------- 文字排版


def _text_width(draw: ImageDraw.ImageDraw, text: str, font) -> float:
    return draw.textlength(text, font=font)


def fit_font_size(draw, text, kind, max_width, start_size, min_size=18):
    """在 max_width 内找能放下单行 text 的最大字号（不小于 min_size）。"""
    size = start_size
    while size > min_size:
        font = _text_font(text, kind, size)
        if _text_width(draw, text, font) <= max_width:
            return size
        size -= 4
    return min_size


def wrap_text(draw, text, kind, size, max_width, max_lines=3):
    """按词（中文按字）折行，超过 max_lines 截断加省略号。"""
    font = _text_font(text, kind, size)
    if _text_width(draw, text, font) <= max_width:
        return [text]
    tokens = re.findall(r"[\u4e00-\u9fff]|[^\s\u4e00-\u9fff]+|\s+", text)
    lines: list[str] = []
    current = ""
    for token in tokens:
        trial = current + token
        if _text_width(draw, trial.strip(), font) <= max_width or not current.strip():
            current = trial
        else:
            lines.append(current.strip())
            current = token.lstrip()
            if len(lines) >= max_lines:
                break
    if current.strip() and len(lines) < max_lines:
        lines.append(current.strip())
    if len(lines) >= max_lines:
        joined = " ".join(lines)
        if len(joined) < len(text.strip()):
            lines[-1] = lines[-1].rstrip(" .,") + "…"
    return lines[:max_lines] or [text]


def _draw_centered(draw, lines, kind, size, center_x, top, fill, line_gap=1.18):
    y = top
    for line in lines:
        font = _text_font(line, kind, size)
        width = _text_width(draw, line, font)
        draw.text((center_x - width / 2, y), line, font=font, fill=fill)
        y += int(size * line_gap)
    return y


def _draw_tracked_centered(draw, text, kind, size, center_x, top, fill, tracking=6):
    """字母间距拉开的居中一行（副标题/眉题用），超宽自动缩字号。"""
    while size > 16:
        font = _text_font(text, kind, size)
        width = sum(_text_width(draw, ch, font) + tracking for ch in text) - tracking
        if width <= center_x * 2 - 120:
            break
        size -= 2
    font = _text_font(text, kind, size)
    width = sum(_text_width(draw, ch, font) + tracking for ch in text) - tracking
    x = center_x - width / 2
    for ch in text:
        draw.text((x, top), ch, font=font, fill=fill)
        x += _text_width(draw, ch, font) + tracking
    return top + int(size * 1.25)


# ---------------------------------------------------------------- 抠图


def _is_light(pixel, threshold=238):
    return pixel[0] >= threshold and pixel[1] >= threshold and pixel[2] >= threshold


def _is_background(pixel):
    """近纯白低饱和才算背景。

    阈值必须收紧：白色瓶盖/白色标签通常在 190-245 灰阶，旧阈值
    min>=198 会把与背景相邻的白盖当背景一起 flood 掉（用户实测
    后排高瓶白盖消失、右侧白盖糊掉）。白底照片背景一般 >=250，
    min>=246 能干净分开。原图灰色投影走 _is_shadow_candidate
    连通域单独处理，不在这里一刀切。
    """
    return min(pixel) >= 246 and max(pixel) - min(pixel) <= 12


def _is_shadow_candidate(pixel):
    """浅灰低饱和：可能是原图投影，也可能是白色瓶盖/标签。

    两者像素值重叠，不能按值删，只能按连通域形状区分（见
    cutout_product）：投影贴图底边/大面积铺开，瓶盖是被产品
    包围的小块，不贴图边。
    """
    return min(pixel) >= 175 and max(pixel) - min(pixel) <= 22


def cutout_product(image: Image.Image) -> tuple[Image.Image, bool]:
    """白/浅底抠图，返回 (RGBA 图, 是否成功抠图)。

    从四边 flood fill 把与边缘连通的浅色背景变透明（产品内部的白色
    区域不连通边缘，不会被误删），再腐蚀一圈去白边、羽化边缘。
    背景不是浅色或抠掉的面积太小时返回 (原图 RGBA, False)，
    调用方改走整图圆角卡片模式。
    """
    img = image.convert("RGB")
    width, height = img.size
    # 大图先缩到 1600 内做 flood fill，速度和精度都够。
    scale = min(1.0, 1600 / max(width, height))
    work = img.resize((int(width * scale), int(height * scale))) if scale < 1 else img
    w, h = work.size
    pixels = work.load()

    # 边缘采样：四边浅色占比太低说明不是白底图，直接退化。
    edge = (
        [pixels[x, 0] for x in range(0, w, 8)]
        + [pixels[x, h - 1] for x in range(0, w, 8)]
        + [pixels[0, y] for y in range(0, h, 8)]
        + [pixels[w - 1, y] for y in range(0, h, 8)]
    )
    light_ratio = sum(1 for p in edge if _is_light(p, 225)) / max(len(edge), 1)
    if light_ratio < 0.55:
        return img.convert("RGBA"), False

    # 第一遍：从四边 flood 近纯白背景。
    transparent = bytearray(w * h)
    queue = deque()
    for x in range(w):
        queue.append((x, 0))
        queue.append((x, h - 1))
    for y in range(h):
        queue.append((0, y))
        queue.append((w - 1, y))
    removed = 0
    while queue:
        x, y = queue.popleft()
        idx = y * w + x
        if transparent[idx] or not _is_background(pixels[x, y]):
            continue
        transparent[idx] = 1
        removed += 1
        if x > 0:
            queue.append((x - 1, y))
        if x < w - 1:
            queue.append((x + 1, y))
        if y > 0:
            queue.append((x, y - 1))
        if y < h - 1:
            queue.append((x, y + 1))
    if removed < w * h * 0.08:
        return img.convert("RGBA"), False

    # 第二遍：浅灰候选连通域区分原图投影 vs 白色物体。
    # 投影贴图底边（或下半部贴侧边）且铺得开；白瓶盖/白标签是
    # 不贴图边的小块，保留。只处理与已抠背景相邻的候选域，
    # 产品内部浅色区域不相邻背景，天然保留（填洞效果）。
    seen = bytearray(w * h)
    for start_y in range(h):
        for start_x in range(w):
            start = start_y * w + start_x
            if (
                seen[start]
                or transparent[start]
                or not _is_shadow_candidate(pixels[start_x, start_y])
            ):
                continue
            component = []
            touches_background = False
            touches_bottom = False
            touches_side_low = False
            min_x = max_x = start_x
            min_y = max_y = start_y
            stack = [(start_x, start_y)]
            seen[start] = 1
            while stack:
                x, y = stack.pop()
                component.append(y * w + x)
                min_x = min(min_x, x)
                max_x = max(max_x, x)
                min_y = min(min_y, y)
                max_y = max(max_y, y)
                if y == h - 1:
                    touches_bottom = True
                if (x == 0 or x == w - 1) and y > h * 0.55:
                    touches_side_low = True
                for nx, ny in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)):
                    if not (0 <= nx < w and 0 <= ny < h):
                        continue
                    nidx = ny * w + nx
                    if transparent[nidx]:
                        touches_background = True
                    elif not seen[nidx] and _is_shadow_candidate(pixels[nx, ny]):
                        seen[nidx] = 1
                        stack.append((nx, ny))
            area_ratio = len(component) / (w * h)
            is_shadow = touches_background and (
                touches_bottom
                or touches_side_low
                # 底部四分之一与背景相邻的浅灰块是投影/缝隙透白，
                # 白盖白标签都在上部，不受影响
                or min_y > h * 0.75
                or area_ratio > 0.02
                # 宽而扁、位于下半部的浅灰带也是地面投影
                or (
                    max_y > h * 0.72
                    and (max_x - min_x) > (max_y - min_y) * 3
                    and area_ratio > 0.003
                )
            )
            if is_shadow:
                for idx in component:
                    transparent[idx] = 1

    # 去白边：与透明区相邻的极浅像素是背景抗锯齿残留，逐层剥掉。
    # 只剥 min>=228 的边缘层，白盖主体（190-240 且有厚度）保留，
    # 最多损失顶部 1-2px 高光，不会再整盖消失。
    for _ in range(4):
        peel = []
        for y in range(h):
            for x in range(w):
                idx = y * w + x
                if transparent[idx]:
                    continue
                pixel = pixels[x, y]
                if min(pixel) < 228 or max(pixel) - min(pixel) > 22:
                    continue
                if (
                    (x > 0 and transparent[idx - 1])
                    or (x < w - 1 and transparent[idx + 1])
                    or (y > 0 and transparent[idx - w])
                    or (y < h - 1 and transparent[idx + w])
                ):
                    peel.append(idx)
        if not peel:
            break
        for idx in peel:
            transparent[idx] = 1

    alpha = Image.new("L", (w, h), 255)
    alpha_pixels = alpha.load()
    for y in range(h):
        row = y * w
        for x in range(w):
            if transparent[row + x]:
                alpha_pixels[x, y] = 0
    if scale < 1:
        alpha = alpha.resize((width, height), Image.LANCZOS)
    result = _erode_and_decontaminate(img, alpha)
    bbox = result.getbbox()
    if bbox:
        result = result.crop(bbox)
    return result, True


def _erode_and_decontaminate(img: Image.Image, alpha: Image.Image) -> Image.Image:
    """alpha 腐蚀 2px + 边缘颜色去污染，消除白边光晕。

    白底照片边缘 1-3px 是产品色与白背景的抗锯齿混合色，直接合成
    到深色/场景背景上会显一圈白线。处理：先把 alpha 腐蚀 2px
    （MinFilter 5）切掉最外层混合像素，再轻羽化；然后把半透明
    边缘带以及紧邻透明区的像素 RGB 替换为最近的内部不透明像素
    颜色（多源 BFS 逐层向外扩散），这样边缘残留颜色是产品本色，
    不是白色。白瓶盖主体有厚度，腐蚀 2px 只损失最外圈，不消失。
    """
    alpha = alpha.filter(ImageFilter.MinFilter(5))
    alpha = alpha.filter(ImageFilter.GaussianBlur(0.7))
    width, height = img.size
    rgb = img.convert("RGB")
    src = rgb.load()
    a = alpha.load()
    # 内部种子：完全不透明且四邻也不透明的像素，颜色可信。
    # 待修复：alpha>0 但不满足种子条件的边缘带像素。
    known = bytearray(width * height)
    queue = deque()
    for y in range(height):
        row = y * width
        for x in range(width):
            if a[x, y] < 250:
                continue
            if (
                (x == 0 or a[x - 1, y] >= 250)
                and (x == width - 1 or a[x + 1, y] >= 250)
                and (y == 0 or a[x, y - 1] >= 250)
                and (y == height - 1 or a[x, y + 1] >= 250)
            ):
                known[row + x] = 1
                queue.append((x, y))
    out = rgb.copy()
    out_px = out.load()
    # BFS 从内部向边缘扩散：每个待修复像素取第一个到达它的种子色，
    # 等价于最近内部像素颜色；扩散只进入 alpha>0 的边缘带。
    while queue:
        x, y = queue.popleft()
        color = out_px[x, y]
        for nx, ny in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)):
            if not (0 <= nx < width and 0 <= ny < height):
                continue
            idx = ny * width + nx
            if known[idx] or a[nx, ny] == 0:
                continue
            known[idx] = 1
            out_px[nx, ny] = color
            queue.append((nx, ny))
    result = out.convert("RGBA")
    result.putalpha(alpha)
    return result


# ---------------------------------------------------------------- 合成工具


def _gradient(size, top, bottom):
    width, height = size
    base = Image.new("RGB", (1, height))
    for y in range(height):
        ratio = y / max(height - 1, 1)
        base.putpixel(
            (0, y),
            tuple(int(top[i] + (bottom[i] - top[i]) * ratio) for i in range(3)),
        )
    return base.resize((width, height))


def _paste_with_shadow(canvas, product, center_x, bottom_y, target_w, shadow_alpha=90):
    ratio = target_w / product.width
    resized = product.resize(
        (target_w, max(1, int(product.height * ratio))), Image.LANCZOS
    )
    x = int(center_x - target_w / 2)
    y = int(bottom_y - resized.height)
    shadow = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    shadow_draw = ImageDraw.Draw(shadow)
    shadow_w = int(target_w * 0.82)
    shadow_draw.ellipse(
        [
            center_x - shadow_w / 2,
            bottom_y - 26,
            center_x + shadow_w / 2,
            bottom_y + 30,
        ],
        fill=(60, 45, 30, shadow_alpha),
    )
    shadow = shadow.filter(ImageFilter.GaussianBlur(28))
    canvas.alpha_composite(shadow)
    canvas.alpha_composite(resized, (x, y))
    return x, y, resized.width, resized.height


def _rounded_card(image, size, radius=36):
    card = image.convert("RGB").resize(size, Image.LANCZOS)
    mask = Image.new("L", size, 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, size[0], size[1]], radius, fill=255)
    result = Image.new("RGBA", size, (0, 0, 0, 0))
    result.paste(card, (0, 0), mask)
    return result


def _gold_rule(draw, center_x, y, width=110):
    draw.line(
        [center_x - width / 2, y, center_x + width / 2, y], fill=GOLD, width=3
    )


def _fit_product_box(product, max_w, max_h):
    ratio = min(max_w / product.width, max_h / product.height)
    return int(product.width * ratio), int(product.height * ratio)


# ---------------------------------------------------------------- 四种模板


def _render_main(cutout, is_cutout, original, headline, product_name, size):
    width, height = size
    canvas = _gradient(size, CREAM_TOP, CREAM_BOTTOM).convert("RGBA")
    draw = ImageDraw.Draw(canvas)
    margin = 72
    title_size = fit_font_size(
        draw, headline.upper(), "serif", width - margin * 2, 84
    )
    lines = wrap_text(
        draw, headline.upper(), "serif", title_size, width - margin * 2, max_lines=2
    )
    y = _draw_centered(draw, lines, "serif", title_size, width / 2, 96, INK)
    _gold_rule(draw, width / 2, y + 18)
    if product_name:
        _draw_tracked_centered(
            draw, product_name.upper(), "sans", 30, width / 2, y + 44, MUTED
        )
    top_area = y + 130
    if is_cutout:
        target_w, target_h = _fit_product_box(
            cutout, width - margin, height - top_area - 90
        )
        _paste_with_shadow(canvas, cutout, width / 2, height - 90, target_w)
    else:
        card_w = width - margin * 2
        card_h = int(card_w * original.height / original.width)
        card_h = min(card_h, height - top_area - 90)
        card = _rounded_card(original, (card_w, card_h))
        canvas.alpha_composite(card, (margin, top_area))
    return canvas.convert("RGB")


def _render_selling_points(cutout, is_cutout, original, points, product_name, size):
    width, height = size
    canvas = _gradient(size, DARK_TOP, DARK_BOTTOM).convert("RGBA")
    draw = ImageDraw.Draw(canvas)
    margin = 64
    _draw_tracked_centered(
        draw, "WHY YOU WILL LOVE IT", "sans", 34, width / 2, 78, CREAM_TEXT
    )
    _gold_rule(draw, width / 2, 140)
    product_top = int(height * 0.30)
    product_bottom = int(height * 0.78)
    if is_cutout:
        target_w, target_h = _fit_product_box(
            cutout, int(width * 0.86), product_bottom - product_top
        )
        box = _paste_with_shadow(
            canvas, cutout, width / 2, product_bottom, target_w, shadow_alpha=60
        )
    else:
        card_w = int(width * 0.86)
        card_h = min(
            int(card_w * original.height / original.width),
            product_bottom - product_top,
        )
        card = _rounded_card(original, (card_w, card_h))
        x = (width - card_w) // 2
        canvas.alpha_composite(card, (x, product_top))
        box = (x, product_top, card_w, card_h)
    draw = ImageDraw.Draw(canvas)
    # 卖点标签：左上、右上、左下，金色细线+圆点指向产品。
    anchors = [
        (box[0] + box[2] * 0.16, box[1] + box[3] * 0.42),
        (box[0] + box[2] * 0.84, box[1] + box[3] * 0.62),
        (box[0] + box[2] * 0.30, box[1] + box[3] * 0.92),
    ]
    label_slots = [
        (margin, int(height * 0.155), "left"),
        (width - margin, int(height * 0.155), "right"),
        (margin, int(height * 0.815), "left"),
    ]
    for point, (ax, ay), (lx, ly, align) in zip(points[:3], anchors, label_slots):
        label_w = int(width * 0.38)
        lines = wrap_text(draw, point, "sans", 36, label_w, max_lines=2)
        font = _text_font(point, "sans", 36)
        text_h = len(lines) * 44
        line_start_x = lx if align == "left" else lx - label_w
        for i, line in enumerate(lines):
            line_w = _text_width(draw, line, font)
            tx = lx if align == "left" else lx - line_w
            draw.text((tx, ly + i * 44), line, font=font, fill=(255, 255, 255))
        # 引线从标签下方/上方连到锚点。
        start_y = ly + text_h + 8 if ly < ay else ly - 12
        start_x = line_start_x + (30 if align == "left" else label_w - 30)
        draw.line([start_x, start_y, ax, ay], fill=GOLD, width=2)
        draw.ellipse([ax - 6, ay - 6, ax + 6, ay + 6], fill=GOLD)
    if product_name:
        name_size = fit_font_size(draw, product_name, "serif", width - margin * 2, 40)
        _draw_centered(
            draw, [product_name], "serif", name_size, width / 2, height - 96, CREAM_TEXT
        )
    return canvas.convert("RGB")


def _render_scene(cutout, is_cutout, original, headline, product_name, size):
    width, height = size
    # 本地高级感背景：暖米渐变 + 大柔光圆 + 台面横带，无 AI 生图。
    canvas = _gradient(size, (246, 238, 226), (222, 205, 182)).convert("RGBA")
    glow = Image.new("RGBA", size, (0, 0, 0, 0))
    glow_draw = ImageDraw.Draw(glow)
    glow_draw.ellipse(
        [width * 0.18, -height * 0.22, width * 0.95, height * 0.34],
        fill=(255, 250, 238, 170),
    )
    glow_draw.ellipse(
        [-width * 0.25, height * 0.30, width * 0.30, height * 0.72],
        fill=(236, 218, 192, 120),
    )
    canvas.alpha_composite(glow.filter(ImageFilter.GaussianBlur(90)))
    table_y = int(height * 0.80)
    table = Image.new("RGBA", size, (0, 0, 0, 0))
    ImageDraw.Draw(table).rectangle(
        [0, table_y, width, height], fill=(233, 220, 200, 255)
    )
    ImageDraw.Draw(table).line(
        [0, table_y, width, table_y], fill=(205, 186, 158, 255), width=3
    )
    canvas.alpha_composite(table)
    draw = ImageDraw.Draw(canvas)
    margin = 72
    title_size = fit_font_size(draw, headline, "serif", width - margin * 2, 76)
    lines = wrap_text(draw, headline, "serif", title_size, width - margin * 2, 2)
    y = _draw_centered(draw, lines, "serif", title_size, width / 2, 92, INK)
    _gold_rule(draw, width / 2, y + 16)
    if product_name:
        _draw_tracked_centered(
            draw, product_name.upper(), "sans", 28, width / 2, y + 40, MUTED
        )
    if is_cutout:
        target_w, _ = _fit_product_box(
            cutout, int(width * 0.92), int(height * 0.52)
        )
        _paste_with_shadow(canvas, cutout, width / 2, table_y + 56, target_w)
    else:
        card_w = width - margin * 2
        card_h = min(int(card_w * original.height / original.width), int(height * 0.5))
        card = _rounded_card(original, (card_w, card_h))
        canvas.alpha_composite(card, (margin, table_y + 40 - card_h))
    return canvas.convert("RGB")


def _render_detail(original, points, size):
    width, height = size
    canvas = _gradient(size, CREAM_TOP, CREAM_BOTTOM).convert("RGBA")
    draw = ImageDraw.Draw(canvas)
    margin = 64
    title = "Hidden Storage"
    title_size = fit_font_size(draw, title, "serif", width - margin * 2, 84)
    y = _draw_centered(draw, [title], "serif", title_size, width / 2, 110, INK)
    _gold_rule(draw, width / 2, y + 18)
    subtitle = points[2] if len(points) > 2 else "Details worth a closer look"
    sub_size = fit_font_size(draw, subtitle, "sans", width - margin * 2, 36)
    _draw_centered(draw, [subtitle], "sans", sub_size, width / 2, y + 44, MUTED)
    # 裁切产品图下半部放大做圆角卡片。
    crop = original.crop(
        (0, int(original.height * 0.42), original.width, original.height)
    )
    card_w = width - margin
    card_h = int(card_w * crop.height / crop.width)
    card_h = min(card_h, int(height * 0.42))
    card = _rounded_card(crop, (card_w, card_h))
    card_y = int(height * 0.34)
    shadow = Image.new("RGBA", size, (0, 0, 0, 0))
    ImageDraw.Draw(shadow).rounded_rectangle(
        [margin // 2, card_y + 18, margin // 2 + card_w, card_y + card_h + 18],
        36,
        fill=(80, 64, 44, 70),
    )
    canvas.alpha_composite(shadow.filter(ImageFilter.GaussianBlur(24)))
    canvas.alpha_composite(card, (margin // 2, card_y))
    draw = ImageDraw.Draw(canvas)
    caption = "A closer look at the details"
    cap_size = fit_font_size(draw, caption, "serif", width - margin * 2, 42)
    _draw_centered(
        draw, [caption], "serif", cap_size, width / 2, card_y + card_h + 64, INK
    )
    # 底部描边标签：取卖点前三条的短词组，没有就用通用词。
    tags = []
    for point in points[:3]:
        short = re.split(r"[—\-–,]", point)[0].strip()
        if 0 < len(short) <= 22:
            tags.append(short)
    if not tags:
        tags = ["Quality", "Design", "Everyday use"]
    tag_y = card_y + card_h + 150
    if tag_y < height - 110:
        font = _font("sans", 30)
        widths = [int(_text_width(draw, tag, font)) + 56 for tag in tags]
        total = sum(widths) + 24 * (len(tags) - 1)
        if total <= width - margin:
            x = (width - total) / 2
            for tag, tag_w in zip(tags, widths):
                draw.rounded_rectangle(
                    [x, tag_y, x + tag_w, tag_y + 64], 32, outline=GOLD, width=2
                )
                tag_text_w = _text_width(draw, tag, font)
                draw.text(
                    (x + (tag_w - tag_text_w) / 2, tag_y + 14),
                    tag,
                    font=font,
                    fill=INK,
                )
                x += tag_w + 24
    return canvas.convert("RGB")


def render_set(
    product_image,
    product_name: str = "",
    headline: str = "Every Bottle, On Display",
    selling_points: list[str] | None = None,
    types: list[str] | None = None,
    size: tuple[int, int] = (1080, 1350),
) -> dict[str, Image.Image]:
    """生成一套商品图，返回 {类型: PIL.Image}，顺序按 IMAGE_TYPES。"""
    if isinstance(product_image, (str, Path)):
        original = Image.open(product_image).convert("RGB")
    elif isinstance(product_image, (bytes, bytearray)):
        original = Image.open(io.BytesIO(bytes(product_image))).convert("RGB")
    else:
        original = product_image.convert("RGB")
    points = [p.strip() for p in (selling_points or []) if p and p.strip()]
    if not points:
        points = [
            "Thoughtful design",
            "Keeps everything tidy",
            "Made for everyday use",
        ]
    wanted = [t for t in IMAGE_TYPES if t in (types or IMAGE_TYPES)]
    if not wanted:
        raise ProductImageError("至少选择一种图片类型")
    cutout, is_cutout = cutout_product(original)
    if not is_cutout:
        logger.info("product image background is not light; using card mode")
    headline = (headline or "Every Bottle, On Display").strip()
    product_name = (product_name or "").strip()
    renderers = {
        "main": lambda: _render_main(
            cutout, is_cutout, original, headline, product_name, size
        ),
        "selling_points": lambda: _render_selling_points(
            cutout, is_cutout, original, points, product_name, size
        ),
        "scene": lambda: _render_scene(
            cutout, is_cutout, original, headline, product_name, size
        ),
        "detail": lambda: _render_detail(original, points, size),
    }
    return {kind: renderers[kind]() for kind in wanted}


# ---------------------------------------------------------------- AI 挖卖点

_SELLING_POINTS_PROMPT = """Look at this product photo and write 3 to 5 short English selling points for an e-commerce listing image.

Hard rules:
- Only describe what is clearly visible in the photo (shape, tiers, drawer, color, how items are arranged).
- NEVER invent material, dimensions, weight capacity, item capacity/count, durability, brand, or any spec you cannot see.
- Each selling point: max 7 words, benefit-focused, no exclamation marks, no superlatives like "best" or "perfect".
- The product name given by the seller is: {product_name}

Reply with ONLY a JSON array of strings, e.g. ["Stepped tiers — see every bottle", "Drawer for watches & jewelry"].
"""


def suggest_selling_points(image_bytes: bytes, product_name: str = "", app_config=None):
    """用现有 Gemini 配置看图挖卖点，返回 list[str]。

    复用 viral_remake 的 Gemini 配置解析（Key/模型从设置读，绝不硬编码）。
    无 Key、非 Gemini、调用失败都抛 ProductImageError 中文提示，不崩页面。
    """
    from app.services.viral_remake import ViralRemakeError, _gemini_client_config

    try:
        api_key, model_name = _gemini_client_config(app_config)
    except ViralRemakeError as exc:
        raise ProductImageError(str(exc)) from exc
    try:
        from google import genai
        from google.genai import types
    except ImportError as exc:
        raise ProductImageError(
            "AI 挖卖点依赖缺失（google-genai），请联系管理员"
        ) from exc
    try:
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except Exception as exc:
        raise ProductImageError("产品图无法读取，请换一张图片重试") from exc
    prompt = _SELLING_POINTS_PROMPT.format(
        product_name=product_name.strip() or "(not given)"
    )
    try:
        with genai.Client(api_key=api_key) as client:
            response = client.models.generate_content(
                model=model_name,
                contents=[prompt, image],
                config=types.GenerateContentConfig(
                    temperature=0.3,
                    max_output_tokens=1024,
                    response_mime_type="application/json",
                ),
            )
        raw_text = (response.text or "").strip()
    except Exception as exc:
        logger.warning(f"gemini selling points failed: {exc}")
        raise ProductImageError(f"AI 挖卖点失败：{exc}，请稍后重试") from exc
    try:
        parsed = json.loads(raw_text)
    except json.JSONDecodeError:
        match = re.search(r"\[.*\]", raw_text, re.DOTALL)
        if not match:
            raise ProductImageError("AI 返回的卖点格式无法解析，请重试")
        try:
            parsed = json.loads(match.group(0))
        except json.JSONDecodeError as exc:
            raise ProductImageError("AI 返回的卖点格式无法解析，请重试") from exc
    points = [
        str(item).strip() for item in parsed if isinstance(item, str) and item.strip()
    ]
    if not points:
        raise ProductImageError("AI 没有挖到卖点，请手动填写")
    return points[:5]
