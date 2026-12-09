"""爆款视频复刻：分析 TikTok 爆款的思路与结构，用自己的产品复刻同款。

流程（全部免费，复用已配好的服务）：
1. 粘贴 TikTok 链接 -> oEmbed 拿标题/作者/描述，再用 yt-dlp 下载原视频；
   TikTok CDN 拦直连时走 tikwm 免费接口兜底；都失败才报错并提示改用
   “直接上传视频文件”。
2. 分析 -> ffmpeg 每 2 秒抽一帧（最多 10 帧，480p），音频用 faster-whisper
   tiny 模型转录，再把关键帧 + 转录文本发给已配置的 Gemini 做视觉分析，
   输出结构化 JSON：钩子、结构、分镜、节奏、字幕风格、音乐氛围、结尾号召、
   爆款点，再加一张素材诊断评分卡（5 个维度逐项打分 0-10 + 理由 + 修改建议）。
3. 复刻 -> 按分析出的结构/镜数/时长，用现有 llm.generate_script 生成新文案，
   注入用户产品信息和附加提示词，输出可直接进现有生成流水线的 video_script。
4. 批量钩子 -> 把分析拆成钩子段（前 3 秒）+ 演示段（产品怎么用），演示文案
   只写一次，钩子按 5 种句式各写一条，每条钩子配同一段演示，输出 5 份完整口播。
5. 角色卡 -> 从关键帧用 Gemini 视觉提人物特征，输出一份角色 JSON（年龄段、
   穿着、场景、机位、光线等），五官换成一个新的人；角色图只用用户上传的
   定妆照，不调用任何付费生图模型。
6. 复盘 -> 用户粘贴各条视频的播放/点赞/评论/分享数据，Gemini 文本分析给
   出起量共性、拉胯共性和下一批 5 条钩子；不拉取任何平台数据。
   可选列花费/转化数/ROI/获客成本：贴多少算多少，缺失不报错；分析输出
   分层给结论：素材层、预算层、下一轮优化建议（保留/停掉/加预算）。
7. 竞品批量对比 -> 一次粘贴多条竞品 TikTok 链接逐条分析（失败一条不中断
   其余），或直接粘贴竞品广告文案文本，Gemini 文本汇总成竞品对比表
   （钩子句式、主打卖点、素材形式、转化引导）+ 共性结论（大家都在用的
   钩子类型、都没讲的卖点空缺）。不登录、不爬取 Meta Ads Library、不接
   任何广告库 API。

只复刻思路和结构：不照搬原片画面、音乐和口播原文；分析用的原视频和关键帧
只放在临时目录，分析完即删，不进入生成素材。

内存注意（Streamlit 免费档 1GB）：视频限 720p 下载、帧数上限 10、转录只用
tiny 模型、临时文件及时清理；所有失败都返回中文可读错误。
"""

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import requests
from loguru import logger

from app.config import config
from app.models.llm_provider import get_llm_provider
from app.services import llm

# Streamlit 免费档 1GB 内存：只抽少量小图，转录只用 tiny 模型。
MAX_ANALYSIS_FRAMES = 10
FRAME_INTERVAL_SECONDS = 2
FRAME_WIDTH = 480
MAX_DOWNLOAD_BYTES = 100 * 1024 * 1024
WHISPER_MODEL = "tiny"
ANALYSIS_TIMEOUT_SECONDS = 180

_TIKTOK_URL_RE = re.compile(
    r"^https?://(?:www\.|m\.)?(?:tiktok\.com|vt\.tiktok\.com|vm\.tiktok\.com)/",
    re.IGNORECASE,
)
_TIKTOK_VIDEO_ID_RE = re.compile(r"/video/(\d+)")


class ViralRemakeError(Exception):
    """爆款复刻失败：消息直接展示给用户，保持中文可读。"""


def is_tiktok_url(url: str) -> bool:
    """判断是否为 TikTok 链接（含 vm/vt 短链）。"""
    return bool(url and _TIKTOK_URL_RE.match(url.strip()))


def normalize_tiktok_url(url: str) -> str:
    """校验并返回去掉首尾空白的 TikTok 链接；不是则抛中文错误。"""
    cleaned = (url or "").strip()
    if not cleaned:
        raise ViralRemakeError("请先粘贴一条 TikTok 视频链接")
    if not is_tiktok_url(cleaned):
        raise ViralRemakeError("链接不是 TikTok 视频地址，请检查后重新粘贴")
    return cleaned


def fetch_tiktok_metadata(url: str, timeout: int = 15) -> dict:
    """调 TikTok oEmbed 拿标题/作者/描述（无需登录、无 Key）。

    oEmbed 拿不到视频文件和完整文案，只作分析的辅助信息；失败不致命，
    返回空元数据并记日志，下载和分析仍可继续。
    """
    normalized = normalize_tiktok_url(url)
    try:
        resp = requests.get(
            "https://www.tiktok.com/oembed",
            params={"url": normalized},
            timeout=timeout,
            headers={"User-Agent": "Mozilla/5.0"},
        )
        resp.raise_for_status()
        data = resp.json()
    except Exception as exc:
        logger.warning(f"tiktok oembed failed: url={normalized}, error={exc}")
        data = {}
    # TikTok oEmbed 经常不返回标题/作者：作者改从链接里的 @handle 补，标题留空，
    # 分析不依赖这两项，只作展示用。
    handle = ""
    handle_match = re.search(r"tiktok\.com/@([^/]+)/", normalized)
    if handle_match:
        handle = "@" + handle_match.group(1)
    return {
        "url": normalized,
        "title": str(data.get("title") or ""),
        "author_name": str(data.get("author_name") or "") or handle,
        "author_url": str(data.get("author_url") or ""),
        "thumbnail_url": str(data.get("thumbnail_url") or ""),
    }


def _run_command(cmd: list[str], timeout: int) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


def _download_via_tikwm(url: str, workdir: str | Path) -> Path | None:
    """tikwm 免费接口兜底：yt-dlp 直连 TikTok CDN 被拦（403）时用它拿无水印视频。

    tikwm 是公开免费接口，无需登录、无 Key。返回下载到的 mp4 路径，
    失败返回 None（不抛错，调用方继续走原来的上传兜底提示）。
    """
    workdir = Path(workdir)
    try:
        resp = requests.get(
            "https://www.tikwm.com/api/",
            params={"url": url},
            timeout=30,
            headers={"User-Agent": "Mozilla/5.0"},
        )
        resp.raise_for_status()
        data = resp.json().get("data") or {}
        play_url = str(data.get("play") or "")
        if not play_url:
            logger.warning(f"tikwm returned no play url: url={url}")
            return None
        video_resp = requests.get(
            play_url,
            timeout=120,
            stream=True,
            headers={
                "User-Agent": "Mozilla/5.0",
                "Referer": "https://www.tiktok.com/",
            },
        )
        video_resp.raise_for_status()
        target = workdir / "reference.mp4"
        total = 0
        with open(target, "wb") as out:
            for chunk in video_resp.iter_content(chunk_size=1 << 20):
                if not chunk:
                    continue
                total += len(chunk)
                if total > MAX_DOWNLOAD_BYTES:
                    raise ValueError("video too large")
                out.write(chunk)
        if total == 0 or not target.exists():
            return None
        logger.info(f"tikwm fallback download ok: url={url}, bytes={total}")
        return target
    except Exception as exc:
        logger.warning(f"tikwm fallback download failed: url={url}, error={exc}")
        return None


def download_tiktok_video(url: str, workdir: str | Path) -> Path:
    """用 yt-dlp 下载公开 TikTok 视频（无登录），限 720p / 100MB。

    返回下载到的 mp4 路径。TikTok 常拦下载：失败时抛中文错误，调用方
    提示用户改用“直接上传视频文件”兜底，不要把底层报错原样丢给用户之外的
    信息藏起来——错误原文记日志，消息里给一句话原因。
    """
    normalized = normalize_tiktok_url(url)
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    try:
        import yt_dlp  # noqa: F401  # 仅检查依赖是否安装
    except ImportError as exc:
        raise ViralRemakeError(
            "未安装 yt-dlp，无法下载 TikTok 视频，请先上传视频文件"
        ) from exc

    output_template = str(workdir / "reference.%(ext)s")
    # 优先用 yt-dlp 可执行文件；云端 PATH 未必包含它，退回 python -m yt_dlp，
    # 只要包已安装就一定能跑。
    yt_dlp_cmd = (
        ["yt-dlp"]
        if shutil.which("yt-dlp")
        else [sys.executable, "-m", "yt_dlp"]
    )
    cmd = [
        *yt_dlp_cmd,
        "--no-playlist",
        "--no-warnings",
        "--max-filesize",
        str(MAX_DOWNLOAD_BYTES),
        "-f",
        "best[height<=720][ext=mp4]/best[height<=720]/best",
        "--merge-output-format",
        "mp4",
        "-o",
        output_template,
        normalized,
    ]
    try:
        result = _run_command(cmd, timeout=ANALYSIS_TIMEOUT_SECONDS)
    except FileNotFoundError as exc:
        raise ViralRemakeError(
            "未找到 yt-dlp 可执行文件，请先上传视频文件"
        ) from exc
    except subprocess.TimeoutExpired as exc:
        raise ViralRemakeError("下载 TikTok 视频超时，请重试或直接上传视频文件") from exc
    downloaded = sorted(workdir.glob("reference.*"))
    if result.returncode != 0 or not downloaded:
        detail = (result.stderr or result.stdout or "").strip().splitlines()
        last_line = detail[-1][:200] if detail else ""
        logger.warning(
            f"yt-dlp download failed: url={normalized}, "
            f"returncode={result.returncode}, error={last_line}"
        )
        # TikTok CDN 常拦直连（403）：先走 tikwm 免费接口兜底，仍失败才提示上传。
        fallback = _download_via_tikwm(normalized, workdir)
        if fallback is not None and fallback.exists():
            return fallback
        hint = "TikTok 拒绝了下载"
        lowered = (result.stderr or "").lower()
        if "login" in lowered or "sign in" in lowered:
            hint = "该视频需要登录才能下载"
        elif "private" in lowered or "unavailable" in lowered:
            hint = "该视频不可用或为私密视频"
        raise ViralRemakeError(
            f"{hint}，请改用“直接上传视频文件”：把原视频保存到手机后上传。报错：{last_line}"
            if last_line
            else f"{hint}，请改用“直接上传视频文件”：把原视频保存到手机后上传。"
        )
    video_path = downloaded[0]
    if video_path.suffix.lower() != ".mp4":
        # 统一转成 mp4，方便后续抽帧/转录走同一条路。
        converted = workdir / "reference.mp4"
        conv = _run_command(
            ["ffmpeg", "-y", "-i", str(video_path), "-c", "copy", str(converted)],
            timeout=120,
        )
        if conv.returncode == 0 and converted.exists():
            video_path.unlink(missing_ok=True)
            video_path = converted
    return video_path


def probe_duration(video_path: str | Path) -> float:
    """ffprobe 读视频时长（秒）；失败返回 0，不中断分析。"""
    try:
        result = _run_command(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(video_path),
            ],
            timeout=30,
        )
        return float((result.stdout or "0").strip() or 0)
    except Exception as exc:
        logger.warning(f"probe duration failed: {video_path}, error={exc}")
        return 0.0


def extract_frames(
    video_path: str | Path,
    workdir: str | Path,
    interval: int = FRAME_INTERVAL_SECONDS,
    max_frames: int = MAX_ANALYSIS_FRAMES,
) -> list[dict]:
    """ffmpeg 每 interval 秒抽一帧，缩到 480p 宽，最多 max_frames 帧。

    返回 [{"timestamp": 秒, "path": 帧图片路径}]，按时间排序。
    抽帧失败抛中文错误。
    """
    workdir = Path(workdir)
    frames_dir = workdir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    duration = probe_duration(video_path)
    # 先按间隔算帧数，再按上限收紧，避免长视频抽出几十帧吃爆内存。
    count = int(duration // interval) + 1 if duration > 0 else max_frames
    count = max(1, min(count, max_frames))
    result = _run_command(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(video_path),
            "-vf",
            f"fps=1/{interval},scale={FRAME_WIDTH}:-2",
            "-frames:v",
            str(count),
            "-q:v",
            "4",
            str(frames_dir / "frame_%02d.jpg"),
        ],
        timeout=120,
    )
    frames = []
    for frame_path in sorted(frames_dir.glob("frame_*.jpg")):
        match = re.search(r"frame_(\d+)\.jpg$", frame_path.name)
        index = int(match.group(1)) if match else len(frames) + 1
        frames.append(
            {"timestamp": round((index - 1) * interval, 1), "path": str(frame_path)}
        )
    if result.returncode != 0 or not frames:
        logger.warning(
            f"extract frames failed: {video_path}, "
            f"returncode={result.returncode}, error={(result.stderr or '')[-300:]}"
        )
        raise ViralRemakeError("抽帧失败，视频文件可能已损坏，请换一个视频重试")
    return frames


def transcribe_audio(video_path: str | Path, workdir: str | Path) -> str:
    """faster-whisper tiny 模型转录音频（CPU int8，省内存）。

    返回带时间戳的文本行；无音频/转录失败返回空串，不中断分析。
    """
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        logger.warning(f"faster_whisper not available: {exc}")
        return ""
    try:
        model = WhisperModel(WHISPER_MODEL, device="cpu", compute_type="int8")
        segments, _info = model.transcribe(str(video_path), beam_size=1)
        lines = []
        for seg in segments:
            text = (seg.text or "").strip()
            if text:
                lines.append(f"[{seg.start:.1f}s-{seg.end:.1f}s] {text}")
        return "\n".join(lines)
    except Exception as exc:
        logger.warning(f"transcribe failed: {video_path}, error={exc}")
        return ""


def _gemini_client_config(app_config=None) -> tuple[str, str]:
    """复用现有 Gemini 配置：Key 和模型都从 config/app 里读，绝不硬编码。

    模型解析走 llm_provider 注册表，和 llm._generate_response 同一套规则：
    用户在设置里填的模型（如 gemini-3.5-flash-lite）优先，未填则走默认模型。
    当前大模型不是 Gemini 时抛中文错误，提示去设置里切换。
    """
    runtime_config = app_config if app_config is not None else config.app
    provider_id = str(runtime_config.get("llm_provider", "") or "").lower()
    if provider_id != "gemini":
        raise ViralRemakeError(
            "当前大模型不是 Gemini，请先在设置 → 大模型设置里把提供方切到 Gemini"
        )
    provider = get_llm_provider("gemini")
    if provider is None:
        raise ViralRemakeError("未找到 Gemini 提供方配置，请检查大模型设置")
    api_key = str(runtime_config.get(provider.config_key("api_key"), "") or "")
    if not api_key:
        raise ViralRemakeError("未配置 Gemini API Key，请先在设置里填写 Gemini Key")
    configured_model = str(runtime_config.get(provider.config_key("model_name"), "") or "")
    model_name = provider.resolve_model_name(configured_model)
    if not model_name:
        raise ViralRemakeError("未配置 Gemini 模型，请先在设置里选择模型")
    return api_key, model_name


_ANALYSIS_SYSTEM_PROMPT = """你是一位短视频爆款拆解专家。只分析这条视频的创作思路和结构，
不要照搬它的原文案、画面和音乐。输出必须是合法 JSON，不要加 markdown 代码围栏，
不要输出 JSON 之外的文字。JSON 结构如下：
{
  "hook": "前3秒钩子（一句话：它用什么抓住人）",
  "structure": "整体结构（一句话，如：痛点开场→3个对比→反转→号召）",
  "shots": [
    {"start": 0.0, "end": 3.0, "visual": "画面讲了什么（不要复述原字幕）",
     "narration_role": "这段口播起什么作用，如：抛痛点",
     "on_screen_text": "字幕/花字风格，如：大号黄色关键词"}
  ],
  "pace": "节奏（一句话：每镜几秒、快慢变化）",
  "subtitle_style": "字幕风格（一句话）",
  "music_mood": "音乐氛围（一句话）",
  "cta": "结尾号召（一句话：它怎么引导点赞/关注/购买）",
  "viral_points": ["爆款点1", "爆款点2", "爆款点3"],
  "score_card": {
    "dimensions": [
      {"key": "hook", "name": "前3秒钩子抓不抓人", "score": 8,
       "reason": "一句话理由", "suggestion": "一条具体修改建议"},
      {"key": "selling_point", "name": "产品卖点突不突出", "score": 7,
       "reason": "一句话理由", "suggestion": "一条具体修改建议"},
      {"key": "human_feel", "name": "有没有真人感", "score": 9,
       "reason": "一句话理由", "suggestion": "一条具体修改建议"},
      {"key": "cta", "name": "转化引导清不清晰", "score": 6,
       "reason": "一句话理由", "suggestion": "一条具体修改建议"},
      {"key": "pace_subtitle", "name": "节奏与字幕", "score": 8,
       "reason": "一句话理由", "suggestion": "一条具体修改建议"}
    ],
    "total": 38,
    "summary": "一句话总评"
  },
  "hook_segment": {
    "original_line": "钩子段原话大意（一句话，不要照搬原文）",
    "formula": "钩子句式，如：断言式/点名人群/反常识/数字结果/身份自述",
    "visual": "钩子段画面（一句话：人物、场景、机位）",
    "duration_seconds": 3
  },
  "demo_segment": {
    "steps": ["演示步骤1：展示产品怎么用", "演示步骤2"],
    "duration_seconds": 15,
    "visual_style": "演示段画面风格（一句话：录屏/实拍/特写等）"
  }
}
分镜按时间顺序，覆盖整条视频，镜数 4-10 条。钩子段就是视频前 3 秒左右；
演示段是钩子之后、展示产品怎么用的部分。"""


def analyze_with_gemini(
    frames: list[dict],
    transcript: str,
    metadata: dict | None = None,
    app_config=None,
) -> dict:
    """把关键帧 + 转录文本发给 Gemini 做视觉分析，返回结构化分析 dict。"""
    api_key, model_name = _gemini_client_config(app_config)
    if not frames:
        raise ViralRemakeError("没有可分析的画面帧，请换一个视频重试")
    try:
        from google import genai
        from google.genai import types
        from PIL import Image
    except ImportError as exc:
        raise ViralRemakeError("视觉分析依赖缺失（google-genai/Pillow），请联系管理员") from exc

    meta = metadata or {}
    user_text = (
        f"视频标题：{meta.get('title', '')}\n"
        f"作者：{meta.get('author_name', '')}\n"
        f"视频总时长约 {meta.get('duration', 0):.0f} 秒\n"
        f"口播转录（带时间戳，仅供理解结构，不要照搬原文）：\n{transcript or '（无口播或转录为空）'}\n"
        f"下面是每 {FRAME_INTERVAL_SECONDS} 秒抽的关键帧，按时间顺序：\n"
    )
    contents: list[Any] = [user_text]
    for frame in frames:
        contents.append(f"第 {frame['timestamp']} 秒画面：")
        contents.append(Image.open(frame["path"]))
    contents.append(_ANALYSIS_SYSTEM_PROMPT)

    try:
        with genai.Client(api_key=api_key) as client:
            response = client.models.generate_content(
                model=model_name,
                contents=contents,
                config=types.GenerateContentConfig(
                    temperature=0.3,
                    max_output_tokens=4096,
                    response_mime_type="application/json",
                ),
            )
        raw_text = (response.text or "").strip()
    except Exception as exc:
        logger.warning(f"gemini vision analysis failed: {exc}")
        raise ViralRemakeError(f"Gemini 分析失败：{exc}，请稍后重试") from exc
    if not raw_text:
        raise ViralRemakeError("Gemini 返回了空分析结果，请重试")
    try:
        analysis = json.loads(raw_text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", raw_text, re.DOTALL)
        if not match:
            logger.warning(f"gemini analysis not json: {raw_text[:500]}")
            raise ViralRemakeError("Gemini 返回的分析格式无法解析，请重试")
        try:
            analysis = json.loads(match.group(0))
        except json.JSONDecodeError as exc:
            raise ViralRemakeError("Gemini 返回的分析格式无法解析，请重试") from exc
    if not isinstance(analysis, dict) or not analysis.get("shots"):
        raise ViralRemakeError("Gemini 返回的分析缺少分镜信息，请重试")
    return analysis


def analyze_reference_video(
    video_path: str | Path,
    metadata: dict | None = None,
    app_config=None,
    workdir: str | Path | None = None,
) -> dict:
    """分析一条本地参考视频：抽帧 + 转录 + Gemini 视觉分析。

    返回 {"metadata": ..., "transcript": ..., "analysis": {...}}。
    原视频和关键帧只放在临时目录，分析完即删，不进入生成素材。
    transcript 仅用于分析展示，复刻文案不照搬原文。
    """
    video_path = Path(video_path)
    if not video_path.is_file():
        raise ViralRemakeError("参考视频文件不存在，请重新上传")
    tmp = Path(workdir) if workdir else Path(tempfile.mkdtemp(prefix="viral_remake_"))
    try:
        duration = probe_duration(video_path)
        meta = dict(metadata or {})
        meta.setdefault("duration", duration)
        frames = extract_frames(video_path, tmp)
        transcript = transcribe_audio(video_path, tmp)
        analysis = analyze_with_gemini(frames, transcript, meta, app_config=app_config)
        return {"metadata": meta, "transcript": transcript, "analysis": analysis}
    finally:
        # 只删本次分析建的临时目录；调用方传入的 workdir 且非临时目录时不删。
        if workdir is None:
            shutil.rmtree(tmp, ignore_errors=True)
        else:
            shutil.rmtree(Path(workdir) / "frames", ignore_errors=True)


def analyze_tiktok_url(url: str, app_config=None) -> dict:
    """分析一条 TikTok 链接：oEmbed 元数据 + yt-dlp 下载 + 视频分析。

    下载失败抛 ViralRemakeError，提示改用上传视频文件兜底。
    """
    normalized = normalize_tiktok_url(url)
    metadata = fetch_tiktok_metadata(normalized)
    tmpdir = Path(tempfile.mkdtemp(prefix="viral_remake_"))
    try:
        video_path = download_tiktok_video(normalized, tmpdir)
        return analyze_reference_video(
            video_path, metadata=metadata, app_config=app_config, workdir=tmpdir
        )
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


# ---------------------------------------------------------------------------
# 素材诊断评分卡：5 个维度逐项打分 + 理由 + 修改建议
# ---------------------------------------------------------------------------

SCORE_DIMENSIONS = [
    ("hook", "前3秒钩子抓不抓人"),
    ("selling_point", "产品卖点突不突出"),
    ("human_feel", "有没有真人感"),
    ("cta", "转化引导清不清晰"),
    ("pace_subtitle", "节奏与字幕"),
]


def get_score_card(analysis: dict) -> dict | None:
    """从分析结果里取素材诊断评分卡，归一化后返回；没有则返回 None。

    归一化：5 个维度按固定顺序输出，分数夹到 0-10 整数，缺失的维度不编造
    分数（score 为 None，UI 显示“未评分”）；总分缺失时按已有分数求和，
    5 个维度全缺时 total 也为 None。旧版分析没有 score_card 字段时
    返回 None，调用方显示“未评分”而不是崩。
    """
    if not isinstance(analysis, dict):
        return None
    raw = analysis.get("score_card")
    if not isinstance(raw, dict):
        return None
    by_key: dict[str, dict] = {}
    for item in (raw.get("dimensions") or []):
        if not isinstance(item, dict):
            continue
        key = str(item.get("key") or "").strip()
        if key:
            by_key[key] = item
    dimensions = []
    total = 0
    scored = 0
    for key, name in SCORE_DIMENSIONS:
        item = by_key.get(key) or {}
        score = item.get("score")
        try:
            score_int = int(round(float(score))) if score is not None else None
        except (TypeError, ValueError):
            score_int = None
        if score_int is not None:
            score_int = max(0, min(10, score_int))
            total += score_int
            scored += 1
        dimensions.append(
            {
                "key": key,
                "name": name,
                "score": score_int,
                "reason": str(item.get("reason") or "").strip(),
                "suggestion": str(item.get("suggestion") or "").strip(),
            }
        )
    raw_total = raw.get("total")
    try:
        total_value = int(round(float(raw_total))) if raw_total is not None else None
    except (TypeError, ValueError):
        total_value = None
    if total_value is None:
        total_value = total if scored else None
    return {
        "dimensions": dimensions,
        "total": total_value,
        "summary": str(raw.get("summary") or "").strip(),
    }


def build_remake_script(
    analysis: dict,
    product_name: str,
    selling_points: str = "",
    extra_prompt: str = "",
    language: str = "zh",
    app_config=None,
) -> str:
    """按爆款分析的结构/镜数/时长，用现有 llm.generate_script 生成复刻文案。

    只复刻结构和节奏：钩子写法、结构顺序、分镜数量、每镜作用、结尾号召；
    不照搬原片原文案、画面和音乐。输出分段文本，可直接进现有生成流水线。
    """
    if not isinstance(analysis, dict) or not analysis.get("shots"):
        raise ViralRemakeError("缺少爆款分析结果，请先点“分析爆款”")
    product_name = (product_name or "").strip()
    if not product_name:
        raise ViralRemakeError("请先填写产品名称")
    shots = analysis.get("shots") or []
    shot_lines = []
    for shot in shots:
        shot_lines.append(
            f"- {shot.get('start', '')}-{shot.get('end', '')}秒："
            f"{shot.get('narration_role', '')}（画面作用：{shot.get('visual', '')}）"
        )
    shot_brief = "\n".join(shot_lines)
    paragraph_number = max(
        llm.MIN_SCRIPT_PARAGRAPH_NUMBER,
        min(len(shots), llm.MAX_SCRIPT_PARAGRAPH_NUMBER),
    )
    remake_prompt = (
        "这是一次爆款视频复刻：只复刻原片的结构和节奏，不要照搬原片的原文案、"
        "画面和音乐，全部换成下面这个产品的内容。\n"
        f"原片钩子写法：{analysis.get('hook', '')}\n"
        f"原片整体结构：{analysis.get('structure', '')}\n"
        f"原片分镜与每镜作用：\n{shot_brief}\n"
        f"原片节奏：{analysis.get('pace', '')}\n"
        f"原片字幕风格：{analysis.get('subtitle_style', '')}\n"
        f"原片结尾号召：{analysis.get('cta', '')}\n"
        f"产品名称：{product_name}\n"
        f"产品卖点：{(selling_points or '').strip() or '（用户未填，按产品名自行提炼通用卖点）'}\n"
        f"用户附加要求：{(extra_prompt or '').strip() or '无'}\n"
        "要求：按上面分镜数量分段，每段对应一镜，口播口语化、有钩子、有结尾号召；"
        "不要出现原片的产品名和原文案。"
    )
    script = llm.generate_script(
        video_subject=product_name,
        language=language,
        paragraph_number=paragraph_number,
        video_script_prompt=remake_prompt,
        app_config=app_config,
    )
    if not (script or "").strip():
        raise ViralRemakeError("复刻文案生成失败，请检查 Gemini 配置后重试")
    return script.strip()


# ---------------------------------------------------------------------------
# 批量钩子：钩子段 + 演示段拆分，一次演示配 5 条钩子
# ---------------------------------------------------------------------------

HOOK_FORMULAS = [
    ("断言式", "第一句就是一个让人不信的断言，第二句马上接“看好了”把人留住"),
    ("点名人群", "开头直接点名一类人，例如“给每天要开 3 个会的人”"),
    ("反常识", "说一句和常识相反的话，制造“怎么可能”的好奇"),
    ("数字结果", "用一个具体数字结果开头，只写用户给的真实数字，不编造"),
    ("身份自述", "一开口先说“我是谁”，用明确身份建立信任"),
]

_FALLBACK_HOOK_LINES = {
    "断言式": "{product}居然能做到这样，不信你看完这 3 秒。",
    "点名人群": "每天都在为{product}纠结的人，这条就是拍给你的。",
    "反常识": "别再那样用{product}了，真正有效的方法完全反过来。",
    "数字结果": "用{product}的第一天，我就知道自己回不去了。",
    "身份自述": "我是一个天天跟{product}打交道的人，先说一句实话。",
}


def split_hook_demo(analysis: dict) -> dict:
    """把爆款分析拆成钩子段（前 3 秒）+ 演示段（产品怎么用）。

    新版分析自带 hook_segment/demo_segment；旧版分析没有时从分镜里推导：
    钩子取第一镜，演示取 3 秒之后的分镜。返回
    {"hook_segment": {...}, "demo_segment": {...}}。
    """
    if not isinstance(analysis, dict) or not analysis.get("shots"):
        raise ViralRemakeError("缺少爆款分析结果，请先点“分析爆款”")
    shots = analysis.get("shots") or []
    hook_segment = dict(analysis.get("hook_segment") or {})
    if not hook_segment:
        first = shots[0] if shots else {}
        hook_segment = {
            "original_line": str(analysis.get("hook") or ""),
            "formula": "",
            "visual": str(first.get("visual") or ""),
            "duration_seconds": 3,
        }
    demo_segment = dict(analysis.get("demo_segment") or {})
    if not demo_segment:
        demo_shots = []
        for shot in shots:
            try:
                start = float(shot.get("start") or 0)
            except (TypeError, ValueError):
                start = 0.0
            if start >= 3:
                demo_shots.append(shot)
        if not demo_shots:
            demo_shots = shots[1:]
        steps = [
            f"{shot.get('narration_role', '')}：{shot.get('visual', '')}".strip("：")
            for shot in demo_shots
        ]
        duration = 0.0
        for shot in demo_shots:
            try:
                duration += max(
                    0.0,
                    float(shot.get("end") or 0) - float(shot.get("start") or 0),
                )
            except (TypeError, ValueError):
                continue
        demo_segment = {
            "steps": [s for s in steps if s],
            "duration_seconds": round(duration, 1) or 15,
            "visual_style": "",
        }
    return {"hook_segment": hook_segment, "demo_segment": demo_segment}


def _llm_json(prompt: str, app_config=None) -> dict:
    """调 Gemini 文本接口并解析 JSON 输出。

    失败（未配 Key、额度、格式不对）都转成中文 ViralRemakeError，
    调用方直接展示给用户。
    """
    raw = llm._generate_response(prompt, app_config=app_config)
    if isinstance(raw, llm._LLMBillingFailure):
        raise ViralRemakeError(f"大模型调用失败：{raw}，请检查大模型设置后重试")
    if not isinstance(raw, str) or not raw.strip():
        raise ViralRemakeError("大模型返回了空结果，请重试")
    if raw.strip().startswith("Error: "):
        detail = raw.strip()[len("Error: "):][:200]
        logger.warning(f"llm json call failed: {detail}")
        raise ViralRemakeError(f"大模型调用失败：{detail}，请检查大模型设置后重试")
    try:
        parsed = json.loads(raw.strip())
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if not match:
            logger.warning(f"llm json not parseable: {raw[:300]}")
            raise ViralRemakeError("大模型返回的格式无法解析，请重试")
        try:
            parsed = json.loads(match.group(0))
        except json.JSONDecodeError as exc:
            raise ViralRemakeError("大模型返回的格式无法解析，请重试") from exc
    if not isinstance(parsed, dict):
        raise ViralRemakeError("大模型返回的格式无法解析，请重试")
    return parsed


def generate_hook_batch(
    analysis: dict,
    product_name: str,
    selling_points: str = "",
    extra_prompt: str = "",
    language: str = "zh",
    app_config=None,
) -> dict:
    """一键生成 5 条钩子：演示文案只写一次，5 条钩子各配同一段演示。

    返回 {"demo_script": 演示段口播, "hooks": [{"formula", "hook", "script"}]}，
    每份 script 都是钩子 + 演示拼成的完整口播，可直接进现有生成流水线。
    数字只写用户给的真实数字：钩子提示词里写死这一点，没给数字的钩子
    走不带数字的句式；LLM 仍编数字时，兜底文案里不含数字。
    """
    if not isinstance(analysis, dict) or not analysis.get("shots"):
        raise ViralRemakeError("缺少爆款分析结果，请先点“分析爆款”")
    product_name = (product_name or "").strip()
    if not product_name:
        raise ViralRemakeError("请先填写产品名称")
    split = split_hook_demo(analysis)
    demo = split["demo_segment"]
    demo_shots = []
    for shot in analysis.get("shots") or []:
        try:
            start = float(shot.get("start") or 0)
        except (TypeError, ValueError):
            start = 0.0
        if start >= 3:
            demo_shots.append(shot)
    demo_paragraphs = max(
        llm.MIN_SCRIPT_PARAGRAPH_NUMBER,
        min(len(demo_shots) if demo_shots else 2, llm.MAX_SCRIPT_PARAGRAPH_NUMBER),
    )
    steps = demo.get("steps") or ["按原片演示顺序展示产品怎么用"]
    steps_text = "\n".join(f"- {step}" for step in steps)
    demo_prompt = (
        "只写演示段口播，不要写开头钩子句，不要写“大家好”之类的开场白。"
        "按下面步骤顺序演示产品怎么用，口语化，每步一小段，"
        "最后加一句结尾号召。\n"
        f"原片结尾号召：{analysis.get('cta', '')}\n"
        f"演示步骤：\n{steps_text}\n"
        f"演示画面风格：{demo.get('visual_style', '')}\n"
        f"产品名称：{product_name}\n"
        f"产品卖点：{(selling_points or '').strip() or '（用户未填，按产品名自行提炼通用卖点）'}\n"
        f"用户附加要求：{(extra_prompt or '').strip() or '无'}"
    )
    demo_script = llm.generate_script(
        video_subject=product_name,
        language=language,
        paragraph_number=demo_paragraphs,
        video_script_prompt=demo_prompt,
        app_config=app_config,
    )
    if not (demo_script or "").strip():
        raise ViralRemakeError("演示文案生成失败，请检查 Gemini 配置后重试")
    demo_script = demo_script.strip()

    formulas_text = "\n".join(
        f"{index + 1}. {name}：{desc}"
        for index, (name, desc) in enumerate(HOOK_FORMULAS)
    )
    hooks_prompt = (
        "你是短视频钩子写手。给下面这个产品写 5 条视频开头钩子，每条 1 句话，"
        "只输出合法 JSON，不要加 markdown 代码围栏，不要输出 JSON 之外的文字。\n"
        f"产品名称：{product_name}\n"
        f"产品卖点：{(selling_points or '').strip() or '（未填）'}\n"
        f"原片钩子写法参考（只学句式，不抄原话）：{analysis.get('hook', '')}\n"
        f"用户附加要求：{(extra_prompt or '').strip() or '无'}\n"
        "5 条钩子按下面句式各写一条，顺序固定；数字只写用户在卖点或附加要求里"
        "给过的真实数字，用户没给数字就不要写任何数字：\n"
        f"{formulas_text}\n"
        'JSON 结构：{"hooks": [{"formula": "断言式", "line": "钩子原句"}, ...]}'
    )
    try:
        hooks_data = _llm_json(hooks_prompt, app_config=app_config)
    except ViralRemakeError as exc:
        logger.warning(f"hook lines generation failed, using fallbacks: {exc}")
        hooks_data = {}
    by_formula: dict[str, str] = {}
    for item in (hooks_data or {}).get("hooks") or []:
        if isinstance(item, dict) and str(item.get("line") or "").strip():
            by_formula[str(item.get("formula") or "").strip()] = str(
                item["line"]
            ).strip()
    hooks = []
    for name, _desc in HOOK_FORMULAS:
        line = by_formula.get(name, "")
        if not line:
            for key, value in by_formula.items():
                if name in key or key in name:
                    line = value
                    break
        if not line:
            line = _FALLBACK_HOOK_LINES[name].format(product=product_name)
        hooks.append(
            {
                "formula": name,
                "hook": line,
                "script": f"{line}\n\n{demo_script}",
            }
        )
    return {"demo_script": demo_script, "hooks": hooks}


# ---------------------------------------------------------------------------
# 角色卡：从关键帧提人物特征，输出可复用的角色 JSON
# ---------------------------------------------------------------------------

_CHARACTER_SYSTEM_PROMPT = """你是一位短视频选角导演。看下面这几张同一条爆款视频的关键帧，
提炼画面里出镜人物的特征，输出一份“新角色”JSON：气质和原片角色接近，
但五官必须换成一个新的人，做到“像他又不是他”。只输出合法 JSON，
不要加 markdown 代码围栏，不要输出 JSON 之外的文字。JSON 结构如下：
{
  "age_range": "年龄段，如：25-30岁",
  "gender_vibe": "性别气质，如：温和的年轻女性",
  "hairstyle": "发型",
  "outfit": "穿着",
  "setting": "场景，如：车内自拍、客厅沙发",
  "camera": "机位，如：胸口高度手持竖屏",
  "lighting": "光线，如：自然窗光、偏暖",
  "skin_texture": "肤质质感，如：自然肤质、有轻微毛孔",
  "new_face": "一张新的人的五官描述，和原片那张脸明显不同"
}
要求：不要往脸上加雀斑、痘印来“装真实”，越加越假；真实感靠光线、
机位、衣服的褶皱。画面里不要出现文字。"""

_CHARACTER_CARD_KEYS = [
    "age_range",
    "gender_vibe",
    "hairstyle",
    "outfit",
    "setting",
    "camera",
    "lighting",
    "skin_texture",
    "new_face",
]


def build_character_card_from_frames(
    frames: list[dict],
    app_config=None,
) -> dict:
    """用关键帧调 Gemini 视觉提炼角色卡，返回角色 JSON dict。"""
    api_key, model_name = _gemini_client_config(app_config)
    if not frames:
        raise ViralRemakeError("没有可分析的画面帧，请换一个视频重试")
    try:
        from google import genai
        from google.genai import types
        from PIL import Image
    except ImportError as exc:
        raise ViralRemakeError("角色卡生成依赖缺失（google-genai/Pillow），请联系管理员") from exc
    contents: list[Any] = ["下面是同一条爆款视频的关键帧，按时间顺序："]
    for frame in frames[:3]:
        contents.append(f"第 {frame['timestamp']} 秒画面：")
        contents.append(Image.open(frame["path"]))
    contents.append(_CHARACTER_SYSTEM_PROMPT)
    try:
        with genai.Client(api_key=api_key) as client:
            response = client.models.generate_content(
                model=model_name,
                contents=contents,
                config=types.GenerateContentConfig(
                    temperature=0.4,
                    max_output_tokens=2048,
                    response_mime_type="application/json",
                ),
            )
        raw_text = (response.text or "").strip()
    except Exception as exc:
        logger.warning(f"gemini character card failed: {exc}")
        raise ViralRemakeError(f"Gemini 生成角色卡失败：{exc}，请稍后重试") from exc
    if not raw_text:
        raise ViralRemakeError("Gemini 返回了空角色卡，请重试")
    try:
        card = json.loads(raw_text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", raw_text, re.DOTALL)
        if not match:
            raise ViralRemakeError("Gemini 返回的角色卡格式无法解析，请重试")
        try:
            card = json.loads(match.group(0))
        except json.JSONDecodeError as exc:
            raise ViralRemakeError("Gemini 返回的角色卡格式无法解析，请重试") from exc
    if not isinstance(card, dict):
        raise ViralRemakeError("Gemini 返回的角色卡格式无法解析，请重试")
    return {key: str(card.get(key) or "") for key in _CHARACTER_CARD_KEYS}


def build_character_card(
    video_path: str | Path,
    app_config=None,
) -> dict:
    """从一条参考视频生成角色卡：抽前 3 帧 + Gemini 视觉提炼。

    只用临时目录，分析完即删；角色图不由这里生成，用户另外上传定妆照。
    """
    video_path = Path(video_path)
    if not video_path.is_file():
        raise ViralRemakeError("参考视频文件不存在，请重新上传")
    tmp = Path(tempfile.mkdtemp(prefix="viral_character_"))
    try:
        frames = extract_frames(video_path, tmp, max_frames=3)
        return build_character_card_from_frames(frames, app_config=app_config)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ---------------------------------------------------------------------------
# 复盘：用户粘贴各条视频的数据，Gemini 文本分析给下一批钩子
# ---------------------------------------------------------------------------

def analyze_review(stats_text: str, app_config=None) -> dict:
    """复盘：按用户粘贴的各条视频数据，分层输出结论。

    纯文本分析，不拉取任何平台数据。stats_text 每行一条，基础列是标题/钩子、
    播放、点赞、评论、分享；可选列是花费、转化数、ROI、获客成本，贴多少算
    多少，缺失不报错、不编造。只贴基础列的老格式仍能跑通。

    返回（除旧键 top_common/weak_common/next_hooks 外，新增分层键）：
    {"material_layer": {"winners": [...], "declining": [...]},
     "budget_layer": {"waste": [...], "notes": [...]},
     "next_actions": [{"video": 标题/钩子, "action": "保留/停掉/加预算",
                       "reason": "..."}],
     "top_common": [...最多3条], "weak_common": [...最多2条],
     "next_hooks": [...5条]}。
    没给花费/转化数据时，预算层不编造结论，notes 里注明无法判断。
    """
    stats_text = (stats_text or "").strip()
    if not stats_text:
        raise ViralRemakeError(
            "请先粘贴各条视频的数据，每行一条：标题/钩子、播放、点赞、评论、分享"
        )
    prompt = (
        "你是一位短视频数据复盘专家。只看下面用户粘贴的各条视频数据，"
        "不要编造数据里没有的数字和结论。只输出合法 JSON，不要加 markdown "
        "代码围栏，不要输出 JSON 之外的文字。\n"
        "各条视频数据（每行一条；基础列是标题/钩子、播放、点赞、评论、分享；"
        "可选列是花费、转化数、ROI、获客成本——用户贴了才有，没贴的列"
        "不要编造，预算层直接注明无法判断）：\n"
        f"{stats_text}\n"
        "输出 JSON 结构：\n"
        "{\n"
        '  "material_layer": {"winners": ["起量的钩子/素材及原因"],'
        ' "declining": ["衰退的钩子/素材及原因"]},\n'
        '  "budget_layer": {"waste": ["花得多转化少的视频及原因"],'
        ' "notes": ["预算相关说明；没给花费/转化数据时写明无法判断"]},\n'
        '  "next_actions": [{"video": "视频标题/钩子", '
        '"action": "保留/停掉/加预算", "reason": "一句话理由"}],\n'
        '  "top_common": ["起量视频的共性1", "共性2", "共性3"],\n'
        '  "weak_common": ["拉胯视频的共性1", "共性2"],\n'
        '  "next_hooks": ["下一批钩子1", "钩子2", "钩子3", "钩子4", "钩子5"]\n'
        "}\n"
        "要求：起量共性最多 3 条，拉胯共性最多 2 条，下一批钩子正好 5 条；"
        "下一批钩子沿用起量视频验证有效的句式，数字只用数据里出现过的真实数字，"
        "没给数字就不要写数字；每条钩子 1 句话；预算分配方向写进 next_actions"
        "的 reason 里，不要单独写投放策略长文。"
    )
    result = _llm_json(prompt, app_config=app_config)
    material = result.get("material_layer") or {}
    budget = result.get("budget_layer") or {}
    top_common = [str(x).strip() for x in (result.get("top_common") or []) if str(x).strip()][:3]
    weak_common = [str(x).strip() for x in (result.get("weak_common") or []) if str(x).strip()][:2]
    next_hooks = [str(x).strip() for x in (result.get("next_hooks") or []) if str(x).strip()][:5]
    if not top_common or not next_hooks:
        raise ViralRemakeError("复盘结果为空，请换一种写法粘贴数据后重试")
    next_actions = []
    for item in (result.get("next_actions") or []):
        if not isinstance(item, dict):
            continue
        video = str(item.get("video") or "").strip()
        action = str(item.get("action") or "").strip()
        if video and action in ("保留", "停掉", "加预算"):
            next_actions.append(
                {
                    "video": video,
                    "action": action,
                    "reason": str(item.get("reason") or "").strip(),
                }
            )
    return {
        "material_layer": {
            "winners": [
                str(x).strip()
                for x in (material.get("winners") or [])
                if str(x).strip()
            ],
            "declining": [
                str(x).strip()
                for x in (material.get("declining") or [])
                if str(x).strip()
            ],
        },
        "budget_layer": {
            "waste": [
                str(x).strip()
                for x in (budget.get("waste") or [])
                if str(x).strip()
            ],
            "notes": [
                str(x).strip()
                for x in (budget.get("notes") or [])
                if str(x).strip()
            ],
        },
        "next_actions": next_actions,
        "top_common": top_common,
        "weak_common": weak_common,
        "next_hooks": next_hooks,
    }


# ---------------------------------------------------------------------------
# 竞品批量对比：多条 TikTok 链接逐条分析 + 广告文案直贴，汇总成对比表
# ---------------------------------------------------------------------------

MAX_COMPETITOR_LINKS = 5


def parse_competitor_links(text: str) -> tuple[list[str], int]:
    """解析用户粘贴的多条竞品链接（每行一条）。

    返回 (TikTok 链接列表, 跳过的行数)。只收 TikTok 链接，其余行跳过不报错；
    链接去重、保留粘贴顺序；超过上限只取前 MAX_COMPETITOR_LINKS 条。
    """
    links: list[str] = []
    skipped = 0
    for line in (text or "").splitlines():
        cleaned = line.strip().strip(",;")
        if not cleaned:
            continue
        if is_tiktok_url(cleaned):
            if cleaned not in links:
                links.append(cleaned)
        else:
            skipped += 1
    if len(links) > MAX_COMPETITOR_LINKS:
        skipped += len(links) - MAX_COMPETITOR_LINKS
        links = links[:MAX_COMPETITOR_LINKS]
    return links, skipped


def analyze_competitor_batch(
    urls: list[str], app_config=None
) -> list[dict]:
    """逐条分析多条竞品 TikTok 链接，复用 analyze_tiktok_url。

    每条结果 {"url", "ok", "analysis", "metadata", "error"}：
    某条下载/分析失败只记 error，不中断其余条。调用方按 ok 分流展示。
    空列表直接返回 []，不调模型。
    """
    results: list[dict] = []
    for url in urls or []:
        try:
            result = analyze_tiktok_url(url, app_config=app_config)
            results.append(
                {
                    "url": url,
                    "ok": True,
                    "analysis": result.get("analysis") or {},
                    "metadata": result.get("metadata") or {},
                    "error": "",
                }
            )
        except ViralRemakeError as exc:
            logger.warning(f"competitor analysis failed: url={url}, error={exc}")
            results.append(
                {
                    "url": url,
                    "ok": False,
                    "analysis": {},
                    "metadata": {},
                    "error": str(exc),
                }
            )
        except Exception as exc:
            logger.exception(f"competitor analysis failed: url={url}, error={exc}")
            results.append(
                {
                    "url": url,
                    "ok": False,
                    "analysis": {},
                    "metadata": {},
                    "error": f"分析失败：{exc}",
                }
            )
    return results


def compare_competitors(
    items: list[dict],
    ad_texts: list[str] | None = None,
    app_config=None,
) -> dict:
    """把多条竞品分析 + 直贴的广告文案汇总成一张对比表。

    items 是 analyze_competitor_batch 的结果列表（只取 ok 的条目）；
    ad_texts 是用户直接粘贴的竞品广告文案（没有视频链接时用）。
    两者至少要有一个有效来源，否则抛错。返回
    {"rows": [{"source", "hook_formula", "selling_point", "material_form",
               "cta"}], "common_hooks": [...], "selling_point_gaps": [...],
     "summary": "一句话共性结论"}。
    不登录、不爬取 Meta Ads Library、不接任何广告库 API。
    """
    sources: list[str] = []
    ok_items = [item for item in (items or []) if item.get("ok")]
    for index, item in enumerate(ok_items, start=1):
        analysis = item.get("analysis") or {}
        metadata = item.get("metadata") or {}
        shots = analysis.get("shots") or []
        shot_brief = "；".join(
            f"{shot.get('start', '')}-{shot.get('end', '')}秒："
            f"{shot.get('narration_role', '')}"
            for shot in shots[:6]
        )
        sources.append(
            f"竞品视频{index}（{item.get('url', '')}）\n"
            f"标题：{metadata.get('title', '')} 作者：{metadata.get('author_name', '')}\n"
            f"钩子：{analysis.get('hook', '')}\n"
            f"结构：{analysis.get('structure', '')}\n"
            f"分镜：{shot_brief}\n"
            f"字幕风格：{analysis.get('subtitle_style', '')} "
            f"音乐氛围：{analysis.get('music_mood', '')}\n"
            f"结尾号召：{analysis.get('cta', '')}\n"
            f"爆款点：{'；'.join(analysis.get('viral_points') or [])}"
        )
    ad_texts = [str(t).strip() for t in (ad_texts or []) if str(t or "").strip()]
    for index, text in enumerate(ad_texts, start=1):
        sources.append(f"竞品广告文案{index}（只有文案，无视频）：\n{text[:2000]}")
    if not sources:
        raise ViralRemakeError(
            "没有可对比的竞品：请先粘贴竞品链接并分析成功，或直接粘贴竞品广告文案"
        )
    prompt = (
        "你是一位短视频竞品调研专家。只看下面提供的竞品素材（视频分析摘要"
        "和/或广告文案原文），不要编造来源里没有的信息。只输出合法 JSON，"
        "不要加 markdown 代码围栏，不要输出 JSON 之外的文字。\n"
        "竞品素材：\n"
        + "\n\n".join(sources)
        + "\n输出 JSON 结构：\n"
        "{\n"
        '  "rows": [{"source": "竞品视频1/广告文案1", '
        '"hook_formula": "钩子句式，如：断言式/点名人群/反常识/数字结果/身份自述", '
        '"selling_point": "主打卖点", "material_form": "素材形式，如：真人出镜口播/录屏演示/产品特写", '
        '"cta": "转化引导"}],\n'
        '  "common_hooks": ["大家都在用的钩子类型"],\n'
        '  "selling_point_gaps": ["都没讲的卖点空缺"],\n'
        '  "summary": "一句话共性结论"\n'
        "}\n"
        "要求：rows 每条来源一行，顺序与上面来源顺序一致；没有视频、只看"
        "文案的来源，material_form 写“仅文案，未见视频”；共性结论只说来源"
        "里反复出现的规律，卖点空缺只说大家都没提到的方向。"
    )
    result = _llm_json(prompt, app_config=app_config)
    rows = []
    for row in (result.get("rows") or []):
        if not isinstance(row, dict):
            continue
        rows.append(
            {
                "source": str(row.get("source") or "").strip(),
                "hook_formula": str(row.get("hook_formula") or "").strip(),
                "selling_point": str(row.get("selling_point") or "").strip(),
                "material_form": str(row.get("material_form") or "").strip(),
                "cta": str(row.get("cta") or "").strip(),
            }
        )
    if not rows:
        raise ViralRemakeError("竞品对比结果为空，请重试")
    return {
        "rows": rows,
        "common_hooks": [
            str(x).strip() for x in (result.get("common_hooks") or []) if str(x).strip()
        ],
        "selling_point_gaps": [
            str(x).strip()
            for x in (result.get("selling_point_gaps") or [])
            if str(x).strip()
        ],
        "summary": str(result.get("summary") or "").strip(),
    }
