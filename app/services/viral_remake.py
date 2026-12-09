"""爆款视频复刻：分析 TikTok 爆款的思路与结构，用自己的产品复刻同款。

流程（全部免费，复用已配好的服务）：
1. 粘贴 TikTok 链接 -> oEmbed 拿标题/作者/描述，再用 yt-dlp 下载原视频。
   下载失败时报错并提示改用“直接上传视频文件”兜底。
2. 分析 -> ffmpeg 每 2 秒抽一帧（最多 10 帧，480p），音频用 faster-whisper
   tiny 模型转录，再把关键帧 + 转录文本发给已配置的 Gemini 做视觉分析，
   输出结构化 JSON：钩子、结构、分镜、节奏、字幕风格、音乐氛围、结尾号召、
   爆款点。
3. 复刻 -> 按分析出的结构/镜数/时长，用现有 llm.generate_script 生成新文案，
   注入用户产品信息和附加提示词，输出可直接进现有生成流水线的 video_script。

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
  "viral_points": ["爆款点1", "爆款点2", "爆款点3"]
}
分镜按时间顺序，覆盖整条视频，镜数 4-10 条。"""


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
