"""爆款视频复刻：分析 TikTok 爆款的思路与结构，用自己的产品复刻同款。

流程（全部免费，复用已配好的服务）：
1. 粘贴 TikTok 链接 -> oEmbed 拿标题/作者/描述，再用 yt-dlp 下载原视频；
   TikTok CDN 拦直连时走 tikwm 免费接口兜底；都失败才报错并提示改用
   “直接上传视频文件”。
2. 分析 -> 先机器量硬数（ffprobe 画幅/帧率/精确时长、ffmpeg 切镜点、
   音频节拍峰值/BPM），再按镜抽帧（每镜切点后+镜中点，最多 12 帧，480p），
   音频用 faster-whisper tiny 模型转录，再把硬数 + 关键帧 + 转录文本发给
   已配置的 Gemini 做视觉分析，输出结构化 JSON：画面形态分流、钩子、结构、
   分镜（景别/机位/构图坐标/光线/恒定锚点/动作时间轴）、节奏、字幕风格、
   音乐氛围、结尾号召、爆款点、负面清单，再加一张素材诊断评分卡
   （5 个维度逐项打分 0-10 + 理由 + 修改建议）。
3. 复刻 -> 按分析出的结构/镜数/时长，用现有 llm.generate_script 生成新文案，
   注入用户产品信息和附加提示词，输出可直接进现有生成流水线的 video_script；
   也可本地拼装「复刻提示词包」（build_replica_prompt_pack，不调 LLM）：
   硬数 + 首帧卫生检查 + 身份锁定块 + 每段 ≤10 秒的分段生成提示词，
   贴进外部视频生成工具按镜复刻结构与镜头语言。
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

内存注意（Streamlit 免费档 1GB）：视频限 720p 下载、帧数上限 12、转录只用
tiny 模型、节拍分析只抽 16k 单声道音频、临时文件及时清理；
所有失败都返回中文可读错误，量数类函数失败返回空值不中断分析。
"""

import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import wave
from array import array
from pathlib import Path
from typing import Any

import requests
from loguru import logger

from app.config import config
from app.models.llm_provider import get_llm_provider
from app.services import llm

# Streamlit 免费档 1GB 内存：只抽少量小图，转录只用 tiny 模型。
MAX_ANALYSIS_FRAMES = 12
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


def _parse_frame_rate(value: Any) -> float:
    """把 ffprobe 的 r_frame_rate（如 "30000/1001"）解析成 fps 浮点数。"""
    try:
        text = str(value or "").strip()
        if "/" in text:
            numerator, denominator = text.split("/", 1)
            denominator_value = float(denominator)
            if denominator_value == 0:
                return 0.0
            return float(numerator) / denominator_value
        return float(text or 0)
    except (TypeError, ValueError):
        return 0.0


def probe_media(video_path: str | Path) -> dict:
    """ffprobe 量原片硬数：宽高、帧率、精确时长、有无音轨、画幅比。

    返回 {"width", "height", "fps", "duration", "has_audio", "aspect"}，
    aspect 为约分后的 "宽:高"（如 "9:16"）。失败返回空 dict，不抛错，
    不中断后续分析（量不到就退回旧的定性分析）。
    """
    try:
        result = _run_command(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "stream=codec_type,width,height,r_frame_rate",
                "-show_entries",
                "format=duration",
                "-of",
                "json",
                str(video_path),
            ],
            timeout=30,
        )
        if result.returncode != 0:
            logger.warning(
                f"probe media failed: {video_path}, "
                f"error={(result.stderr or '')[-300:]}"
            )
            return {}
        data = json.loads(result.stdout or "{}")
    except Exception as exc:
        logger.warning(f"probe media failed: {video_path}, error={exc}")
        return {}
    streams = data.get("streams") or []
    video_stream = next(
        (s for s in streams if s.get("codec_type") == "video"), {}
    )
    width = int(video_stream.get("width") or 0)
    height = int(video_stream.get("height") or 0)
    fps = _parse_frame_rate(video_stream.get("r_frame_rate"))
    try:
        duration = float((data.get("format") or {}).get("duration") or 0)
    except (TypeError, ValueError):
        duration = 0.0
    aspect = ""
    if width > 0 and height > 0:
        divisor = math.gcd(width, height)
        aspect = f"{width // divisor}:{height // divisor}"
    return {
        "width": width,
        "height": height,
        "fps": round(fps, 2) if fps else 0.0,
        "duration": round(duration, 2),
        "has_audio": any(s.get("codec_type") == "audio" for s in streams),
        "aspect": aspect,
    }


def detect_scene_cuts(
    video_path: str | Path,
    duration: float = 0.0,
    threshold: float = 0.4,
) -> list[float]:
    """ffmpeg 场景检测量真实切镜点（秒），分镜时间从此不再靠模型编。

    过滤：<0.4s 的切点（多半是首帧）、间隔 <0.5s 的合并（只留第一个）、
    >= duration-0.3 的切点（片尾）。失败返回 []，调用方退回无切点逻辑。
    """
    try:
        result = _run_command(
            [
                "ffmpeg",
                "-i",
                str(video_path),
                "-filter:v",
                f"select='gt(scene,{threshold})',showinfo",
                "-an",
                "-vsync",
                "vfr",
                "-f",
                "null",
                "-",
            ],
            timeout=180,
        )
        output = result.stderr or ""
    except Exception as exc:
        logger.warning(f"detect scene cuts failed: {video_path}, error={exc}")
        return []
    cuts: list[float] = []
    for match in re.finditer(r"pts_time:([0-9]+(?:\.[0-9]+)?)", output):
        try:
            cut = float(match.group(1))
        except ValueError:
            continue
        if cut < 0.4:
            continue
        if duration > 0 and cut >= duration - 0.3:
            continue
        if cuts and cut - cuts[-1] < 0.5:
            continue
        cuts.append(round(cut, 2))
    return cuts


def analyze_audio_beats(video_path: str | Path, workdir: str | Path) -> dict:
    """量音频节拍：16k 单声道抽音，0.1s 窗口 RMS 能量找峰值。

    纯标准库（wave + array）计算，不引入 numpy 依赖；16k 单声道一分钟
    约 2MB，免费档内存安全。返回 {"beat_peaks": [秒, ...最多20],
    "estimated_bpm": 峰间隔中位数推算，60-180 外为 None,
    "has_voice_or_music": 是否有可闻声音}。无音轨/失败返回空 dict。
    """
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    wav_path = workdir / "audio_16k.wav"
    try:
        result = _run_command(
            [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-i",
                str(video_path),
                "-vn",
                "-ac",
                "1",
                "-ar",
                "16000",
                "-acodec",
                "pcm_s16le",
                str(wav_path),
            ],
            timeout=120,
        )
        if result.returncode != 0 or not wav_path.is_file():
            return {}
        with wave.open(str(wav_path), "rb") as wav_file:
            sample_rate = wav_file.getframerate()
            frame_count = wav_file.getnframes()
            raw = wav_file.readframes(frame_count)
        if sample_rate <= 0 or not raw:
            return {}
        samples = array("h")
        samples.frombytes(raw[: len(raw) - (len(raw) % 2)])
        if sys.byteorder == "big":
            samples.byteswap()
        window = max(1, int(sample_rate * 0.1))
        energies: list[float] = []
        for start in range(0, len(samples), window):
            chunk = samples[start : start + window]
            if not chunk:
                break
            energies.append(
                math.sqrt(sum(int(s) * int(s) for s in chunk) / len(chunk))
            )
        if not energies:
            return {}
        # int16 满量程 32768：整体 RMS 低于 50 基本等于静音。
        has_sound = max(energies) > 50
        peaks: list[tuple[float, float]] = []
        if has_sound and len(energies) >= 3:
            mean = statistics.fmean(energies)
            stdev = statistics.pstdev(energies)
            threshold = mean + 1.5 * stdev
            for index in range(len(energies)):
                energy = energies[index]
                if energy <= threshold:
                    continue
                left = energies[index - 1] if index > 0 else -1.0
                right = (
                    energies[index + 1]
                    if index + 1 < len(energies)
                    else -1.0
                )
                if energy < left or energy < right:
                    continue
                timestamp = round(index * 0.1, 2)
                if peaks and timestamp - peaks[-1][0] < 0.3:
                    # 峰间隔太近只留能量更强的那个。
                    if energy > peaks[-1][1]:
                        peaks[-1] = (timestamp, energy)
                    continue
                peaks.append((timestamp, energy))
        beat_peaks = [timestamp for timestamp, _ in peaks[:20]]
        estimated_bpm = None
        if len(beat_peaks) >= 3:
            intervals = [
                later - earlier
                for earlier, later in zip(beat_peaks, beat_peaks[1:])
                if later > earlier
            ]
            if intervals:
                bpm = 60.0 / statistics.median(intervals)
                if 60 <= bpm <= 180:
                    estimated_bpm = round(bpm, 1)
        return {
            "beat_peaks": beat_peaks,
            "estimated_bpm": estimated_bpm,
            "has_voice_or_music": bool(has_sound),
        }
    except Exception as exc:
        logger.warning(f"analyze audio beats failed: {video_path}, error={exc}")
        return {}
    finally:
        wav_path.unlink(missing_ok=True)


def extract_frames(
    video_path: str | Path,
    workdir: str | Path,
    interval: int = FRAME_INTERVAL_SECONDS,
    max_frames: int = MAX_ANALYSIS_FRAMES,
    cuts: list[float] | None = None,
) -> list[dict]:
    """抽关键帧，缩到 480p 宽，最多 max_frames 帧。

    有切镜点 cuts 时按镜抽帧：每镜在切点+0.3s 和镜中点各抽一帧
    （-ss 精确抽帧），帧数超上限时优先保每镜第一帧；无切点时保持
    每 interval 秒一帧。返回 [{"timestamp": 秒, "path": 路径,
    "shot_index": 第几镜（从 0）}]，按时间排序。抽帧失败抛中文错误。
    """
    workdir = Path(workdir)
    frames_dir = workdir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    # 清掉旧帧，避免上次分析的残帧混进本次结果。
    for stale in frames_dir.glob("frame_*.jpg"):
        stale.unlink(missing_ok=True)
    duration = probe_duration(video_path)
    valid_cuts = sorted(
        cut for cut in (cuts or []) if 0 < cut and (duration <= 0 or cut < duration)
    )
    if valid_cuts:
        boundaries = [0.0, *valid_cuts]
        if duration > 0:
            boundaries.append(duration)
        shots = list(zip(boundaries, boundaries[1:]))
        # 每镜候选帧：切点后 0.3s（避开转场糊帧）+ 镜中点。
        starts: list[tuple[float, int]] = []
        middles: list[tuple[float, int]] = []
        for shot_index, (shot_start, shot_end) in enumerate(shots):
            shot_length = shot_end - shot_start
            first_ts = shot_start + min(0.3, shot_length / 3)
            starts.append((round(first_ts, 2), shot_index))
            middle_ts = round((shot_start + shot_end) / 2, 2)
            if middle_ts - first_ts >= 0.2:
                middles.append((middle_ts, shot_index))
        if len(starts) > max_frames:
            # 镜数比帧上限还多：均匀采样镜首帧，保证全片都有覆盖。
            step = len(starts) / max_frames
            picked = [starts[int(i * step)] for i in range(max_frames)]
        else:
            picked = starts + middles[: max_frames - len(starts)]
        picked.sort(key=lambda item: item[0])
        frames = []
        for index, (timestamp, shot_index) in enumerate(picked, start=1):
            frame_path = frames_dir / f"frame_{index:02d}.jpg"
            result = _run_command(
                [
                    "ffmpeg",
                    "-y",
                    "-v",
                    "error",
                    "-ss",
                    str(timestamp),
                    "-i",
                    str(video_path),
                    "-frames:v",
                    "1",
                    "-vf",
                    f"scale={FRAME_WIDTH}:-2",
                    "-q:v",
                    "4",
                    str(frame_path),
                ],
                timeout=60,
            )
            if result.returncode == 0 and frame_path.is_file():
                frames.append(
                    {
                        "timestamp": timestamp,
                        "path": str(frame_path),
                        "shot_index": shot_index,
                    }
                )
        if not frames:
            raise ViralRemakeError("抽帧失败，视频文件可能已损坏，请换一个视频重试")
        return frames
    # 无切点：每 interval 秒一帧。先按间隔算帧数，再按上限收紧，
    # 避免长视频抽出几十帧吃爆内存。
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
            {
                "timestamp": round((index - 1) * interval, 1),
                "path": str(frame_path),
                "shot_index": 0,
            }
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
不要输出 JSON 之外的文字。
硬性要求：
- 禁用空洞形容词（高级感、氛围感、绝美、电影级、流畅、精致、唯美），
  全部写成可执行的机位、光线、构图坐标和动作描述，视频生成模型才能照着做。
- 所有左右方位以观看者视角为准。
- 上文给出的机器量数（画幅、帧率、精确时长、切镜点、BPM/节拍峰值）是实测值，
  分析必须基于这些硬数，不要改、不要编；没给出的才凭画面估计，并写“约”。
JSON 结构如下：
{
  "shot_type": "画面形态分流，五选一：talking_head_closeup（真人近景口播）/product_demo（产品演示特写）/full_body_motion（全身动作舞蹈）/multi_cut_montage（多镜快切混剪）/other",
  "hook": "前3秒钩子（一句话：它用什么抓住人）",
  "structure": "整体结构（一句话，如：痛点开场→3个对比→反转→号召）",
  "shots": [
    {"start": 0.0, "end": 3.0, "visual": "画面讲了什么（不要复述原字幕）",
     "narration_role": "这段口播起什么作用，如：抛痛点",
     "on_screen_text": "字幕/花字风格与位置，如：画面下方大号黄色关键词",
     "shot_size": "景别：特写/近景/中景/全身",
     "camera": "机位与运动：固定机位/手持轻晃/推近/拉远/跟随，并注明是相机在动还是人物自己前后移动，如：固定机位，人物自己前倾凑近镜头",
     "subject_position": "人物/产品在画框中的位置百分比，如：头顶约画高5%，双眼约画高28%，脸占画宽约60%，产品在画面右下约画宽70%处；看不准写约数",
     "lighting": "主光方向与色温感，如：左侧窗光偏冷、头顶暖色筒灯",
     "anchors": ["2-3个全程不变的小细节，如：黑框眼镜", "左肩细黑肩带", "背景香水陈列架"],
     "action_timeline": "镜内动作时间轴（镜内相对秒），如：0-1s举瓶到脸侧，1-2s食指指向瓶身，2-3s点头收尾"}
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
  },
  "negative_list": ["复刻这条时要避免的，按本片内容给，如：换脸", "多手指", "瓶身标签乱码", "字幕拼写错", "产品位置漂移"]
}
分镜按时间顺序，覆盖整条视频。若上文给出了真实切镜点，分镜数量和每镜
start/end 必须与切镜点严格对齐（镜数=切点数+1），不要合并、不要拆分、
不要改秒数；没给切镜点时镜数 4-10 条。钩子段就是视频前 3 秒左右；
演示段是钩子之后、展示产品怎么用的部分。"""


def analyze_with_gemini(
    frames: list[dict],
    transcript: str,
    metadata: dict | None = None,
    app_config=None,
    media: dict | None = None,
    cuts: list[float] | None = None,
    audio: dict | None = None,
) -> dict:
    """把机器量数 + 关键帧 + 转录文本发给 Gemini 做视觉分析。

    media/cuts/audio 是 probe_media/detect_scene_cuts/analyze_audio_beats
    的实测结果，写进提示词让模型基于硬数分析、分镜与真实切点对齐。
    返回结构化分析 dict。
    """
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
    media = media or {}
    audio = audio or {}
    duration = media.get("duration") or meta.get("duration") or 0
    hard_numbers = [f"精确时长 {duration:.2f} 秒"]
    if media.get("width") and media.get("height"):
        hard_numbers.append(
            f"分辨率 {media['width']}x{media['height']}"
            + (f"（画幅 {media['aspect']}）" if media.get("aspect") else "")
        )
    if media.get("fps"):
        hard_numbers.append(f"帧率 {media['fps']} fps")
    if cuts:
        boundaries = [0.0, *cuts, round(float(duration), 2)]
        shot_ranges = "，".join(
            f"第{index + 1}镜 {start:.2f}-{end:.2f}秒"
            for index, (start, end) in enumerate(
                zip(boundaries, boundaries[1:])
            )
        )
        hard_numbers.append(
            f"真实切镜点（秒）：{cuts}，共 {len(cuts) + 1} 镜：{shot_ranges}。"
            "分镜必须与之严格对齐，start/end 用这些秒数，不要编"
        )
    else:
        hard_numbers.append("未检出切镜点（可能一镜到底或检测失败），分镜 4-10 条")
    if audio.get("estimated_bpm"):
        hard_numbers.append(f"音频节拍约 {audio['estimated_bpm']} BPM")
    if audio.get("beat_peaks"):
        hard_numbers.append(f"音频能量峰值秒数：{audio['beat_peaks']}")
    if audio and not audio.get("has_voice_or_music"):
        hard_numbers.append("音轨基本静音")
    user_text = (
        f"视频标题：{meta.get('title', '')}\n"
        f"作者：{meta.get('author_name', '')}\n"
        "机器量数（实测，分析基于这些硬数，不要改）：\n- "
        + "\n- ".join(hard_numbers)
        + f"\n口播转录（带时间戳，仅供理解结构，不要照搬原文）：\n{transcript or '（无口播或转录为空）'}\n"
        "下面是按镜抽的关键帧，按时间顺序（标注了秒数和所属镜号）：\n"
    )
    contents: list[Any] = [user_text]
    for frame in frames:
        shot_index = frame.get("shot_index")
        shot_label = (
            f"，第 {shot_index + 1} 镜" if isinstance(shot_index, int) else ""
        )
        contents.append(f"第 {frame['timestamp']} 秒画面{shot_label}：")
        contents.append(Image.open(frame["path"]))
    contents.append(_ANALYSIS_SYSTEM_PROMPT)

    try:
        with genai.Client(api_key=api_key) as client:
            response = client.models.generate_content(
                model=model_name,
                contents=contents,
                config=types.GenerateContentConfig(
                    temperature=0.3,
                    # 新 schema 每镜字段更多，4096 容易截断 JSON；
                    # 6144 是保守值，不依赖模型更高的输出上限。
                    max_output_tokens=6144,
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
    if cuts and len(analysis["shots"]) == len(cuts) + 1:
        # 镜数对得上时把 start/end 钉回实测切点，防止模型改秒数。
        boundaries = [0.0, *cuts, round(float(duration), 2)]
        for shot, start, end in zip(
            analysis["shots"], boundaries, boundaries[1:]
        ):
            if isinstance(shot, dict):
                shot["start"] = start
                shot["end"] = end
    return analysis


def analyze_reference_video(
    video_path: str | Path,
    metadata: dict | None = None,
    app_config=None,
    workdir: str | Path | None = None,
) -> dict:
    """分析一条本地参考视频：机器量数 + 按镜抽帧 + 转录 + Gemini 视觉分析。

    返回 {"metadata": ..., "transcript": ..., "analysis": {...},
    "media": probe_media 硬数, "scene_cuts": 切镜点秒数列表,
    "audio": 节拍分析}。量数失败时对应字段为空，分析照常进行。
    原视频和关键帧只放在临时目录，分析完即删，不进入生成素材。
    transcript 仅用于分析展示，复刻文案不照搬原文。
    """
    video_path = Path(video_path)
    if not video_path.is_file():
        raise ViralRemakeError("参考视频文件不存在，请重新上传")
    tmp = Path(workdir) if workdir else Path(tempfile.mkdtemp(prefix="viral_remake_"))
    tmp.mkdir(parents=True, exist_ok=True)
    try:
        media = probe_media(video_path)
        duration = media.get("duration") or probe_duration(video_path)
        meta = dict(metadata or {})
        meta["duration"] = duration
        for key in ("width", "height", "fps"):
            if media.get(key):
                meta[key] = media[key]
        scene_cuts = detect_scene_cuts(video_path, duration)
        audio = analyze_audio_beats(video_path, tmp) if media.get(
            "has_audio", True
        ) else {}
        frames = extract_frames(video_path, tmp, cuts=scene_cuts)
        transcript = transcribe_audio(video_path, tmp)
        analysis = analyze_with_gemini(
            frames,
            transcript,
            meta,
            app_config=app_config,
            media=media,
            cuts=scene_cuts,
            audio=audio,
        )
        return {
            "metadata": meta,
            "transcript": transcript,
            "analysis": analysis,
            "media": media,
            "scene_cuts": scene_cuts,
            "audio": audio,
        }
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
# 复刻提示词包：本地拼装分段生成提示词，不调 LLM、不占生成额度
# ---------------------------------------------------------------------------

_SHOT_TYPE_LABELS = {
    "talking_head_closeup": "真人近景口播",
    "product_demo": "产品演示特写",
    "full_body_motion": "全身动作",
    "multi_cut_montage": "多镜快切混剪",
    "other": "其他",
}

_SHOT_TYPE_GUIDANCE = {
    "talking_head_closeup": (
        "脸占画宽一半以上、直视镜头开口说话；台词逐句说清，嘴形与声音对齐，"
        "停顿处闭嘴；产品举到脸侧时不挡脸，瓶身标签正对镜头。"
    ),
    "product_demo": (
        "产品始终在画面主体位置、标签正对镜头不反光遮挡；手部动作放慢做完整"
        "（拿起、转动、喷洒、放下），手指数量正常，不与瓶身穿模。"
    ),
    "full_body_motion": (
        "全身入画，头顶和脚底都不裁切；动作写强动词和重心移动，实时 1 倍速"
        "无慢放，卡点动作落在节拍峰值秒数上。"
    ),
    "multi_cut_montage": (
        "按标注的切点秒数硬切，不加转场特效；每镜构图和主体位置与标注坐标"
        "一致，切镜前后人物/产品不瞬移。"
    ),
    "other": "按每镜标注的景别、机位和坐标执行，动作时间轴逐秒对齐。",
}

_GENERIC_NEGATIVES = [
    "换脸或五官比例漂移",
    "多手指或手部穿模",
    "瓶身标签乱码或品牌名拼写错",
    "字幕拼写错",
    "数字变焦",
    "慢动作",
    "水印/贴纸/Logo",
]

_IDENTITY_FIELD_LABELS = [
    ("name", "角色"),
    ("role", "定位"),
    ("appearance", "外貌"),
    ("age_range", "年龄段"),
    ("gender_vibe", "气质"),
    ("hair", "发型"),
    ("hairstyle", "发型"),
    ("glasses", "眼镜"),
    ("wardrobe", "穿着"),
    ("outfit", "穿着"),
    ("temperament", "气质"),
    ("skin_texture", "肤质"),
    ("new_face", "五官"),
    ("scene", "场景"),
    ("setting", "场景"),
    ("lighting", "光线"),
    ("camera", "机位"),
    ("positioning", "人设口径"),
]


def _identity_block(persona_card: dict | None, analysis: dict) -> str:
    """拼身份锁定块：有角色卡用角色卡，没有用分析锚点占位。

    这段文字在提示词包每段逐字复用，跨段不改一个字，防止换脸漂移。
    """
    lines = []
    if persona_card:
        seen_labels = set()
        for key, label in _IDENTITY_FIELD_LABELS:
            value = persona_card.get(key)
            if isinstance(value, str) and value.strip() and label not in seen_labels:
                lines.append(f"- {label}：{value.strip()}")
                seen_labels.add(label)
    if not lines:
        anchors: list[str] = []
        for shot in analysis.get("shots") or []:
            for anchor in shot.get("anchors") or []:
                anchor = str(anchor).strip()
                if anchor and anchor not in anchors:
                    anchors.append(anchor)
        lines.append("- 出镜人物：【替换成你自己的形象描述/定妆照，不要用原片人脸】")
        if anchors:
            lines.append(
                "- 恒定锚点（原片拆出的不变细节，换成你的对应细节）："
                + "、".join(anchors[:3])
            )
        lines.append("- 场景/穿着/机位：【按你的拍摄环境填写，全程不变】")
    return "\n".join(lines)


def _allocate_script(script: str, segment_durations: list[float]) -> list[str]:
    """把口播文案按段时长比例分配到每段；无文案返回空串列表。"""
    text = (script or "").strip()
    if not text or not segment_durations:
        return [""] * len(segment_durations)
    sentences = [
        part.strip()
        for part in re.split(r"(?<=[。！？!?\.])\s+|\n+", text)
        if part.strip()
    ] or [text]
    total_duration = sum(segment_durations) or 1.0
    total_chars = sum(len(sentence) for sentence in sentences) or 1
    allocated: list[str] = []
    index = 0
    consumed_chars = 0
    for position, duration in enumerate(segment_durations):
        if position == len(segment_durations) - 1:
            allocated.append(" ".join(sentences[index:]))
            break
        target_chars = total_chars * duration / total_duration
        picked = []
        picked_chars = 0
        while index < len(sentences) and (
            not picked or picked_chars < target_chars
        ):
            picked.append(sentences[index])
            picked_chars += len(sentences[index])
            index += 1
        consumed_chars += picked_chars
        allocated.append(" ".join(picked))
    return allocated


def build_replica_prompt_pack(
    analysis: dict,
    media: dict | None = None,
    audio: dict | None = None,
    product_name: str = "",
    script: str = "",
    persona_card: dict | None = None,
) -> str:
    """本地拼装「复刻提示词包」markdown，贴进视频生成工具按段生成。

    纯本地拼装，不调 LLM：头部硬数 + 首帧卫生检查 + 身份锁定块 +
    每段 ≤10 秒（在镜边界切）的分段提示词 + 生成后检查清单。
    只复刻结构与镜头语言，不抄原片人脸、音乐和原文案。
    """
    analysis = analysis or {}
    media = media or {}
    audio = audio or {}
    shots = [shot for shot in (analysis.get("shots") or []) if isinstance(shot, dict)]
    shot_type = str(analysis.get("shot_type") or "other")
    if shot_type not in _SHOT_TYPE_LABELS:
        shot_type = "other"
    identity = _identity_block(persona_card, analysis)

    # ---- 分段：按镜累积，每段 ≤10 秒，只在镜边界切 ----
    normalized = []
    for shot in shots:
        try:
            start = float(shot.get("start") or 0)
        except (TypeError, ValueError):
            start = 0.0
        try:
            end = float(shot.get("end") or 0)
        except (TypeError, ValueError):
            end = 0.0
        if end <= start:
            end = start + 3.0
        normalized.append((start, end, shot))
    segments: list[list[tuple[float, float, dict]]] = []
    current: list[tuple[float, float, dict]] = []
    current_duration = 0.0
    for item in normalized:
        shot_duration = item[1] - item[0]
        if shot_duration > 10:
            if current:
                segments.append(current)
                current, current_duration = [], 0.0
            segments.append([item])
        elif current and current_duration + shot_duration > 10:
            segments.append(current)
            current, current_duration = [item], shot_duration
        else:
            current.append(item)
            current_duration += shot_duration
    if current:
        segments.append(current)
    segment_durations = [
        sum(end - start for start, end, _ in segment) for segment in segments
    ]
    segment_scripts = _allocate_script(script, segment_durations)

    negatives: list[str] = []
    for item in list(analysis.get("negative_list") or []) + _GENERIC_NEGATIVES:
        item = str(item).strip()
        # 精确重复和包含关系（如“瓶身标签乱码”⊂“瓶身标签乱码或…”）都去重。
        if item and not any(
            item in existing or existing in item for existing in negatives
        ):
            negatives.append(item)
    negative_text = "、".join(negatives)

    bpm = audio.get("estimated_bpm")
    if bpm:
        sound_layer = (
            f"同 BPM（约 {bpm}）纯节拍 + 环境底噪，卡点落在节拍上；"
            "不要写原曲名、不要复刻原曲旋律"
        )
    elif audio.get("has_voice_or_music"):
        sound_layer = "环境底噪 + 与原片同风格的纯节拍（不写原曲名）"
    else:
        sound_layer = "只写环境底噪，明确无配乐（安静片也要写清声音层）"

    # ---- 头部 ----
    hard_numbers = []
    if media.get("width") and media.get("height"):
        hard_numbers.append(
            f"画幅 {media['width']}x{media['height']}"
            + (f"（{media['aspect']}）" if media.get("aspect") else "")
        )
    if media.get("duration"):
        hard_numbers.append(f"原片时长 {media['duration']:.2f} 秒")
    if media.get("fps"):
        hard_numbers.append(f"原片帧率 {media['fps']} fps（生成按工具原生帧率即可）")
    if shots:
        cuts = [f"{start:.2f}" for start, _, _ in normalized[1:]]
        hard_numbers.append(
            f"共 {len(shots)} 镜" + (f"，切点秒数：{', '.join(cuts)}" if cuts else "（一镜到底）")
        )
    if bpm:
        hard_numbers.append(f"音频节拍约 {bpm} BPM")
    if audio.get("beat_peaks"):
        hard_numbers.append(f"节拍峰值秒数：{audio['beat_peaks']}")

    lines = [
        "# 复刻提示词包",
        "",
        f"- 画面形态：{_SHOT_TYPE_LABELS[shot_type]}（{shot_type}）",
    ]
    if product_name.strip():
        lines.append(f"- 产品：{product_name.strip()}")
    if analysis.get("hook"):
        lines.append(f"- 钩子写法（复刻思路，不抄原话）：{analysis['hook']}")
    if analysis.get("structure"):
        lines.append(f"- 整体结构：{analysis['structure']}")
    if hard_numbers:
        lines.append("- 原片硬数（机器实测）：" + "；".join(hard_numbers))
    lines += [
        f"- 本形态生成要点：{_SHOT_TYPE_GUIDANCE[shot_type]}",
        "",
        "## 首帧卫生检查（生成前逐项确认）",
        "",
        "- [ ] 首帧无平台水印、无贴纸、无烧录字幕",
        "- [ ] 首帧睁眼、不糊、不是转场中间帧",
        "- [ ] 参考图文件名纯英文数字下划线（如 first_frame_clean.png）",
        "- [ ] 上传顺序：图在前、文在后",
        "- [ ] 用自己的定妆照/产品图做首帧，不用原片人脸",
        "",
        "## 身份锁定块（每段逐字复用，一个字都不要改）",
        "",
        identity,
        "",
    ]

    # ---- 分段 ----
    if not segments:
        lines += [
            "## 分段提示词",
            "",
            "（分析里没有分镜数据，请先重新分析爆款再生成提示词包。）",
            "",
        ]
    for segment_index, segment in enumerate(segments, start=1):
        duration = segment_durations[segment_index - 1]
        oversize = duration > 10
        lines += [
            f"## 第 {segment_index} 段（{duration:.1f} 秒"
            + ("，单镜超 10 秒：生成前先在动作停顿处拆成两段，"
               "第二段用第一段末帧接续" if oversize else "")
            + "）",
            "",
            "身份锁定块（逐字复用）：",
            identity,
            "",
            f"生成一条 {duration:.1f} 秒、竖屏的写实视频。所有左右方位以观看者视角为准。"
            f"{_SHOT_TYPE_GUIDANCE[shot_type]}",
            "",
        ]
        offset = 0.0
        for start, end, shot in segment:
            shot_duration = end - start
            lines.append(
                f"### 镜（段内 {offset:.1f}-{offset + shot_duration:.1f} 秒，"
                f"对应原片 {start:.1f}-{end:.1f} 秒）"
            )
            for label, key in [
                ("画面", "visual"),
                ("景别", "shot_size"),
                ("机位", "camera"),
                ("构图坐标", "subject_position"),
                ("光线", "lighting"),
                ("动作时间轴（镜内相对秒）", "action_timeline"),
                ("字幕/花字", "on_screen_text"),
            ]:
                value = str(shot.get(key) or "").strip()
                if value:
                    lines.append(f"- {label}：{value}")
            anchors = [str(a).strip() for a in (shot.get("anchors") or []) if str(a).strip()]
            if anchors:
                lines.append("- 恒定锚点（全程不变）：" + "、".join(anchors))
            lines.append("")
            offset += shot_duration
        segment_script = segment_scripts[segment_index - 1]
        lines += [
            "- 对应口播："
            + (segment_script if segment_script else "【填本段台词，或注明无口播】"),
            f"- 声音层：{sound_layer}",
            f"- 负面清单（禁止出现）：{negative_text}",
            "",
        ]

    lines += [
        "## 生成后检查清单",
        "",
        "- [ ] 逐帧查瓶身标签字和字幕拼写，品牌名逐个核对",
        "- [ ] 嘴形与声音对齐，停顿处闭嘴",
        "- [ ] 各段光线、服装、背景统一，人物不换脸",
        "- [ ] 与原片同秒数抽帧对比，只改跑偏的那一维（构图/机位/锚点/动作/光线/卡点），不要推倒重来",
        "",
        "## 合规提醒",
        "",
        "只复刻结构、节奏和镜头语言；不抄原片人脸、声音、音乐和原文案，"
        "产品与台词全部换成自己的。",
    ]
    return "\n".join(lines) + "\n"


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
