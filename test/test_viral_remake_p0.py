"""爆款复刻 P0 本地测试：机器量数 + 按镜抽帧 + 复刻提示词包。

不依赖仓库 venv：把 viral_remake.py 的外部依赖（loguru/requests/app.*）
打桩后直接按文件加载，只测纯本地逻辑 + ffmpeg/ffprobe。
运行：python3 test/test_viral_remake_p0.py
需要本机有 ffmpeg/ffprobe。
"""

import importlib.util
import math
import subprocess
import sys
import tempfile
import types
import wave
from array import array
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load_viral_remake():
    logger = types.SimpleNamespace(
        warning=lambda *a, **k: None,
        info=lambda *a, **k: None,
        exception=lambda *a, **k: None,
    )
    loguru = types.ModuleType("loguru")
    loguru.logger = logger
    sys.modules["loguru"] = loguru
    sys.modules.setdefault("requests", types.ModuleType("requests"))

    app = types.ModuleType("app")
    app_config = types.ModuleType("app.config")
    app_config.config = types.SimpleNamespace(app={})
    app_models = types.ModuleType("app.models")
    llm_provider = types.ModuleType("app.models.llm_provider")
    llm_provider.get_llm_provider = lambda name: None
    app_services = types.ModuleType("app.services")
    llm = types.ModuleType("app.services.llm")
    llm.MIN_SCRIPT_PARAGRAPH_NUMBER = 1
    llm.MAX_SCRIPT_PARAGRAPH_NUMBER = 10
    llm.generate_script = lambda **kwargs: ""
    app_services.llm = llm
    sys.modules.update(
        {
            "app": app,
            "app.config": app_config,
            "app.models": app_models,
            "app.models.llm_provider": llm_provider,
            "app.services": app_services,
            "app.services.llm": llm,
        }
    )
    spec = importlib.util.spec_from_file_location(
        "viral_remake_under_test", ROOT / "app" / "services" / "viral_remake.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_click_wav(path: Path, seconds: float = 6.0, interval: float = 0.5):
    """每 interval 秒一个 50ms 正弦突发，模拟 120 BPM 节拍。"""
    sample_rate = 16000
    samples = array("h", bytes(2 * int(sample_rate * seconds)))
    burst = int(sample_rate * 0.05)
    t = 0.0
    while t < seconds:
        start = int(t * sample_rate)
        for i in range(burst):
            if start + i < len(samples):
                samples[start + i] = int(
                    20000 * math.sin(2 * math.pi * 880 * i / sample_rate)
                )
        t += interval
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(samples.tobytes())


def make_test_video(workdir: Path) -> Path:
    """红 3 秒 + 蓝 3 秒硬切拼接，360x640/30fps，带节拍音轨。"""
    wav_path = workdir / "clicks.wav"
    make_click_wav(wav_path)
    video_path = workdir / "synthetic.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-f", "lavfi", "-i", "color=red:size=360x640:rate=30:duration=3",
            "-f", "lavfi", "-i", "color=blue:size=360x640:rate=30:duration=3",
            "-i", str(wav_path),
            "-filter_complex", "[0:v][1:v]concat=n=2:v=1:a=0[v]",
            "-map", "[v]", "-map", "2:a",
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-shortest",
            str(video_path),
        ],
        check=True,
    )
    return video_path


def main():
    viral = load_viral_remake()
    with tempfile.TemporaryDirectory() as tmp:
        workdir = Path(tmp)
        video = make_test_video(workdir)

        media = viral.probe_media(video)
        print("probe_media:", media)
        assert media["width"] == 360 and media["height"] == 640, media
        assert media["aspect"] == "9:16", media
        assert abs(media["fps"] - 30) < 0.1, media
        assert abs(media["duration"] - 6.0) < 0.2, media
        assert media["has_audio"] is True, media
        assert viral.probe_media(workdir / "nope.mp4") == {}

        cuts = viral.detect_scene_cuts(video, media["duration"])
        print("detect_scene_cuts:", cuts)
        assert len(cuts) == 1 and abs(cuts[0] - 3.0) < 0.2, cuts
        assert viral.detect_scene_cuts(workdir / "nope.mp4", 6.0) == []

        audio = viral.analyze_audio_beats(video, workdir)
        print("analyze_audio_beats:", audio)
        assert audio["has_voice_or_music"] is True, audio
        assert len(audio["beat_peaks"]) >= 6, audio
        assert audio["estimated_bpm"] is not None, audio
        assert abs(audio["estimated_bpm"] - 120) <= 15, audio
        assert viral.analyze_audio_beats(workdir / "nope.mp4", workdir) == {}

        frames = viral.extract_frames(video, workdir, cuts=cuts)
        print("extract_frames(cuts):", [(f["timestamp"], f["shot_index"]) for f in frames])
        assert [f["shot_index"] for f in frames] == [0, 0, 1, 1], frames
        expected = [0.3, 1.5, 3.3, 4.5]
        for frame, want in zip(frames, expected):
            assert abs(frame["timestamp"] - want) < 0.05, frames
            assert Path(frame["path"]).is_file(), frame

        frames_no_cuts = viral.extract_frames(video, workdir)
        print(
            "extract_frames(no cuts):",
            [(f["timestamp"], f["shot_index"]) for f in frames_no_cuts],
        )
        assert [f["timestamp"] for f in frames_no_cuts] == [0, 2, 4], frames_no_cuts
        assert all(f["shot_index"] == 0 for f in frames_no_cuts)

    analysis = {
        "shot_type": "talking_head_closeup",
        "hook": "前2秒先给结论再举瓶",
        "structure": "结论→感受→适合场景→评论问题",
        "negative_list": ["瓶身标签乱码", "产品挡脸"],
        "shots": [
            {
                "start": 0.0, "end": 4.0, "visual": "人物居中开口",
                "shot_size": "近景", "camera": "固定机位，人物自己前倾",
                "subject_position": "头顶约画高5%，脸占画宽约60%",
                "lighting": "头顶暖色筒灯",
                "anchors": ["黑框眼镜", "黑衬衫"],
                "action_timeline": "0-1s开口给结论，1-4s举瓶到脸侧",
                "on_screen_text": "画面下方大号字幕",
            },
            {
                "start": 4.0, "end": 8.0, "visual": "指向瓶身讲感受",
                "shot_size": "近景", "camera": "固定机位",
                "subject_position": "产品在画面右侧约画宽70%处",
                "lighting": "头顶暖色筒灯",
                "anchors": ["黑框眼镜", "领夹麦"],
                "action_timeline": "0-2s食指指向瓶身，2-4s点头",
                "on_screen_text": "画面下方大号字幕",
            },
            {
                "start": 8.0, "end": 13.0, "visual": "放下瓶子留评论问题",
                "shot_size": "中景", "camera": "固定机位，人物后靠",
                "subject_position": "头顶约画高15%",
                "lighting": "头顶暖色筒灯",
                "anchors": ["黑框眼镜", "香水陈列架"],
                "action_timeline": "0-2s放下瓶子，2-5s指下方评论区",
                "on_screen_text": "画面下方大号字幕",
            },
        ],
    }
    persona = {
        "name": "Mingzi",
        "appearance": "亚洲男士，约40岁",
        "glasses": "黑框眼镜",
        "wardrobe": "黑色衬衫，领口别小型领夹麦克风",
        "scene": "木质香水陈列室",
    }
    pack = viral.build_replica_prompt_pack(
        analysis,
        media={"width": 720, "height": 1280, "aspect": "9:16",
               "duration": 13.0, "fps": 30.0},
        audio={"estimated_bpm": 120.0, "beat_peaks": [0.0, 0.5],
               "has_voice_or_music": True},
        product_name="黑兰花香水",
        script="I personally like this one for date night. "
               "On my skin it feels warm and dark. "
               "What do you wear on a first date?",
        persona_card=persona,
    )
    print("---- prompt pack (with persona) ----")
    print(pack)
    assert "首帧卫生检查" in pack
    assert "身份锁定块（每段逐字复用" in pack
    assert pack.count("亚洲男士，约40岁") >= 3, "身份块应在头部+每段复用"
    assert "## 第 1 段（8.0 秒）" in pack and "## 第 2 段（5.0 秒）" in pack
    assert "负面清单" in pack and "瓶身标签乱码" in pack and "多手指" in pack
    assert "120" in pack and "不要写原曲名" in pack
    assert "I personally like" in pack
    assert "生成后检查清单" in pack and "合规提醒" in pack

    pack_no_persona = viral.build_replica_prompt_pack(analysis)
    assert "替换成你自己的形象" in pack_no_persona
    assert "黑框眼镜" in pack_no_persona  # anchors 占位
    assert "【填本段台词" in pack_no_persona

    oversize = {
        "shot_type": "full_body_motion",
        "shots": [{"start": 0.0, "end": 12.0, "visual": "全身舞蹈"}],
    }
    pack_oversize = viral.build_replica_prompt_pack(oversize)
    assert "单镜超 10 秒" in pack_oversize and "末帧接续" in pack_oversize
    assert "脚底都不裁切" in pack_oversize

    print("ALL TESTS PASSED")


if __name__ == "__main__":
    main()
