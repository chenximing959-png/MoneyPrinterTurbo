"""用 Streamlit Secrets 覆盖内存配置（纯函数，可单测）。

背景：BBA 部署在 Streamlit 免费云，设置页填的 Key 存在服务器本地
config.toml 里，应用重启/重新克隆仓库时会被清掉，Gemini Key 和模型名
随之丢失。而 Streamlit Secrets 存在 Streamlit 平台上（应用设置里填），
重启和更新代码都不丢。所以启动时把 Secrets 里的值覆盖进内存配置，
用户只需在 Secrets 里填最后一次。

本模块只做内存覆盖：不写文件、不调用 save_config。读取 st.secrets
（本地无 secrets 文件时会抛异常）由调用方负责并吞掉异常，本地运行
无副作用。

Secrets 支持两种写法，[bba] 段优先于顶层同名键：

    gemini_api_key = "..."
    gemini_model_name = "gemini-3.5-flash-lite"
    llm_provider = "gemini"
    pexels_api_key = "..."
    pixabay_api_key = "..."

    # 或
    [bba]
    gemini_api_key = "..."
"""

from collections.abc import Mapping

# Secrets 键 -> config.app 键（字符串直写）
_STRING_KEYS = {
    "llm_provider": "llm_provider",
    "gemini_api_key": "gemini_api_key",
    "gemini_model_name": "gemini_model_name",
}

# Secrets 键（单字符串）-> config.app 键（list）
_LIST_KEYS = {
    "pexels_api_key": "pexels_api_keys",
    "pixabay_api_key": "pixabay_api_keys",
}


def _merged_secrets(secrets: Mapping) -> dict:
    """顶层键打底，[bba] 段同名键覆盖。"""
    merged = dict(secrets)
    section = secrets.get("bba")
    if isinstance(section, Mapping):
        merged.update(section)
    return merged


def apply_secrets_overrides(app_config: dict, secrets: Mapping) -> list[str]:
    """把 secrets 里的非空值覆盖进 app_config，返回已覆盖的键名列表。

    空字符串/纯空白不覆盖（避免 Secrets 里留空把已有配置冲掉）；
    pexels_api_key/pixabay_api_key 单字符串转单元素 list，
    若写成 list 则过滤空项后原样写入。
    """
    if not isinstance(secrets, Mapping):
        return []
    merged = _merged_secrets(secrets)
    applied: list[str] = []

    for secret_key, config_key in _STRING_KEYS.items():
        value = merged.get(secret_key)
        if isinstance(value, str) and value.strip():
            app_config[config_key] = value.strip()
            applied.append(config_key)

    for secret_key, config_key in _LIST_KEYS.items():
        value = merged.get(secret_key)
        if isinstance(value, str) and value.strip():
            app_config[config_key] = [value.strip()]
            applied.append(config_key)
        elif isinstance(value, (list, tuple)):
            keys = [str(v).strip() for v in value if str(v).strip()]
            if keys:
                app_config[config_key] = keys
                applied.append(config_key)

    return applied
