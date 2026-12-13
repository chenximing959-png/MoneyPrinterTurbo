"""Streamlit Secrets 覆盖逻辑测试（纯函数，不 import Main.py 巨型脚本）。"""

import importlib.util
import os
import unittest
from unittest.mock import MagicMock

# 按文件路径加载纯函数模块：直接 import app.config.secrets_override 会先
# 执行 app/config/__init__.py（拉 loguru 等依赖），本地无依赖环境测不了。
# 线上 Main.py 本来就已 import app.config，无额外开销。
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_spec = importlib.util.spec_from_file_location(
    "secrets_override",
    os.path.join(_ROOT, "app", "config", "secrets_override.py"),
)
_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_module)
apply_secrets_overrides = _module.apply_secrets_overrides


def _base_config():
    return {
        "llm_provider": "",
        "gemini_api_key": "",
        "gemini_model_name": "gemini-3.1-pro-preview",
        "pexels_api_keys": [],
        "pixabay_api_keys": [],
    }


class TestApplySecretsOverrides(unittest.TestCase):
    def test_top_level_keys_override(self):
        app = _base_config()
        applied = apply_secrets_overrides(
            app,
            {
                "llm_provider": "gemini",
                "gemini_api_key": "fake-key-1",
                "gemini_model_name": "gemini-3.5-flash-lite",
            },
        )
        self.assertEqual(app["llm_provider"], "gemini")
        self.assertEqual(app["gemini_api_key"], "fake-key-1")
        self.assertEqual(app["gemini_model_name"], "gemini-3.5-flash-lite")
        self.assertEqual(
            sorted(applied),
            ["gemini_api_key", "gemini_model_name", "llm_provider"],
        )

    def test_bba_section_overrides_and_wins_over_top_level(self):
        app = _base_config()
        apply_secrets_overrides(
            app,
            {
                "gemini_api_key": "top-level-key",
                "bba": {
                    "gemini_api_key": "section-key",
                    "gemini_model_name": "gemini-3.5-flash-lite",
                },
            },
        )
        self.assertEqual(app["gemini_api_key"], "section-key")
        self.assertEqual(app["gemini_model_name"], "gemini-3.5-flash-lite")

    def test_empty_string_does_not_override(self):
        app = _base_config()
        app["gemini_api_key"] = "existing-key"
        applied = apply_secrets_overrides(
            app, {"gemini_api_key": "", "gemini_model_name": "   "}
        )
        self.assertEqual(app["gemini_api_key"], "existing-key")
        self.assertEqual(app["gemini_model_name"], "gemini-3.1-pro-preview")
        self.assertEqual(applied, [])

    def test_single_string_becomes_list(self):
        app = _base_config()
        applied = apply_secrets_overrides(
            app,
            {"pexels_api_key": "pexels-fake", "pixabay_api_key": "pixabay-fake"},
        )
        self.assertEqual(app["pexels_api_keys"], ["pexels-fake"])
        self.assertEqual(app["pixabay_api_keys"], ["pixabay-fake"])
        self.assertEqual(
            sorted(applied), ["pexels_api_keys", "pixabay_api_keys"]
        )

    def test_list_value_filtered(self):
        app = _base_config()
        apply_secrets_overrides(app, {"pexels_api_key": ["k1", "", " k2 "]})
        self.assertEqual(app["pexels_api_keys"], ["k1", "k2"])

    def test_non_mapping_secrets_noop(self):
        app = _base_config()
        self.assertEqual(apply_secrets_overrides(app, None), [])
        self.assertEqual(app, _base_config())

    def test_missing_secrets_exception_swallowed(self):
        """模拟 Main.py 的调用方式：st.secrets 抛异常时不报错、不改配置。"""

        class FakeSecretNotFound(Exception):
            pass

        fake_st = MagicMock()
        type(fake_st).secrets = property(
            lambda self: (_ for _ in ()).throw(FakeSecretNotFound())
        )
        app = _base_config()

        def apply_like_main():
            try:
                secrets = dict(fake_st.secrets)
            except Exception:
                return []
            return apply_secrets_overrides(app, secrets)

        self.assertEqual(apply_like_main(), [])
        self.assertEqual(app, _base_config())


if __name__ == "__main__":
    unittest.main()
