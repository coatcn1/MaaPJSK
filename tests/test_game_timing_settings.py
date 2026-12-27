from dataclasses import asdict
import json
from pathlib import Path
import os
import tempfile
import unittest
from unittest.mock import patch

from project_sekai.performance_settings import PerformanceSettings, migrate_settings


class GameTimingSettingsTests(unittest.TestCase):
    def test_tap_feedback_is_native_only_and_validates_saved_amplitude(self):
        from agent.solo_live import tap_feedback_options
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "settings.json"
            values = asdict(PerformanceSettings(engine="native"))
            path.write_text(json.dumps(values), encoding="utf-8")
            settings = PerformanceSettings.load(path)
            self.assertEqual(settings.tap_feedback_initial_step_ms, 45)
            self.assertEqual(tap_feedback_options(settings), {})
            for step in (30, 36, 45):
                for engine in ("native", "legacy"):
                    values.update(engine=engine, tap_feedback_enabled=True, tap_feedback_initial_step_ms=step)
                    path.write_text(json.dumps(values), encoding="utf-8")
                    self.assertEqual(tap_feedback_options(PerformanceSettings.load(path)),
                                     {"tap_feedback_initial_step_ms": step} if engine == "native" else {})
            for key, invalid in (("tap_feedback_enabled", 1), ("tap_feedback_enabled", "false"),
                                 ("tap_feedback_initial_step_ms", 29), ("tap_feedback_initial_step_ms", 46),
                                 ("tap_feedback_initial_step_ms", "45"), ("tap_feedback_initial_step_ms", 45.0),
                                 ("tap_feedback_initial_step_ms", True)):
                path.write_text(json.dumps({**values, key: invalid}), encoding="utf-8")
                with self.subTest(key=key, value=invalid), self.assertRaisesRegex(ValueError, "判定反馈"):
                    PerformanceSettings.load(path)

    def test_cli_temporary_override_validates_retry_without_writing_user_settings(self):
        from agent.solo_live import load_performance
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / 'config/performance-settings.json'
            path.parent.mkdir()
            original = json.dumps(asdict(PerformanceSettings()))
            path.write_text(original, encoding='utf-8')
            for count in (True, '1', -1, 100):
                values = {**asdict(PerformanceSettings(bonus_consumption=0)), 'play_failure_retry_count': count}
                with self.subTest(count=count), patch.dict(os.environ, {'MAAPJSK_TEST_PERFORMANCE_JSON': json.dumps(values)}), self.assertRaisesRegex(ValueError, '失败重试'):
                    load_performance(root)
            legacy = {**asdict(PerformanceSettings(engine="native", bonus_consumption=0)), "cooperative_game_timing_feedback": True}
            del legacy["tap_feedback_enabled"]
            with patch.dict(os.environ, {"MAAPJSK_TEST_PERFORMANCE_JSON": json.dumps(legacy)}):
                self.assertTrue(load_performance(root).tap_feedback_enabled)
            self.assertEqual(path.read_text(encoding='utf-8'), original)

    def test_failure_retry_defaults_off_and_old_settings_remain_unchanged(self):
        self.assertEqual(PerformanceSettings().play_failure_retry_count, 0)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'settings.json'
            values = asdict(PerformanceSettings(touch_offset_ms=-51, bonus_consumption=5))
            values.pop('play_failure_retry_count')
            path.write_text(json.dumps(values), encoding='utf-8')
            before = path.read_bytes()
            loaded = PerformanceSettings.load(path)
            self.assertEqual(loaded.play_failure_retry_count, 0)
            self.assertEqual((loaded.touch_offset_ms, loaded.bonus_consumption), (-51, 5))
            self.assertEqual(path.read_bytes(), before)

    def test_failure_retry_count_round_trips_and_rejects_invalid_json_types(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'settings.json'
            for value in (0, 1, 99):
                with self.subTest(value=value):
                    values = asdict(PerformanceSettings())
                    values['play_failure_retry_count'] = value
                    path.write_text(json.dumps(values), encoding='utf-8')
                    self.assertEqual(PerformanceSettings.load(path).play_failure_retry_count, value)
            for value in (-1, 100, True, False, 1., '1', None, [], {}):
                with self.subTest(value=value):
                    values = asdict(PerformanceSettings())
                    values['play_failure_retry_count'] = value
                    path.write_text(json.dumps(values), encoding='utf-8')
                    with self.assertRaisesRegex(ValueError, '失败重试'):
                        PerformanceSettings.load(path)

    def test_new_settings_and_missing_config_keep_feedback_off(self):
        self.assertIs(PerformanceSettings().tap_feedback_enabled, False)
        with tempfile.TemporaryDirectory() as directory:
            self.assertIs(PerformanceSettings.load(Path(directory) / "missing.json").tap_feedback_enabled, False)

    def test_old_schema_one_config_loads_without_changing_user_values_or_file(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "config/performance-settings.json"
            path.parent.mkdir()
            values = asdict(PerformanceSettings(engine="native", touch_offset_ms=-51, bonus_consumption=5,
                                               use_calibration_profile=False))
            del values["tap_feedback_enabled"], values["tap_feedback_initial_step_ms"]
            path.write_text(json.dumps(values), encoding="utf-8")
            before = path.read_bytes()
            settings = PerformanceSettings.load(path)
            self.assertIs(settings.tap_feedback_enabled, False)
            self.assertEqual((settings.engine, settings.touch_offset_ms, settings.bonus_consumption,
                              settings.use_calibration_profile, settings.schema_version), ("native", -51, 5, False, 1))
            migrate_settings(root)
            self.assertEqual(path.read_bytes(), before)

    def test_upgrade_replaces_legacy_key_and_preserves_explicit_choices_and_extensions(self):
        from agent.solo_live import tap_feedback_options
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "config/performance-settings.json"
            path.parent.mkdir()
            base = asdict(PerformanceSettings(engine="native", touch_offset_ms=-51, bonus_consumption=5,
                                             play_failure_retry_count=5, use_calibration_profile=False))
            del base["tap_feedback_enabled"], base["tap_feedback_initial_step_ms"]
            base["unknown_extension"] = {"choice": 4}
            for old, new, step, effective in ((True, None, None, True), (False, None, None, False),
                                               (True, False, 36, False), (False, True, 30, True)):
                with self.subTest(old=old, new=new):
                    values = {**base, "cooperative_game_timing_feedback": old}
                    if new is not None:
                        values.update(tap_feedback_enabled=new, tap_feedback_initial_step_ms=step)
                    path.write_text(json.dumps(values), encoding="utf-8")
                    before = path.read_bytes()
                    loaded = PerformanceSettings.load(path)
                    self.assertEqual(tap_feedback_options(loaded), {"tap_feedback_initial_step_ms": step or 45} if effective else {})
                    self.assertEqual(path.read_bytes(), before)
                    migrate_settings(root)
                    expected = {**base, "tap_feedback_enabled": effective, "tap_feedback_initial_step_ms": step or 45}
                    self.assertEqual(json.loads(path.read_bytes()), expected)
                    with patch("project_sekai.performance_settings._write_json") as write:
                        migrate_settings(root)
                        write.assert_not_called()

    def test_feedback_switch_rejects_non_boolean_json_types(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "config/performance-settings.json"
            path.parent.mkdir()
            for value in (0, 1, "true", "false", None, [], {}):
                with self.subTest(value=value):
                    values = asdict(PerformanceSettings())
                    del values["tap_feedback_enabled"]
                    values["cooperative_game_timing_feedback"] = value
                    path.write_text(json.dumps(values), encoding="utf-8")
                    before = path.read_bytes()
                    with self.assertRaisesRegex(ValueError, "开关必须为布尔值"):
                        migrate_settings(root)
                    self.assertEqual(path.read_bytes(), before)

    def test_new_settings_use_native_without_requiring_calibration(self):
        with tempfile.TemporaryDirectory() as directory:
            settings = PerformanceSettings.load(Path(directory) / "settings.json")
            self.assertEqual(settings.engine, "native")
            self.assertFalse(settings.use_calibration_profile)

    def test_legacy_engine_preserves_switch_for_a_future_native_task(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "settings.json"
            path.write_text(json.dumps(asdict(PerformanceSettings(engine="legacy", tap_feedback_enabled=True))), encoding="utf-8")
            loaded = PerformanceSettings.load(path)
            self.assertEqual(loaded.engine, "legacy")
            self.assertIs(loaded.tap_feedback_enabled, True)


if __name__ == "__main__":
    unittest.main()
