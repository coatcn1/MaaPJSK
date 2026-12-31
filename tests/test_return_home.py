import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2

from agent import return_home
from project_sekai.game_login import GameLogin
from project_sekai.navigator import Navigator
from project_sekai.ocr import LineOcr


ROOT = Path(__file__).resolve().parents[1]


class ReturnHomeTests(unittest.TestCase):
    def test_entry_registration_and_deployment(self):
        entry = json.loads((ROOT / "interface.json").read_text(encoding="utf-8"))["task"][1]
        self.assertEqual((entry["entry"], entry["default_check"]), ("ReturnHome", False))
        pipeline = json.loads((ROOT / "resource/pipeline/return_home.json").read_text(encoding="utf-8"))
        self.assertEqual(pipeline[entry["entry"]]["custom_action"], "ProjectSekaiReturnHome")
        self.assertIn("ReturnHomeLog", pipeline)
        self.assertIn("import return_home", (ROOT / "agent/server.py").read_text(encoding="utf-8"))
        self.assertIn(r"agent\return_home.py", (ROOT / "scripts/launch-mfa.ps1").read_text(encoding="utf-8-sig"))

    def test_requires_actual_home_and_honors_stop(self):
        context = SimpleNamespace(tasker=SimpleNamespace(stopping=False))
        action = return_home.ProjectSekaiReturnHome()
        with patch.object(return_home, "load_policy"), patch.object(return_home, "login_at_task_start") as run:
            for phase in ("already_running", "home_confirmed"):
                run.return_value = {"phase": phase, "completed": True}
                self.assertEqual(action.run(context, None), phase == "home_confirmed")
                self.assertTrue(run.call_args.kwargs["return_home"])
            context.tasker.stopping = True
            self.assertFalse(action.run(context, None))
            self.assertEqual(run.call_count, 2)

    def test_local_menu_and_login_replay(self):
        local = ROOT / ".local"
        config = local / "mfa-generic/config/maapjsk-templates.json"
        files = [local / f"captures/{name}.png" for name in ("prepare", "song_select", "live_menu", "home")]
        if not config.exists() or not all(f.exists() for f in files):
            self.skipTest("本机菜单回放帧未保留")
        frames = [cv2.imread(str(f)) for f in files]
        device = Mock()
        device.shell.side_effect = lambda command: ("Physical density: 240" if command == "wm density"
                                                   else "mCurrentFocus=com.sega.pjsekai/.Main")
        device.screenshot.side_effect = lambda: frames[device.checked_back.call_count]
        clock = SimpleNamespace(now=0.)
        with tempfile.TemporaryDirectory() as directory:
            login = GameLogin(device, Navigator(device, config), directory, clock=lambda: clock.now,
                              sleeper=lambda duration: setattr(clock, "now", clock.now + duration),
                              ocr=LineOcr(ROOT / "resource/models/song_title_ocr"), startup=True)
            result = login.run(return_home=True)
            self.assertEqual([a["page"] for a in result["recovery_actions"]], ["prepare", "song_select", "live_menu"])
            self.assertEqual(result["phase"], "home_confirmed")
            device.preflight.assert_called_once()
            device.tap.assert_not_called()
            device.checked_shell.assert_not_called()
            for frame in frames:
                self.assertFalse(login.known_tips(frame))
            for path in (local / "mfa-generic/debug/game-login-runs").glob("20261229-092057-*/last-frame.png"):
                self.assertTrue(login.known_tips(cv2.imread(str(path))))
