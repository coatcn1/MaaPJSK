import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(shutil.which("powershell"), "需要 PowerShell 检查部署进程门禁")
class MfaLaunchTests(unittest.TestCase):
    @unittest.skipUnless(sys.platform == "win32", "需要 Windows Agent 入口")
    def test_agent_registers_mysekai_without_wmi_and_restores_imports(self):
        probe = """import runpy, sys
from pathlib import Path
server = Path(sys.argv[1])
sys.path.insert(0, str(server.parent))
sys.modules.pop('platform', None)
sys.modules.pop('_wmi', None)
class BlockWmi:
    def find_spec(self, name, *args):
        if name == '_wmi':
            raise AssertionError('尝试访问 WMI')
sys.meta_path.insert(0, BlockWmi())
loaded = runpy.run_path(str(server), run_name='agent_probe')
import platform
assert platform.system() == 'Windows'
assert platform.machine()
assert '_wmi' not in sys.modules
assert 'mysekai' in loaded
"""
        with tempfile.TemporaryDirectory() as cwd:
            result = subprocess.run([sys.executable, "-B", "-X", "utf8", "-c", probe,
                                     str(ROOT / "agent/server.py")], cwd=cwd,
                                    capture_output=True, encoding="utf-8", timeout=20)
        self.assertEqual(result.returncode, 0, result.stderr)

    def probe_launch_environment(self, easing=None, hidden_chain=None, trace_contacts=None, *, title_gray=None,
                                 gold_pair=None, single_follower=None, blue_context=None, standalone_flick=None,
                                 shared_cover=None, tap_fit=None, flick_chord=None, horizon=None, wait_recovery=None,
                                 portable=False, direct_agent=False, visual_clock=False, visual_env=None):
        probe = """import json
from types import SimpleNamespace
from project_sekai import sus_chart, chart_player, calibration, native_engine
from project_sekai.song_identity import SongMatcher
assert calibration.START_ANCHOR_VERSION == chart_player.START_ANCHOR_VERSION
assert calibration.TOUCH_PLAN_VERSION == chart_player.TOUCH_PLAN_VERSION
chart = sus_chart.parse_sus('#REQUEST "ticks_per_beat 480"\\n#00002:4\\n#BPM01:120\\n#00008:01\\n#00017:12\\n#00057:22\\n#00157:0015')
matcher = SongMatcher(SimpleNamespace(songs={}), None)
print(json.dumps({'easing': sus_chart.SUS_EASING_DIRECTION_GUARD,
                  'wait_recovery': native_engine.WAIT_RECOVERY,
                  'visual_clock': native_engine.VISUAL_CLOCK,
                  'hidden_chain': sus_chart.NONJUDGEMENT_SLIDE_GUARD,
                  'trace_contacts': chart_player.TRACE_CONTACT_CHAIN_GUARD,
                  'title_gray': matcher.cooperative_title_grayscale,
                  'shared_cover': matcher.shared_cover_opening_identity,
                  'start_anchor_version': chart_player.START_ANCHOR_VERSION,
                  'version': chart_player.TOUCH_PLAN_VERSION, 'flick': chart.first.flick,
                  'gesture_count': len(chart.gestures)}))
"""
        script = r"""[Console]::OutputEncoding = New-Object System.Text.UTF8Encoding
$ErrorActionPreference = 'Stop'
$StageOnly = $false
$VisualClock = PJSK_VISUAL_CLOCK
$projectRoot = 'PJSK_PROJECT_ROOT'
$packageRoot = $projectRoot
$targetRoot = Join-Path $projectRoot '.local/mfa-generic'
$targetExe = Join-Path $targetRoot 'MFAAvalonia.exe'
$Python = 'PJSK_PYTHON'
$pjskProbe = 'PJSK_PROBE'
# 以实际入口环境启动 Python 探针，跳过部署、解包和真实窗口。
function Start-Process {
    param($FilePath, $WorkingDirectory, $WindowStyle)
    $pjskProbe | & $Python -B -X utf8 -
    if ($LASTEXITCODE -ne 0) { throw '启动环境探针失败' }
}
$pjskAst = [System.Management.Automation.Language.Parser]::ParseFile('PJSK_SCRIPT_PATH', [ref]$null, [ref]$null)
$statements = @($pjskAst.EndBlock.Statements)
if ($statements[-1].Extent.Text -notmatch '^Start-Process ') { throw '未找到窗口启动边界' }
if (PJSK_PORTABLE) {
    $begin = @($statements | Where-Object { $_.Extent.Text -match '^\$env:PYTHONUTF8 =' })
    $end = @($statements | Where-Object { $_.Extent.Text -eq 'Push-Location -LiteralPath $packageRoot' })
    if ($begin.Count -ne 1 -or $end.Count -ne 1) { throw '未找到便携环境设置边界' }
    $launch = @($statements | Where-Object {
        $_.Extent.StartOffset -ge $begin[0].Extent.StartOffset -and $_.Extent.EndOffset -lt $end[0].Extent.StartOffset
    }) + $statements[-1]
} else {
    $stage = @($statements | Where-Object { $_.Extent.Text -eq 'if ($StageOnly) { return }' })
    if ($stage.Count -ne 1) { throw '未找到纯部署出口' }
    $launch = @($statements | Where-Object { $_.Extent.StartOffset -gt $stage[0].Extent.EndOffset })
}
& ([scriptblock]::Create(($launch | ForEach-Object { $_.Extent.Text }) -join [Environment]::NewLine))
"""
        launch_name = "start-release.ps1" if portable else "launch-mfa.ps1"
        for name, value in {
            "PJSK_PROJECT_ROOT": str(ROOT), "PJSK_PYTHON": sys.executable,
            "PJSK_PROBE": probe, "PJSK_SCRIPT_PATH": str(ROOT / "scripts" / launch_name),
            "PJSK_PORTABLE": "$true" if portable else "$false",
            "PJSK_VISUAL_CLOCK": "$true" if visual_clock else "$false",
        }.items():
            script = script.replace(name, value.replace("'", "''"))
        env = {key: value for key, value in os.environ.items() if not key.startswith("MAAPJSK_")}
        for name, value in (("MAAPJSK_SUS_EASING_DIRECTION_GUARD", easing),
                            ("MAAPJSK_NONJUDGEMENT_SLIDE_GUARD", hidden_chain),
                            ("MAAPJSK_TRACE_CONTACT_CHAIN_GUARD", trace_contacts),
                            ("MAAPJSK_COOPERATIVE_TITLE_GRAYSCALE", title_gray),
                            ("MAAPJSK_GOLD_TAP_PAIR_GUARD", gold_pair),
                            ("MAAPJSK_GOLD_TAP_SINGLE_FOLLOWER_GUARD", single_follower),
                            ("MAAPJSK_GOLD_TAP_BLUE_CONTEXT_GUARD", blue_context),
                            ("MAAPJSK_SHARED_COVER_OPENING_IDENTITY", shared_cover),
                            ("MAAPJSK_STANDALONE_FLICK_GUARD", standalone_flick),
                            ("MAAPJSK_TAP_FIT_OUTLIER_GUARD", tap_fit),
                            ("MAAPJSK_FLICK_CHORD_FIT_GUARD", flick_chord),
                            ("MAAPJSK_ANCHOR_HORIZON_GUARD", horizon),
                            ("MAAPJSK_NATIVE_WAIT_RECOVERY", wait_recovery),
                            ("MAAPJSK_NATIVE_VISUAL_CLOCK", visual_env)):
            if value is not None:
                env[name] = value
        if direct_agent:
            # 模拟直接启动 EXE 时的干净环境。执行真实注册路径，不启动服务或连接设备。
            entry = """import runpy, sys
from pathlib import Path
server = Path(sys.argv[1])
sys.path.insert(0, str(server.parent))
runpy.run_path(str(server), run_name="agent_probe")
"""
            with tempfile.TemporaryDirectory() as cwd:
                result = subprocess.run([sys.executable, "-B", "-X", "utf8", "-c", entry + probe,
                                         str(ROOT / "agent/server.py")], cwd=cwd,
                                        env=env, capture_output=True, encoding="utf-8", timeout=20)
        else:
            result = subprocess.run(["powershell", "-NoProfile", "-Command", script], cwd=ROOT,
                                    env=env, capture_output=True, encoding="utf-8", timeout=20)
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(result.stdout.splitlines()[-1])

    def test_normal_launcher_enables_verified_defaults_without_parameters(self):
        self.assertEqual(self.probe_launch_environment(),
                         {"easing": True, "hidden_chain": True, "trace_contacts": True, "title_gray": True,
                          "shared_cover": True, "start_anchor_version": 151, "version": 178, "flick": 0,
                          "gesture_count": 2, "wait_recovery": True, "visual_clock": True})

    def test_development_visual_clock_can_roll_back_independently_and_keeps_old_switch(self):
        expected = self.probe_launch_environment()
        self.assertEqual(self.probe_launch_environment(visual_env="0"), dict(expected, visual_clock=False))
        self.assertEqual(self.probe_launch_environment(visual_clock=True), expected)
        self.assertEqual(self.probe_launch_environment(visual_clock=True, visual_env="0"), expected)

    def test_development_wait_recovery_can_roll_back_independently(self):
        expected = self.probe_launch_environment()
        self.assertEqual(self.probe_launch_environment(wait_recovery="0"), dict(expected, wait_recovery=False))

    def test_launcher_preserves_explicit_independent_rollbacks(self):
        for easing, hidden_chain, version in (("0", None, 170), (None, "0", 172), ("0", "0", 164)):
            with self.subTest(easing=easing, hidden_chain=hidden_chain):
                result = self.probe_launch_environment(easing, hidden_chain)
                self.assertEqual((result["easing"], result["hidden_chain"], result["version"], result["flick"]),
                                 (easing != "0", hidden_chain != "0", version, 2 if easing == "0" else 0))

    def test_trace_contacts_can_roll_back_without_disabling_sus_repairs(self):
        result = self.probe_launch_environment(trace_contacts="0")
        self.assertEqual((result["easing"], result["hidden_chain"], result["trace_contacts"], result["version"]),
                         (True, True, False, 146))

    def test_standalone_flick_rolls_back_without_disabling_other_repairs(self):
        disabled = self.probe_launch_environment(standalone_flick="0")
        self.assertEqual((disabled["version"], disabled["gesture_count"]), (50, 1))
        self.assertEqual(self.probe_launch_environment(standalone_flick="1")["version"], 178)

    def test_opening_repairs_have_independent_rollbacks(self):
        grayscale_off = self.probe_launch_environment(title_gray="0")
        self.assertFalse(grayscale_off["title_gray"])
        self.assertTrue(grayscale_off["shared_cover"])
        self.assertFalse(self.probe_launch_environment(shared_cover="0")["shared_cover"])
        self.assertEqual(grayscale_off["start_anchor_version"], 151)
        self.assertEqual(self.probe_launch_environment(horizon="0")["start_anchor_version"], 87)
        self.assertEqual(self.probe_launch_environment(flick_chord="0")["start_anchor_version"], 121)
        self.assertEqual(self.probe_launch_environment(blue_context="0")["start_anchor_version"], 130)
        self.assertEqual(self.probe_launch_environment(single_follower="0")["start_anchor_version"], 150)
        self.assertEqual(self.probe_launch_environment(tap_fit="0")["start_anchor_version"], 145)
        pair_off = self.probe_launch_environment(gold_pair="0")
        self.assertTrue(pair_off["title_gray"])
        self.assertEqual(pair_off["start_anchor_version"], 149)
        self.assertEqual((grayscale_off["version"], pair_off["version"]), (178, 178))

    def test_direct_agent_matches_verified_plan_before_task_imports(self):
        self.assertEqual(self.probe_launch_environment(direct_agent=True),
                         self.probe_launch_environment(wait_recovery="0", visual_env="0"))
        self.assertEqual(self.probe_launch_environment(direct_agent=True, wait_recovery="1", visual_env="1"),
                         self.probe_launch_environment())

    def test_invalid_defaults_stop_both_entries_before_registration(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "agent").mkdir()
            (root / "scripts").mkdir()
            server = root / "agent/server.py"
            launcher = root / "scripts/live-launch-defaults.ps1"
            shutil.copyfile(ROOT / "agent/server.py", server)
            shutil.copyfile(ROOT / "scripts/live-launch-defaults.ps1", launcher)
            for content in ("", "MAAPJSK_STANDALONE_FLICK_GUARD\nPATH\n"):
                (root / "scripts/live-launch-defaults.txt").write_text(content, encoding="utf-8")
                commands = ([sys.executable, "-B", "-X", "utf8", str(server)],
                            ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(launcher)])
                for command in commands:
                    with self.subTest(content=content, command=command[0]):
                        result = subprocess.run(command, cwd=root, capture_output=True, timeout=20)
                        self.assertNotEqual(result.returncode, 0)
                        if command[0] == sys.executable:
                            self.assertIn("演出默认项清单无效", result.stderr.decode("utf-8"))

    def test_portable_launcher_matches_development_defaults_and_rollbacks(self):
        self.assertEqual(self.probe_launch_environment(portable=True),
                         self.probe_launch_environment(wait_recovery="0", visual_env="0"))
        for override in ("easing", "hidden_chain", "trace_contacts", "standalone_flick", "gold_pair",
                         "single_follower", "blue_context", "title_gray", "shared_cover", "tap_fit", "flick_chord",
                         "horizon"):
            with self.subTest(override=override):
                flags = {override: "0"}
                expected = self.probe_launch_environment(wait_recovery="0", visual_env="0", **flags)
                self.assertEqual(self.probe_launch_environment(portable=True, **flags), expected)
                self.assertEqual(self.probe_launch_environment(direct_agent=True, **flags), expected)

    def check_guard(self, stage_only, processes, *, guard=None):
        script = r"""[Console]::OutputEncoding = New-Object System.Text.UTF8Encoding
$ErrorActionPreference = 'Stop'
$targetRoot = 'D:\TestWorkspace\MaaPJSK\.local\mfa-generic'
$projectRoot = 'PJSK_PROJECT_ROOT'
$StageOnly = PJSK_STAGE_ONLY
$pjskFakeProcesses = ConvertFrom-Json -InputObject 'PJSK_FAKE_PROCESSES'
function Get-Process { return $pjskFakeProcesses }
$pjskAst = [System.Management.Automation.Language.Parser]::ParseFile('PJSK_SCRIPT_PATH', [ref]$null, [ref]$null)
$pjskGuards = @($pjskAst.EndBlock.Statements | Where-Object {
    $_.Extent.Text -match 'Get-Process|\$mfaProcesses|otherProcesses.Count|current.Count'
})
if ($pjskGuards.Count -lt 3) { throw '没有找到实际启动脚本的进程门禁' }
$pjskCode = ($pjskGuards | ForEach-Object { $_.Extent.Text }) -join "`n"
try {
    & ([scriptblock]::Create($pjskCode)) | Out-Null
    @{allowed=$true; error=$null} | ConvertTo-Json -Compress
} catch {
    @{allowed=$false; error=$_.Exception.Message} | ConvertTo-Json -Compress
}
"""
        script = script.replace("PJSK_STAGE_ONLY", "$true" if stage_only else "$false")
        script = script.replace("PJSK_FAKE_PROCESSES", json.dumps(processes).replace("'", "''"))
        script = script.replace("PJSK_SCRIPT_PATH", str(ROOT / "scripts/launch-mfa.ps1").replace("'", "''"))
        with tempfile.TemporaryDirectory() as directory:
            script = script.replace("PJSK_PROJECT_ROOT", directory.replace("'", "''"))
            if guard:
                import hashlib
                root = Path(directory) / ".local/chart-settings"
                root.mkdir(parents=True)
                (root / "MFAAvalonia.Core.dll").write_bytes(b"fixture")
                digest = hashlib.sha256(b"fixture" if guard == "valid" else b"changed").hexdigest()
                (root / "compatibility.json").write_text(json.dumps({"device_guard_core_sha256": digest}))
            # Python 可能继承 pwsh 7 的模块搜索路径，Windows PowerShell 需加载自己的 Get-FileHash。
            env = {k: v for k, v in os.environ.items() if k.lower() != "psmodulepath"}
            result = subprocess.run(["powershell", "-NoProfile", "-Command", script],
                                    capture_output=True, encoding="utf-8", timeout=20, env=env)
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(result.stdout.splitlines()[-1])

    def foreign_process(self):
        return {"Id": 321, "ProcessName": "MaaBanGDream", "Path": r"D:\OtherWorkspace\MFA\MaaBanGDream.exe"}

    def own_process(self):
        return {"Id": 123, "ProcessName": "MFAAvalonia",
                "Path": r"D:\TestWorkspace\MaaPJSK\.local\mfa-generic\MFAAvalonia.exe"}

    def test_unreadable_mfa_path_stops_staging_but_other_processes_are_ignored(self):
        other = {"Id": 321, "ProcessName": "unrelated", "Path": None}
        self.assertTrue(self.check_guard(False, [other])["allowed"])
        result = self.check_guard(True, [dict(self.own_process(), Path=None)])
        self.assertFalse(result["allowed"])
        self.assertIn("无法核实 MFA 实例路径", result["error"])

    def test_stage_only_allows_other_project_mfa(self):
        self.assertTrue(self.check_guard(True, [self.foreign_process()])["allowed"])

    def test_stage_only_rejects_own_runtime_even_when_other_project_is_present(self):
        result = self.check_guard(True, [self.foreign_process(), self.own_process()])
        self.assertFalse(result["allowed"])
        self.assertIn("MaaPJSK 的 MFA 已运行", result["error"])

    def test_launch_requires_patched_core_for_coexistence(self):
        result = self.check_guard(False, [self.foreign_process()])
        self.assertFalse(result["allowed"])
        self.assertIn("其他 MFA 实例正在运行", result["error"])
        self.assertFalse(self.check_guard(False, [self.foreign_process()], guard="changed")["allowed"])
        self.assertTrue(self.check_guard(False, [self.foreign_process()], guard="valid")["allowed"])

    def test_closed_runtime_allows_staging_and_launch(self):
        self.assertTrue(self.check_guard(True, [])["allowed"])
        self.assertTrue(self.check_guard(False, [])["allowed"])


if __name__ == "__main__":
    unittest.main()
