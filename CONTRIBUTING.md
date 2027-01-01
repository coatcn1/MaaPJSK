# 开发与贡献

修改前阅读 [AGENTS.md](AGENTS.md) 和相关模块说明，检查工作树并保留已有改动。需要追溯行为时查[更新记录](CHANGELOG.md)。使用方法见[使用指南](docs/usage.md)。

## 运行环境

- Python 使用工作区上级 `.tools/Miniconda3/envs/maabangdream/python.exe`，固定 CPython 3.12 x64，不临时切换系统 Python。
- MaaFramework Python Binding 固定 `maafw==5.10.2`，通用 MFAAvalonia 固定 v2.12.0。
- Native 使用 pybind11 与 Zig；MFA 页面构建需要 .NET 10 SDK。
- 固定依赖组合见 [runtime-compatibility.json](runtime-compatibility.json)。

在仓库根目录准备依赖：

```powershell
$pjskPython = Join-Path (Split-Path -Parent (Get-Location).Path) '.tools/Miniconda3/envs/maabangdream/python.exe'
& $pjskPython -m pip install -r requirements.txt
& $pjskPython scripts/setup-song-ocr.py
```

首次克隆还需要准备本机模板：截图放在 `.local/captures/`，按 [模板清单示例](examples/template-manifest.json) 生成 `.local/config.json` 和模板。公开仓库不附游戏完整截图、识别模板、下载曲库或本机配置。

```powershell
& $pjskPython scripts/build_templates.py
```

## 构建

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/build-native.ps1 -Python $pjskPython
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/build-chart-settings.ps1
```

设置页和通知样式从固定 MFA 标签导出到本项目 `.local/` 后应用覆盖，不修改相邻 MaaBanGDream 或其定制 MFA。构建器保留第三方许可证并检查原始库的兼容性哈希；升级固定 MFA 版本须重新确认，不能直接覆盖官方 DLL。

minitouch 和 MaaBanGDream 复用组件的来源及许可证分别见 [minitouch](project_sekai/native/vendor/minitouch/) 和 [MaaBanGDream](third_party/maabangdream/)。修改或升级时保留来源与校验依据。

可选紧凑通知样式的构建方式：

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/build-compact-toasts.ps1 -MfaSource "<MFA源码目录>" -RuntimeSource "<通用MFA目录>"
```

构建产物位于 `.local/compact-toasts/`；移走该目录的 `SukiUI.dll` 后重新部署可恢复通用 MFA 样式。页面及任务防息屏说明见 [MFA 页面开发说明](mfa-chart-ui/README.md)。

### 广告动态页面读取工具

开发机可用 JDK 21、Android 35 的 `android.jar` 和 D8 8.11.18 构建[广告奖励](docs/ad-rewards.md)的只读工具。已验证的 D8 来自 Android Gradle Plugin 的 `builder-8.11.1.jar`。将下列路径替换为本机位置。

```powershell
& $pjskPython -X utf8 scripts/build-ad-window.py --android-jar "<Android 35 目录>\android.jar" --d8-jar "<构建工具目录>\builder-8.11.1.jar"
```

构建器核对 `project_sekai/ad_android.py` 中的 SHA256 后才替换 `resource/ad-window.dex`。源码和构建命令纳入版本管理，生成文件不提交。开发部署随 resource 复制，打包时如有该工具则另行校验并纳入完整包和更新包。运行端无需安装 Java。缺少工具时仍能使用原有控件读取流程。

## 固定启动入口

从任意目录使用同一条命令：

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File "<项目完整路径>\scripts\launch-mfa.ps1"
```

脚本定位自己的仓库，部署到 `.local/mfa-generic/` 后打开 MFA，不自动开始任务。默认读取工作区上级 `.tools/MFAAvalonia` 与固定 Python 环境；其他机器可用 `-RuntimeSource` 和 `-Python` 指定位置。普通使用无需额外参数或专用候选启动器；开发版谱面修复的生效状态与回退方式见 [Native 与校准](docs/native-calibration.md)。

部署新代码前先确认本项目没有正在进行的演出，正常关闭目标 MFA 并核实退出，再用原命令部署。已运行的 Agent 不会热重载。部署保留演奏设置、任务次数、消耗、Profile 和曲库，本地曲库共用仓库中的 `resource/charts/`。

仅部署时使用 `-StageOnly`，不会打开窗口；本项目 MFA 必须先关闭，其他项目的 MFA 可以继续运行。与其他 MFA 并行启动前先构建设置页。启动脚本核对带设备保护的 Core 哈希，连接时再检查其他 MFA 所选设备。`-VerifyAdbEndpoint` 仅供诊断保存的连接端点，正常启动不需要；不修改 PATH、PowerShell Profile 或创建额外命令入口。

开发版启动从本机进程表核对同名 MFA 的路径，无法确认归属时中止部署。Windows 上 Agent 首次导入 `platform` 时采用 Python 的无 WMI 兼容路径，避免系统查询阻塞 MaaFramework 注册。这个选择只影响当前 Agent 进程，不修改系统服务或 Python 安装。

## 验证

按改动范围选用验证命令，优先覆盖用户实际路径，不把当前测试数量设为门槛。

- 纯文档检查本地链接、标题结构、代码围栏和差异。
- Python 逻辑先跑受影响的测试。涉及任务入口、恢复、持久化、Native 或核心生命周期时跑完整 Python 回归。恢复场景按[受影响的流程](docs/task-recovery.md#回归范围)选择。
- Native 改动先构建，再运行 Native 测试。涉及 MFA 页面另跑离屏检查。

```powershell
& $pjskPython -X utf8 -B -m unittest discover -s tests -v
git diff --check
```

在构建设置页后按需运行以下离屏检查。可只保留涉及的测试名。编译输出和测试截图随临时目录自动清除。

```powershell
@'
from pathlib import Path
import subprocess, sys, tempfile

with tempfile.TemporaryDirectory(dir=".local") as work:
    for name in ("DeviceGuardSmoke", "MuMuShutdownSmoke", "MfaChartSettingsSmoke"):
        cmd = ["dotnet", "run", "--project", "tests/" + name, "-c", "Release", "--artifacts-path", work]
        if name == "MfaChartSettingsSmoke":
            cmd += ["-r", "win-x64", "--", sys.executable, str(Path(work) / "settings-offscreen.png")]
        subprocess.run(cmd, check=True)
'@ | & $pjskPython -X utf8 -B -
```

修改家园地图或巡路后，在仓库根目录运行 `& $pjskPython -X utf8 scripts/check_mysekai_routes.py`。默认按各区实测的镜头朝向估算地标可见范围。追加 `--yaw 0` 可统一朝向，`--json` 会输出路径和未覆盖点。该估算可用于比较路线，实际定位、碰撞和采集仍需实机验证。

交付时只报告相关验证结果和缺口，区分离线验证、部署、连接和实机验收。设备测试遵守[设备与授权](AGENTS.md#设备与授权)要求，用户叫停后不自行恢复。独立 CLI `scripts/test_solo_live.py` 与 MFA 互斥，不替代普通启动。

`main.py` 仅保留为旧版页面诊断入口。其 `inspect` 与 `auto-live --dry-run` 使用独立 ADB，不连接 MFA 控制器；即使只读操作也须遵守设备操作的授权与委派要求。

## 文档、提交与发行

- 文档分工、分支与授权见[项目约定](AGENTS.md#文档git-与发行)。行为或功能变更按日期写入 [CHANGELOG.md](CHANGELOG.md)。
- 提交前核对分支、工作树、暂存差异、未跟踪文件及敏感信息。按单一目的提交，推送或合并前核对远端、目标分支和验证结果。
- Windows 打包和更新见[发行说明](docs/release-package.md)。
