# MFA 本项目扩展

`scripts/build-chart-settings.ps1` 将通用 MFA 固定 `v2.12.0` 导出到项目忽略目录，再应用设置页、任务状态和任务防息屏覆盖。构建与部署均保留上游许可；相邻定制 MFA 的源码和运行目录不参与修改。

## 关闭 MuMu 模拟器

`MuMuShutdown` 由 MFA 在电脑端执行，无需 Android Pipeline 或 Agent 节点。`MaaPjskMuMuQueue` 从本次勾选的任务中提取关机项，统一放在游戏任务之后。单独执行时跳过设备连接，允许使用当前实例记住的 MuMu 配置。`MaaPjskMuMuShutdown` 按实例核实虚拟机身份和退出状态，通用的「结束进程」行为保持不变。使用条件见[关机说明](../docs/usage.md#任务结束后关闭-mumu)。

## 软件图标

`mfa-chart-ui/MaaPJSK.ico` 包含 16 到 256 像素的多尺寸图标。构建时将它复制到本项目导出的 MFA 资源目录，桌面宿主和 Core 内嵌资源共用。开发版部署时核对原运行包和项目宿主、图标的哈希；便携版通过同一桌面项目发布。替换图标后重新构建设置页并部署，再从正常入口启动。

## 任务防息屏

性能设置中的「任务运行中阻止息屏」沿用 `PreventSleep` 配置键和关闭默认值。设置页与任务使用同一偏好，全局项缺失时读取已有配置的值；更改开关后保存为全局项，保留旧配置以兼容原设置。

实际任务队列进入 `ExecuteTasks` 后才建立作用域，直到任务动作返回才释放。因此最后一个任务已出队但仍在执行时，保护仍然有效。多个实例的作用域互不干扰；任务完成、失败、取消、应用退出均清理，空队列、已取消的启动和退出后的迟到回调不建立请求。

Windows 的 `SetThreadExecutionState` 始终在 Avalonia UI 线程调用，运行期间申请 `ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED`，结束时解除请求。检查返回值，申请失败不报告启用；不修改系统电源计划。接口语义见 [Microsoft 文档](https://learn.microsoft.com/en-us/windows/win32/api/winbase/nf-winbase-setthreadexecutionstate)。

任务作用域方案参考 MaaBanGDream 定制 MFA 的 [a39dcd87](https://github.com/coatcn1/MFAAvalonia/commit/a39dcd87ba2e5098ee23072e9a015c5c36f8c8d1)，同属 MFAAvalonia 的 GPL-3.0 代码。本项目另外将保护接入实际执行循环，并在 UI 线程建作用域前复查取消状态。

## 验证

`tests/MfaSleepSmoke` 在离屏平台执行真实 `MaaProcessor.ExecuteTasks`，以合成任务动作检查实际 Windows 执行状态，不连接模拟器或派发游戏输入。测试覆盖保存设置兼容、最后任务出队、完成／失败／停止、多个实例、运行时开关和退出回调。

```powershell
dotnet run --project tests/MfaSleepSmoke/MfaSleepSmoke.csproj -c Release -r win-x64
```

该检查证明任务与系统唤醒请求的生命周期；它不替代长时间游戏演奏验收。

## 主动内存清理

固定上游的内存清理器仅在没有任务执行租约、没有谱面或缓存维护时主动执行 GC。工作线程再次检查同一租约，避免空闲时排队的请求进入新任务；空闲时恢复原清理策略。.NET 自行触发的 GC 仍由运行时管理。`MfaChartSettingsSmoke` 检查任务、维护、空闲三种状态，并向真实清理线程注入一次任务期请求，核对它被跳过。

## 任务开始前截图预检

固定导出覆盖上游 `MeasureScreencapPerformanceAsync`，沿原连接任务顺序使用 `MaaTasker.Controller`，不创建第二控制器。两个有效采样共享20秒预算，每次先确认本次截图作业终态成功，再读取非空、有效、正尺寸且通道数大于零的图像；失败作业不读取旧缓存。已终止的失败或空图间隔一秒重试，单次采样最多21次请求；同一作业仍在进行时只观察其状态，超时或取消后不追加请求。预检层只针对已终态的作业重新提交截图，沿用当前主控制器的既有截图和连接策略；不改配置、不重建Tasker或Agent、不重放演出任务。

预检通过显示包含检查及恢复等待的总耗时，此总数不作为截图性能。另以两个成功作业从提交至终态的均值保留原400／800毫秒慢截图提醒，失败、重试间隔及图像校验不参与均值；终态每10毫秒观察一次，因此该测量含轮询误差。失败在GUI显示具体原因并抛给真实 `MFATask.Run`，阻止 `ExecuteTasks` 继续执行后续演出；取消沿停止终态。启动仅在实际核心任务非空时添加截图预检，空队列原有启动脚本与连接流程保留；独立更新沿原 `onlyStart` 分支，不要求设备截图。

离线定向验证不连接设备：

```powershell
dotnet run --project tests/MfaChartSettingsSmoke/MfaChartSettingsSmoke.csproj -c Release -r win-x64 -- --screenshot-preflight
```

检查瞬态失败、持续失败不读缓存、成功空图重试、未完成作业超时不重发、取消、真实任务失败／停止状态。构建产物仍需沿正常启动脚本部署并重启本项目MFA后生效；离线检查不代替实机验收。
