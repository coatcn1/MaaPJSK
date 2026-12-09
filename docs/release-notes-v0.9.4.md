# MaaPJSK v0.9.4

Windows 便携版采用与 MaaBanGDream 一致的 MFA 更新提示和下载进度。

## 更新改进

- 发现新版时，标题栏和通知提供「更新」与「稍后」。已是最新版时直接提示，跳过下载。
- 下载显示实际百分比、已下载量、总大小和速度，中断时可从已接收的分片重试。校验、解压或应用失败会记录具体阶段和原因。
- 资源、软件和 MaaFramework 更新共用 GitHub 整包校验。更新保留配置、校准 Profile、曲库和便携 Python 环境。新版启动确认更新成功后显示发行说明。

## 升级

已安装便携版可在 MFA 的更新设置中选择资源更新。从 v0.9.3 升级的这一轮由 v0.9.3 下载和安装。启动 v0.9.4 后，后续更新会使用新的通知和进度条。

首次安装请下载 Windows x64 完整包，解压后运行 `MaaPJSK.cmd`。本地升级使用更新 ZIP 与同名 `.sha256`。完整包、更新包和校验文件均随发行提供。 [Windows 发行与更新说明](https://github.com/coatcn1/MaaPJSK/blob/v0.9.4/docs/release-package.md)
