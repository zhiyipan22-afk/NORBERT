# 从 Colab 迁移 Task 3 到 Kaggle

## 推荐：共用 Google Drive

如果希望两边轮流继续同一实验，使用 `NORBERT_Kaggle_Shared_Drive.ipynb`，不必上传 Kaggle Dataset。它在运行前通过 rclone 读取原 Drive 实验目录，每个完整训练轮次上传 `resume.pt`，每折完成后上传结果。原训练脚本保持不变。

首次配置：在自己的电脑安装官方 rclone，执行 `rclone config`，新建名为 `gdrive`、类型为 `drive` 的 remote，按提示在浏览器登录 Google 授权。通过 `rclone config file` 找到配置文件，将其内容仅保存到 Kaggle Secrets 的 `NORBERT_RCLONE_CONFIG`，为 Notebook 开启该 Secret；不要发到聊天或上传 GitHub。随后在 Kaggle 启用 Internet/GPU，按 Notebook 顺序运行。

同一实验只能有一个平台训练，本工具不提供分布式锁。切换前等待 `DRIVE CHECKPOINT SAVED` 并停止当前平台的训练；任何上传失败都应保留当前本地目录并先处理同步问题。每次约 2.75 GB 检查点上传会增加耗时；中断后从最近完整上传的轮次恢复，未保存步骤不能恢复。

返回 Colab 时使用原 Drive 路径和原参数。新 Kaggle 会话会重新读取 Drive；旧工作目录不会自动覆盖，以免丢失尚未上传的进度。跨硬件／库版本不能保证数值完全一致，最终结果需记录平台并复核环境。

本地已检查 Notebook 语法、源代码/数据/划分校验逻辑。私有 Drive 授权及跨平台实际续训仍需用户授权后验证。官方说明：[rclone Drive](https://rclone.org/drive/)、[远程授权](https://rclone.org/remote_setup/)、[Kaggle Secrets](https://www.kaggle.com/product-feedback/114053)。

## 备选：手动迁移快照

当前迁移目标：`task3_microsoft_deberta-v3-base_ba52969c18c0`，十分类、24 轮上限、平方根类别权重。

1. 从 Google Drive 下载这个完整实验文件夹。保留 `config.json`、`splits.json`、`environment.json`、所有结果 JSON/CSV 和最新 `resume.pt`。不要下载回收站旧副本或 `resume.tmp`。没有最新检查点时，可以保留已完成折，但未完成折必须重训。
2. 将该文件夹或 ZIP 上传为 **Private Kaggle Dataset**。Kaggle 会解压 ZIP。不要在下载完成后删除 Drive 原件。
3. 新建 Kaggle Notebook，导入本目录的 `NORBERT_Kaggle_Resume.ipynb`；用 Add Input 添加上述私有 Dataset，打开 Internet 并选择可用 GPU。
4. 按顺序运行准备、导入和检查单元格。它们下载原实验代码版本，核验代码/数据哈希和划分，将只读输入复制到 `/kaggle/working/NORBERT_experiments/`。没有启动训练前会输出 `READY`。如果校验失败，不要手动改哈希或目录名来绕过检查。
5. 确认导入折数和检查点轮次后，再运行训练单元格。它会跳过已完成折，并恢复最新保存的完整轮次；未保存的部分轮次会重跑。
6. 结束会话前，保存含输出的 Notebook 版本或下载最新实验目录，并在下次会话前更新私有 Dataset。Kaggle 工作目录不是自动同步的 Google Drive，不要只关闭网页。

Notebook 刻意使用原代码版本 `e206c1d`，不修改原训练脚本，避免代码哈希变化导致运行目录变化。训练环境和硬件切换仍可能影响数值结果，因此保存 `migration_kaggle.json`，这组跨平台结果仍属于探索性实验。

本地已验证 Notebook 代码单元格语法；Kaggle GPU、依赖兼容性及 checkpoint 实际恢复需要上传后验证。如果恢复失败，保留日志与原文件，先排查兼容性，不要直接调整学习率来掩盖环境问题。

官方说明：[Kaggle Datasets](https://www.kaggle.com/docs/datasets)、[Kaggle Notebooks](https://www.kaggle.com/docs/notebooks)。
