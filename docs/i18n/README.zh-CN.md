# Fake News Detection System 简体中文快速入门

本页是简体中文快速入门。完整功能、配置和限制以[英文 README](../../README.md) 为准。

本项目按多个步骤核查文章链接或粘贴的文本，包括检查讽刺内容、提取可核查的主张、查找证据，以及使用本地模型分析文本。AI 生成文本和标题党信号单独显示。

## 安装与启动

需要 Python 3.10 或更高版本。安装 PyTorch 时优先考虑 Python 3.10–3.12。

```bash
git clone https://github.com/rdxhemadri/Fake-News-Detection-System.git
cd Fake-News-Detection-System
./scripts/quickstart.sh --ml
```

也可以手动安装：

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-ml.txt
cp .env.example .env
python app.py
```

Windows 可用 `.venv\Scripts\activate` 激活虚拟环境。复制 `.env` 是可选步骤，应用会自动读取其中的配置。启动后打开 <http://127.0.0.1:5000>。

## 使用限制

系统给出的判定仅供参考。请查看判定方法、置信度、证据和处理步骤，再自行核查来源。讽刺作品有单独的分类，AI 生成文本和标题党信号也不能作为事实真假的依据。使用结果做决定前，请阅读[完整限制说明](../../README.md#limitations)。
