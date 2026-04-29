# AI 文献阅读与知识卡片生成 Agent

这是一个单文件 Python 项目，用于读取 PDF / TXT / Markdown 文献，自动生成结构化文献知识卡片，并支持本地检索与问答。

## 1. 安装

```bash
python -m venv .venv
```

macOS / Linux:

```bash
source .venv/bin/activate
pip install -r requirements.txt
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## 2. 配置 API Key

复制 `.env.example` 为 `.env`，填入你的 Key：

```bash
cp .env.example .env
```

Windows 可以直接复制文件并改名为 `.env`。

## 3. 单篇文献生成知识卡片

```bash
python paper_card_agent.py ingest ./examples/example_paper.md --out ./kb
```

处理你自己的 PDF：

```bash
python paper_card_agent.py ingest ./paper.pdf --out ./kb
```

输出会生成：

- `card.md`：可读知识卡片
- `card.json`：结构化知识卡片
- `chunk_notes.json`：分片阅读笔记
- `anki_cards.csv`：可导入 Anki 的问答卡
- `kb/cards.jsonl`：累计本地知识库
- `kb/index.csv`：知识库索引

## 4. 批量处理

把 PDF/TXT/MD 放进 `papers` 文件夹：

```bash
python paper_card_agent.py batch ./papers --out ./kb
```

## 5. 本地搜索

```bash
python paper_card_agent.py search "agent memory" --kb ./kb/cards.jsonl
```

## 6. 基于知识卡片问答

```bash
python paper_card_agent.py ask "这些文献对 RAG 评估有什么共同结论？" --kb ./kb/cards.jsonl
```

## 7. 常见问题

### PDF 读不出来怎么办？

如果是扫描版 PDF，`pypdf` 提取不到正文，需要先 OCR 后再处理。

### 想换模型怎么办？

命令行指定：

```bash
python paper_card_agent.py ingest ./paper.pdf --model gpt-4.1-mini --synthesis-model gpt-4.1 --out ./kb
```

也可以在 `.env` 中设置：

```bash
PAPER_AGENT_MODEL=gpt-4.1-mini
PAPER_AGENT_SYNTHESIS_MODEL=gpt-4.1
```
