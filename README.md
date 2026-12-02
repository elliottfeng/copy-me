# Copy Me

冯宇洋（Elliott Feng）的个人问答机器人。访客可以在这里通过对话了解我的工作经历、技能、项目与兴趣。

**回答只基于 `knowledge/` 目录里的个人知识库**：检索不到依据时，机器人会直接说明"这条我还没有公开记录"，不会编造经历、数字或项目结果。

- 在线地址：https://copy-me.streamlit.app/
- 技术栈：Streamlit + 本地 ONNX embedding（fastembed）+ BM25/向量混合检索 + OpenAI 兼容对话模型（默认 DeepSeek）
- 部署：Streamlit Community Cloud（免费）

---

## 为什么重写

旧版本是一个 RAG 原型：

- `knowledge_base.txt` 只剩一句风格指令，没有真正的知识内容；
- 使用 `RetrievalQA` 默认提示词，没有"只能依据知识库回答"的硬性约束，容易编造；
- 没有相似度阈值、拒答、引用来源和对话记忆；
- 每次 rerun 都重建索引，且在公开仓库里硬编码过 API Key。

本版本把重点放在**可验证的 grounding（依据知识库回答）**上：

1. 结构化知识库（Markdown + frontmatter）；
2. 中文 embedding + BM25 混合检索，带最低匹配分；
3. 严格的系统提示词：只允许使用检索到的知识；不足则固定拒答；
4. 对话历史与追问改写；
5. 回答下方可展开"参考知识"，方便核对；
6. `st.cache_resource` 缓存索引；密钥只从环境变量 / `st.secrets` 读取。

---

## 目录结构

```text
app.py                     Streamlit 界面与对话流程
rag/config.py              配置（密钥、模型、阈值等）
rag/knowledge.py           知识库 Markdown 解析
rag/retrieval.py           embedding + BM25 混合检索
rag/answering.py           严格 grounding 提示词、拒答、对话历史、查询改写
knowledge/*.md             个人知识库（会进入检索）
knowledge/_templates/      面试故事模板（不会进入检索）
evals/questions.yaml       检索评测集
evals/run_eval.py          检索评测脚本（不调用对话模型）
.streamlit/secrets.toml.example  密钥模板（真实文件不要提交）
```

---

## 本地运行

要求 Python 3.10 – 3.12（Streamlit Cloud 也建议选这个区间）。

```bash
pip install -r requirements.txt
cp .streamlit/secrets.toml.example .streamlit/secrets.toml
# 编辑 .streamlit/secrets.toml，填入新的 LLM_API_KEY
streamlit run app.py
```

如果使用 uv：

```bash
uv venv
uv pip install -r requirements.txt
uv run streamlit run app.py
```

首次启动会下载中文 embedding 模型（约 100MB）。如果所在网络访问 HuggingFace 困难，可以先设置镜像：

```bash
export HF_ENDPOINT=https://hf-mirror.com
```

不想用本地模型时，可以把 `EMBEDDING_BACKEND` 设为 `sentence-transformers`（需要 torch，更重），或设为 `openai` 并配置一个兼容 `/embeddings` 的服务。

---

## 部署到 Streamlit Community Cloud

1. 把本仓库的改动推送到 GitHub（main 分支）。
2. 打开 https://share.streamlit.io/ ，进入你的 Copy Me 应用：
   - Main file path：`app.py`
   - Python version：3.10 或 3.11
3. 在 **Settings → Secrets** 中填入：

```toml
LLM_API_KEY = "sk-新的密钥"
LLM_BASE_URL = "https://api.deepseek.com/v1"
LLM_MODEL = "deepseek-chat"
EMBEDDING_BACKEND = "fastembed"
EMBEDDING_MODEL = "BAAI/bge-small-zh-v1.5"
CONTACT_EMAIL = "elliottfeng@mail.com"
```

4. 重新启动应用。修改知识库后，在侧边栏点"重建知识库索引"或重启应用。

> 免费实例内存有限：本项目默认用 fastembed（ONNX）而不是 torch，通常可以放在 1GB 内存内。知识库请保持在少量 MB 级别。

---

## 知识库格式

`knowledge/*.md` 每个文件是一个知识条目，使用 YAML frontmatter：

```markdown
---
id: experience-microsoft
title: 微软 Azure 技术支持
tags: [工作经历, 微软, Azure, 技术支持]
questions:
  - 你在微软做什么？
  - What did you do at Microsoft?
source: 个人简历
---
2019.06 – 2024.11，我在微软（中国）有限公司上海分公司担任英语技术支持工程师。
...
```

- `questions` 是访客可能的问法，会一起参与检索（建议中英双语都写一些）。
- 文件名以 `_` 开头或位于 `_templates/` 中的文件**不会**进入检索。
- 内容里含 `TODO` / `待补充` 的条目会被跳过，避免把占位内容当成事实。
- 修改后点侧边栏"重建知识库索引"。

### 添加“面试故事”

难忘的项目、克服的困难、多任务方法、团队冲突、失败复盘等，建议用 STAR 结构单独成篇：

1. 复制 `knowledge/_templates/interview-story.md` 到 `knowledge/`；
2. 文件名不要以 `_` 开头，例如 `knowledge/story-azure-onsite.md`；
3. 只写真实经历；没有把握的细节不要写。

知识库没有覆盖的问题，机器人会拒答并引导访客发邮件，而不是编造。

---

## 检索评测

评测无需对话模型，只用 embedding + BM25：

```bash
python evals/run_eval.py
```

它会逐题输出期望条目、实际命中条目和命中率；低于 80% 时返回非零退出码。新增知识条目后，建议同步更新 `evals/questions.yaml`。

---

## 安全与隐私（重要）

- **旧仓库曾在 `app.py` / `model-download.py` 中硬编码 API Key**，并且 `chat_history.json` 公开包含手机号、微信号、邮箱。请在服务商后台**作废并轮换旧 Key**。
- 本版本已删除这些文件，并只从 `st.secrets` / 环境变量读取密钥；`chat_history.json` 已加入 `.gitignore`。
- Git 历史中仍可能保留旧密钥与个人信息。若需要彻底清理，可使用 `git filter-repo` 后强制推送；否则请至少完成密钥轮换。
- 公开知识库只保留邮箱；手机号/微信号等敏感信息不要写入 `knowledge/`。
- 不要把 `.streamlit/secrets.toml`、`.env` 或真实 API Key 提交到仓库。

---

## 模型与费用

- 对话模型使用 OpenAI 兼容接口；默认 DeepSeek（`deepseek-chat`，通过 `LLM_BASE_URL` 可换官方或兼容网关）。
- 回答温度默认 0.6，允许在事实范围内用自己的话自然表达。
- 回答会综合**完整知识库**（当前 18 条约 3.9K 字符）：`TOP_K`（默认 8）只影响"参考知识"的展示与排序，不再限制回答范围；`MIN_SCORE` 只影响检索排序。拒答由 prompt 依据完整知识库判断。
- 嵌入模型本地运行，不产生 API 费用；首次需要下载模型文件。
