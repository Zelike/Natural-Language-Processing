# 任务二：湖南工商大学校园智能问答助手（微型校园 Agent）

## 运行环境与核心模型
- **Python**：`3.10.21`（Conda 环境 `D:\Miniconda\envs\nlp`）
- **硬件平台**：AMD Ryzen 7 8845HS（8C16T CPU 运算）+ 32 GB RAM
- **主要依赖**：`torch 2.14.0+cpu`、`sentence-transformers 6.3.0`、`chromadb 1.5.9`、`pypdf 7.1.1`、`beautifulsoup4 4.15.0`、`lxml 6.1.3`、`openai 3.59.0`、`starlette 1.7.0`、`uvicorn 0.54.0`、`python-multipart 0.0.32`、`pillow 12.3.0`
- **嵌入模型**：`BAAI/bge-base-zh-v1.5`（本地 CPU，768 维，L2 归一化；查询侧加前缀 `"为这个句子生成表示以用于检索相关文章："`，文档侧无前缀）
- **向量索引**：ChromaDB 持久化目录 `chroma_db/`（集合 `hutb_campus_qa`，`cosine` 空间，共 `128` 条切片：`D1=48`、`D2=75`、`D3=5`）
- **生成模型**：阿里云百炼 OpenAI 兼容接口 `qwen3.8-flash`（`temperature=0.1`，`top_p=0.9`，默认 `enable_thinking=False`，网页端支持按需开启深度思考与多模态图片/文档问答）
- **凭据配置**：通过环境变量 `DASHSCOPE_API_KEY` 读取，代码仓库不含任何真实密钥。

## 项目结构
- `sources.json`：三份校内公开资料来源清单（`D1` 办公电话、`D2` 本科生学籍管理规定、`D3` 2026—2027 第一学期开学补考通知）
- `clean_and_chunk.py`：HTML/PDF 清洗与按条目/部门切分，输出 `data/chunks/chunks.jsonl`
- `build_index.py`：本地 BGE 编码并幂等写入 `chroma_db/`
- `retriever.py`：BM25（中文 2/3-gram IDF）+ BGE 稠密向量 RRF 混合检索 + 多轮查询改写（显式提问优先，绑定学籍档案兜底；支持 `hybrid=False/True` 对照）
- `generator.py`：系统 Prompt、孤立 Few-Shot 示范（`D2-28`）、正则引用核验、流式与多模态生成
- `web_app.py` + `web/index.html`：主交付网页端（Starlette + SSE 流式，三栏书卷微型 Agent 工作台，含官方校徽与书法题头、照片/PDF 上传、右侧 Agent 执行脉络与查卷宗、GPA 与学业警示速算、常用电话簿与系统设置）
- `eval/step4_ablation.py` & `eval/eval_8q.py`：第 4 步两组消融对照与第 6 步 8 题性能评测脚本
- `task2_report.md`：任务二完整实验报告与逐题评测记录

## 复现命令
```powershell
# 0. 配置 API Key（如已在系统环境变量中配置则无需重复设置）
$env:DASHSCOPE_API_KEY = "YOUR_DASHSCOPE_API_KEY"

# 1. 清洗与切片（输出 data/chunks/chunks.jsonl，共 128 条）
D:\Miniconda\envs\nlp\python.exe D:\NLP\Test.5\task2\clean_and_chunk.py

# 2. 编码并持久化建库（幂等防重，写入 chroma_db/）
D:\Miniconda\envs\nlp\python.exe D:\NLP\Test.5\task2\build_index.py

# 3. 第 3 步纯检索与多轮改写实测
D:\Miniconda\envs\nlp\python.exe D:\NLP\Test.5\task2\eval_step3.py

# 4. 第 4 步两组消融对照（直接提问 vs RAG、无示范 vs 有示范）
D:\Miniconda\envs\nlp\python.exe D:\NLP\Test.5\task2\eval\step4_ablation.py

# 5. 在已有索引下启动网页端（访问 http://127.0.0.1:8000）
D:\Miniconda\envs\nlp\python.exe D:\NLP\Test.5\task2\web_app.py

# 6. 第 6 步 8 题性能评测与直接/RAG 并排对照
D:\Miniconda\envs\nlp\python.exe D:\NLP\Test.5\task2\eval\eval_8q.py
```
