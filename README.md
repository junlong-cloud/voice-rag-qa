# 🎙️ Voice RAG · 语音知识库问答

上传一份 PDF，就文档内容提问，得到**文字 + 情感语音**双回复——答案严格来自文档，不编造。

---

## 界面预览

![Voice RAG 界面](docs/screenshot.png)

> 上传一份 10MB 的 PDF（自动切成 315 个片段），提问后从文档检索作答并语音播报；
> 下方问答历史记录了每次提问的召回相似度（本例 0.536），可检索、可导出。

---

## 它解决什么问题

企业知识库、产品手册、研究报告这类文档，用户真正的诉求是「**问一句、答一句**」，
而不是自己翻几十页。但直接丢给大模型有两个硬伤：**上下文塞不下**、**模型会编**。

这个工具用 RAG 解决前者，用检索约束 + 提示词约束解决后者：

```
PDF 上传
   ↓
文本提取 → 切块（500 字 / 100 重叠）
   ↓
向量化（bge-m3）→ 存入内存向量索引
   ↓
用户提问 → 问题向量化 → 余弦相似度检索 Top-3
   ↓
DeepSeek 仅基于检索到的片段作答（资料没有就答「未提及」）
   ↓
🔊 CosyVoice 情感语音播报  +  📜 问答历史留痕（含召回相似度）
```

## 核心设计决策

| 决策 | 为什么 |
|---|---|
| **向量数据库 → 内存向量检索** | demo 级文档 chunk 数量在百级，numpy 算余弦足够。引入 Qdrant 等于多一个要部署、要运维、要配 key 的依赖，收益为零（YAGNI） |
| **界面直接暴露召回片段与相似度** | RAG 效果好不好，先看召回对不对。把中间结果摊开，出问题能立刻判断是**检索没召回**还是**模型没答好**——这是两类完全不同的修法 |
| **问答历史留痕，且记录每次的召回相似度** | 这是 RAG 效果评估的原始数据：积累真实 query 后，能回看哪些问题召回质量低，判断是切块粒度问题还是检索策略问题。**先有可复盘的数据，才谈得上优化召回** |
| **提示词强约束 + 只喂检索结果** | 双重防幻觉：模型看不到文档之外的内容，且被明确要求「资料未提及就直说」 |
| **切块带重叠（100 字）** | 避免答案正好被切在两个 chunk 边界上而检索不到 |
| **Embedding 与 TTS 同一家服务商** | 少一个 key、少一处配置。工程上的减法也是产品体验的一部分 |

## 技术栈

- **Embedding**：硅基流动 `BAAI/bge-m3`
- **检索**：numpy 余弦相似度（内存索引）
- **问答模型**：DeepSeek `deepseek-chat`
- **语音合成**：硅基流动 CosyVoice2（情感语气可控）
- **界面**：Streamlit

## 快速开始

```bash
python -m venv venv
venv\Scripts\pip install -r requirements.txt      # Windows
# source venv/bin/activate && pip install -r requirements.txt   # macOS/Linux

streamlit run rag_voice.py
```

在页面左侧填入两个 API Key（均不会写入代码或磁盘）：

| Key | 用途 | 获取 |
|---|---|---|
| DeepSeek | 基于检索内容作答 | [platform.deepseek.com](https://platform.deepseek.com) |
| 硅基流动 | bge-m3 向量化 + CosyVoice2 语音合成 | [siliconflow.cn](https://siliconflow.cn) |

## 使用

1. 上传 PDF → 自动切块并向量化（页面会显示切了多少个片段）
2. 提问 → 得到答案 + 展开「检索到的来源片段」核对召回质量
3. 听语音回答 / 下载音频
4. 下方 **问答历史**：按关键词检索历史问答，或导出记录（含召回相似度）

> 换一份文档会自动清空历史，避免串档。

## 已知限制

- 扫描件 PDF（图片型）提取不到文字，需要 OCR
- 内存索引不持久化，刷新页面需重新上传文档——文档量大或需多用户共享时，应换成真正的向量数据库

## 致谢

改造自 [awesome-llm-apps](https://github.com/Shubhamsaboo/awesome-llm-apps) 的 `voice_rag_openaisdk`。

相比原项目的主要改动：Qdrant → 内存向量检索、FastEmbed → bge-m3 API、OpenAI → DeepSeek + CosyVoice2、
砍掉多余的 TTS 指令 Agent、新增召回相似度可视化与问答历史留痕。
