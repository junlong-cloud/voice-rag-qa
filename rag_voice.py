"""Voice RAG · 语音知识库问答（国内栈）

改造自 awesome-llm-apps 的 voice_rag_openaisdk：
- 向量库 Qdrant → 内存向量检索（demo 级 chunk 少，不引入向量数据库，YAGNI）
- Embedding FastEmbed → 硅基流动 bge-m3（和 TTS 同一个 key，不用下模型）
- LLM gpt-4o → DeepSeek
- TTS gpt-4o-mini-tts → 硅基流动 CosyVoice2（情感语音；砍掉原版多余的 tts-instruction agent）

链路：上传 PDF → 切块 → 向量化 → 检索召回 → DeepSeek 基于检索内容作答 → CosyVoice 情感语音念出来。
"""

from datetime import datetime
from pathlib import Path

import numpy as np
import streamlit as st
from openai import OpenAI
from pypdf import PdfReader

SILICON_BASE = "https://api.siliconflow.cn/v1"
DEEPSEEK_BASE = "https://api.deepseek.com"

EMOTIONS = {
    "平和讲述": "用平和、娓娓道来的语气讲述",
    "热情亲切": "用热情、亲切、有感染力的语气讲述",
    "沉稳专业": "用沉稳、专业、有权威感的语气讲述",
}
VOICES = {
    "anna（女声·温柔）": "anna",
    "bella（女声·亲和）": "bella",
    "alex（男声·沉稳）": "alex",
    "benjamin（男声·磁性）": "benjamin",
}


# ---------- RAG 核心 ----------
def extract_pdf(file) -> str:
    reader = PdfReader(file)
    return "\n".join(page.extract_text() or "" for page in reader.pages)


def chunk_text(text: str, size: int = 500, overlap: int = 100) -> list[str]:
    """按字数滑窗切块（带重叠，避免答案被切断在边界）。"""
    text = " ".join(text.split())  # 归一化空白
    chunks, i = [], 0
    while i < len(text):
        chunks.append(text[i : i + size])
        i += size - overlap
    return [c for c in chunks if c.strip()]


def embed(texts: list[str], sf_key: str) -> np.ndarray:
    """硅基流动 bge-m3 向量化（分批，防单次超长）。"""
    client = OpenAI(api_key=sf_key, base_url=SILICON_BASE)
    vecs = []
    for i in range(0, len(texts), 16):
        resp = client.embeddings.create(model="BAAI/bge-m3", input=texts[i : i + 16])
        vecs.extend(d.embedding for d in resp.data)
    return np.array(vecs, dtype=np.float32)


def retrieve(query_vec: np.ndarray, chunk_vecs: np.ndarray, chunks: list[str], k: int = 3):
    """内存余弦相似度检索 top-k。"""
    sims = chunk_vecs @ query_vec / (
        np.linalg.norm(chunk_vecs, axis=1) * np.linalg.norm(query_vec) + 1e-8
    )
    idx = sims.argsort()[::-1][:k]
    return [(chunks[i], float(sims[i])) for i in idx]


def answer(query: str, context: str, ds_key: str) -> str:
    client = OpenAI(api_key=ds_key, base_url=DEEPSEEK_BASE)
    resp = client.chat.completions.create(
        model="deepseek-chat",
        messages=[
            {
                "role": "system",
                "content": "你是知识库问答助手。**只依据给定的资料回答**，资料里没有的就直说"
                "「资料中未提及」，绝不编造。回答口语化、适合朗读、简洁，不用 markdown 符号。",
            },
            {"role": "user", "content": f"资料：\n{context}\n\n问题：{query}"},
        ],
        temperature=0.3,
    )
    return resp.choices[0].message.content.strip()


def synthesize(text: str, sf_key: str, voice: str, emotion_desc: str) -> Path:
    client = OpenAI(api_key=sf_key, base_url=SILICON_BASE)
    out_path = Path(__file__).parent / "rag_answer.mp3"
    with client.audio.speech.with_streaming_response.create(
        model="FunAudioLLM/CosyVoice2-0.5B",
        voice=f"FunAudioLLM/CosyVoice2-0.5B:{voice}",
        input=f"{emotion_desc}<|endofprompt|>{text}",
        response_format="mp3",
    ) as response:
        response.stream_to_file(out_path)
    return out_path


# ---------- Streamlit UI ----------
st.set_page_config(page_title="Voice RAG · 语音知识库问答", page_icon="🎙️", layout="wide")

# 隐藏 Streamlit 自带的工具栏 / 菜单 / 页脚品牌信息
st.markdown(
    """
    <style>
      /* 只隐藏 Deploy 按钮 / 三点菜单 / 页脚品牌。
         注意：不能整块隐藏 stToolbar —— 侧边栏展开按钮(stExpandSidebarButton)就在里面 */
      [data-testid="stAppDeployButton"],
      [data-testid="stMainMenuButton"],
      [data-testid="stMainMenu"],
      #MainMenu,
      footer,
      [data-testid="stDecoration"] {
          display: none !important;
      }
      /* 保险：确保侧边栏展开按钮始终可用 */
      [data-testid="stExpandSidebarButton"] { display: inline-flex !important; }
      .block-container { padding-top: 2.2rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.title("🔑 API 配置")
    deepseek_key = st.text_input("DeepSeek API Key", type="password")
    siliconflow_key = st.text_input("硅基流动 API Key", type="password")
    st.markdown("---")
    st.markdown("### 🎙️ 语音设置")
    voice_label = st.selectbox("音色", list(VOICES.keys()))
    emotion_label = st.selectbox("情感语气", list(EMOTIONS.keys()))
    st.caption("Embedding 与 TTS 都走硅基流动，问答走 DeepSeek。")

st.title("🎙️ Voice RAG · 语音知识库问答")
st.info(
    "上传 PDF 文档 → 系统切块向量化 → 你提问 → 从文档里检索答案 → **文字 + 情感语音**双回复。\n\n"
    "RAG 检索增强 · 只答文档内容不编造 · 情感语音输出"
)

uploaded = st.file_uploader("📄 上传 PDF 知识文档", type=["pdf"])

if uploaded and siliconflow_key:
    if st.session_state.get("doc_name") != uploaded.name:
        with st.spinner("处理文档：提取 → 切块 → 向量化…"):
            text = extract_pdf(uploaded)
            chunks = chunk_text(text)
            if not chunks:
                st.error("没从 PDF 里提取到文字（可能是扫描件图片，需要 OCR）。")
                st.stop()
            st.session_state.chunks = chunks
            st.session_state.chunk_vecs = embed(chunks, siliconflow_key)
            st.session_state.doc_name = uploaded.name
            st.session_state["history"] = []  # 换文档时清空历史
        st.success(f"✅ 已处理《{uploaded.name}》，切成 {len(chunks)} 个片段，可以开始提问。")
    else:
        st.success(f"✅ 当前文档：《{uploaded.name}》（{len(st.session_state.chunks)} 个片段）")

query = st.text_input(
    "💬 就文档内容提问",
    placeholder="例如：这份文档的核心结论是什么？",
    disabled="chunks" not in st.session_state,
)

if query and "chunks" in st.session_state:
    if not deepseek_key:
        st.error("请在左侧填入 DeepSeek API Key。")
        st.stop()

    with st.spinner("检索文档 + 生成回答…"):
        qvec = embed([query], siliconflow_key)[0]
        hits = retrieve(qvec, st.session_state.chunk_vecs, st.session_state.chunks)
        context = "\n\n".join(f"【片段{i+1}】{c}" for i, (c, _) in enumerate(hits))
        text_answer = answer(query, context, deepseek_key)

    st.markdown("### 回答")
    st.write(text_answer)

    with st.expander(f"🔍 检索到的 {len(hits)} 个来源片段（相似度）"):
        for i, (c, sim) in enumerate(hits, 1):
            st.markdown(f"**片段 {i}** · 相似度 {sim:.3f}")
            st.caption(c[:200] + ("…" if len(c) > 200 else ""))

    audio_path = None
    if siliconflow_key:
        with st.spinner("CosyVoice 合成情感语音…"):
            try:
                audio_path = synthesize(
                    text_answer, siliconflow_key, VOICES[voice_label], EMOTIONS[emotion_label]
                )
                st.markdown("### 🔊 语音回答")
                st.audio(str(audio_path), format="audio/mp3")
                with open(audio_path, "rb") as f:
                    st.download_button("📥 下载音频", f, file_name="语音回答.mp3", mime="audio/mp3")
            except Exception as e:
                st.error(f"语音合成失败：{e}")

    # 记入问答历史（同一份文档内累积，换文档自动清空）
    history = st.session_state.setdefault("history", [])
    if not history or history[-1]["query"] != query:
        history.append(
            {
                "time": datetime.now().strftime("%H:%M:%S"),
                "query": query,
                "answer": text_answer,
                "hits": [(c, sim) for c, sim in hits],
                "top_sim": hits[0][1] if hits else 0.0,
            }
        )

# ---------- 问答历史 ----------
if st.session_state.get("history"):
    st.markdown("---")
    hist = st.session_state["history"]
    col_a, col_b = st.columns([4, 1])
    with col_a:
        st.markdown(f"### 📜 本文档问答历史（{len(hist)} 条）")
    with col_b:
        if st.button("清空历史"):
            st.session_state["history"] = []
            st.rerun()

    keyword = st.text_input("🔎 检索历史（按问题或回答内容过滤）", key="hist_filter")
    shown = [
        h for h in hist
        if not keyword or keyword.lower() in h["query"].lower() or keyword.lower() in h["answer"].lower()
    ]
    if keyword and not shown:
        st.caption("没有匹配的历史记录。")

    for h in reversed(shown):  # 最新的在上面
        with st.expander(f"[{h['time']}] {h['query']} · 最高相似度 {h['top_sim']:.3f}"):
            st.write(h["answer"])
            st.caption("召回片段：")
            for i, (c, sim) in enumerate(h["hits"], 1):
                st.caption(f"片段{i}（{sim:.3f}）：{c[:150]}…")

    # 导出：问答历史 + 召回记录，可用于人工评估召回质量
    export = "\n\n".join(
        f"[{h['time']}] Q: {h['query']}\nA: {h['answer']}\n"
        f"召回: " + " | ".join(f"{sim:.3f}" for _, sim in h["hits"])
        for h in hist
    )
    st.download_button(
        "📥 导出问答记录（含召回相似度）",
        export,
        file_name=f"{st.session_state.get('doc_name', 'doc')}_问答记录.txt",
        mime="text/plain",
    )

elif "chunks" not in st.session_state:
    st.info("请先上传一份 PDF 并填入硅基流动 Key。")
