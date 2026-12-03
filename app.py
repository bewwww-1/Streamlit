"""AI Knowledge Base & Policy Q&A Assistant (RAG) - IT232
รัน:  pip install -r requirements.txt
      streamlit run app.py
"""
import os, time, csv, datetime
import numpy as np
import pandas as pd
import streamlit as st
from google import genai
from google.genai import types
from pypdf import PdfReader

EMBED_MODEL = "gemini-embedding-001"
LLM_MODEL = "gemini-2.5-flash"
LOG_FILE = "qa_log.csv"

# ---------- เอกสารตัวอย่าง (บริษัทสมมติ "ABC จำกัด") ----------
SAMPLE_DOCS = {
    "คู่มือพนักงาน ABC.pdf (ตัวอย่าง)": [
        (1, "ข้อ 1 วันและเวลาทำงาน บริษัทกำหนดเวลาทำงานปกติ วันจันทร์ถึงศุกร์ เวลา 08:30-17:30 น. พักกลางวัน 1 ชั่วโมง "
            "พนักงานที่มาสายเกิน 15 นาที 3 ครั้งต่อเดือน จะถูกตักเตือนเป็นลายลักษณ์อักษร"),
        (2, "ข้อ 2 การลาป่วย พนักงานลาป่วยได้ปีละไม่เกิน 30 วันทำงานโดยได้รับค่าจ้าง หากลาตั้งแต่ 3 วันทำงานขึ้นไป "
            "ต้องแนบใบรับรองแพทย์ ข้อ 3 การลาพักร้อน พนักงานที่ทำงานครบ 1 ปี มีสิทธิลาพักร้อน 10 วันต่อปี "
            "ต้องแจ้งหัวหน้างานล่วงหน้าอย่างน้อย 3 วันทำงาน และสะสมได้ไม่เกิน 5 วัน"),
        (3, "ข้อ 4 การลากิจ ลากิจได้ปีละ 5 วันโดยได้รับค่าจ้าง ต้องได้รับอนุมัติจากหัวหน้างานก่อน "
            "ข้อ 5 การลาคลอด พนักงานหญิงลาคลอดได้ 98 วัน โดยบริษัทจ่ายค่าจ้าง 45 วัน"),
    ],
    "ระเบียบสวัสดิการและการเบิกจ่าย (ตัวอย่าง).pdf": [
        (1, "หมวด 1 ค่ารักษาพยาบาล พนักงานเบิกค่ารักษาพยาบาลผู้ป่วยนอกได้ไม่เกิน 3,000 บาทต่อปี "
            "และผู้ป่วยในไม่เกิน 50,000 บาทต่อปี ต้องยื่นใบเสร็จตัวจริงภายใน 30 วันนับจากวันที่รักษา"),
        (2, "หมวด 2 ค่าเดินทางไปปฏิบัติงานนอกสถานที่ เบิกค่าที่พักได้ไม่เกิน 1,500 บาทต่อคืน "
            "และเบี้ยเลี้ยง 400 บาทต่อวัน การเดินทางโดยเครื่องบินต้องได้รับอนุมัติจากผู้อำนวยการฝ่ายล่วงหน้า "
            "หมวด 3 เงินโบนัส บริษัทพิจารณาจ่ายโบนัสประจำปีตามผลประกอบการและผลการประเมิน "
            "โดยพนักงานต้องผ่านการทดลองงานแล้วเท่านั้น"),
        (3, "หมวด 4 การทำงานจากที่บ้าน (WFH) พนักงานทำงานจากที่บ้านได้สูงสุด 2 วันต่อสัปดาห์ "
            "ต้องแจ้งหัวหน้างานล่วงหน้า 1 วัน และต้องพร้อมติดต่อได้ในเวลาทำงานปกติ "
            "หมวด 5 การติดต่อ ฝ่ายทรัพยากรบุคคล โทร 02-000-0000 อีเมล hr@abc.example"),
    ],
}

# ---------- ฟังก์ชัน RAG ----------
def get_client():
    key = st.session_state.get("api_key") or os.getenv("GEMINI_API_KEY")
    if not key:
        return None
    return genai.Client(api_key=key)

def read_pdf(file):
    reader = PdfReader(file)
    return [(i + 1, (p.extract_text() or "").strip()) for i, p in enumerate(reader.pages)]

def chunk_pages(docs, size=700, overlap=100):
    chunks = []
    for name, pages in docs.items():
        for page, text in pages:
            start = 0
            while start < len(text):
                piece = text[start:start + size].strip()
                if piece:
                    chunks.append({"source": name, "page": page, "text": piece})
                start += size - overlap
    return chunks

def embed(client, texts, task):
    vecs = []
    for i in range(0, len(texts), 50):
        r = client.models.embed_content(
            model=EMBED_MODEL, contents=texts[i:i + 50],
            config=types.EmbedContentConfig(task_type=task))
        vecs += [e.values for e in r.embeddings]
    v = np.array(vecs, dtype="float32")
    return v / np.linalg.norm(v, axis=1, keepdims=True)

def retrieve(client, query, chunks, matrix, k=4):
    q = embed(client, [query], "RETRIEVAL_QUERY")[0]
    scores = matrix @ q
    idx = np.argsort(-scores)[:k]
    return [{**chunks[i], "score": float(scores[i])} for i in idx]

SYSTEM = """คุณคือผู้ช่วยตอบคำถามเรื่องระเบียบและสวัสดิการขององค์กร
กฎ:
1. ตอบจาก "เอกสารอ้างอิง" ที่ให้มาเท่านั้น ห้ามเดาหรือใช้ความรู้ภายนอก
2. ถ้าเอกสารไม่มีข้อมูลที่ตอบได้ ให้ตอบว่า "ไม่พบข้อมูลนี้ในเอกสาร" และแนะนำให้ติดต่อฝ่าย HR
3. ตอบเป็นภาษาไทยสุภาพ กระชับ ชัดเจน
4. ท้ายประโยคที่อ้างข้อมูล ให้ใส่อ้างอิงในรูปแบบ [ชื่อไฟล์ หน้า X]"""

def answer(client, query, hits):
    ctx = "\n\n".join(f"[{h['source']} หน้า {h['page']}]\n{h['text']}" for h in hits)
    prompt = f"เอกสารอ้างอิง:\n{ctx}\n\nคำถาม: {query}"
    r = client.models.generate_content(
        model=LLM_MODEL, contents=prompt,
        config=types.GenerateContentConfig(system_instruction=SYSTEM, temperature=0.1))
    return r.text

def log(row):
    new = not os.path.exists(LOG_FILE)
    with open(LOG_FILE, "a", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["time", "question", "answer", "top_source", "top_score", "latency_s", "feedback"])
        if new:
            w.writeheader()
        w.writerow(row)

# ---------- UI ----------
st.set_page_config(page_title="Policy Q&A Assistant", page_icon="📚")
st.title("📚 ผู้ช่วยตอบคำถามระเบียบองค์กร")
st.caption("RAG: ค้นเอกสาร → สกัดคำตอบ → อ้างอิงหน้า")

with st.sidebar:
    st.header("⚙️ ตั้งค่า")
    st.session_state["api_key"] = st.text_input(
        "Gemini API Key", type="password", value=st.session_state.get("api_key", ""),
        help="ขอฟรีที่ aistudio.google.com/apikey (หรือตั้ง env GEMINI_API_KEY)")
    use_sample = st.checkbox("ใช้เอกสารตัวอย่าง", value=True)
    uploads = st.file_uploader("อัปโหลด PDF คู่มือ/นโยบาย", type="pdf", accept_multiple_files=True)
    top_k = st.slider("จำนวนชิ้นเอกสารที่ดึง (top-k)", 2, 8, 4)
    if st.button("🗑️ ล้างแชต"):
        st.session_state.messages = []
    if os.path.exists(LOG_FILE):
        df = pd.read_csv(LOG_FILE)
        st.divider()
        st.metric("คำถามทั้งหมด", len(df))
        st.metric("เวลาตอบเฉลี่ย (วินาที)", round(df["latency_s"].mean(), 2))
        fb = df["feedback"].dropna()
        if len(fb):
            st.metric("ถูกใจ (👍)", f"{(fb == 'up').mean() * 100:.0f}%")
        st.download_button("⬇️ โหลด log (วัดผล)", df.to_csv(index=False).encode("utf-8-sig"), "qa_log.csv")

client = get_client()
if client is None:
    st.info("👈 ใส่ Gemini API Key ที่แถบด้านซ้ายก่อนเริ่มใช้งาน")
    st.stop()

# สร้างดัชนีเอกสาร (ทำใหม่เมื่อชุดเอกสารเปลี่ยน)
docs = dict(SAMPLE_DOCS) if use_sample else {}
for f in uploads or []:
    docs[f.name] = read_pdf(f)
if not docs:
    st.warning("ยังไม่มีเอกสาร: เปิดใช้เอกสารตัวอย่างหรืออัปโหลด PDF")
    st.stop()

sig = tuple((n, len(p)) for n, p in docs.items())
if st.session_state.get("sig") != sig:
    with st.spinner("กำลังสร้างดัชนีเอกสาร..."):
        chunks = chunk_pages(docs)
        if not chunks:
            st.error("อ่านข้อความจาก PDF ไม่ได้ (อาจเป็นไฟล์สแกน)")
            st.stop()
        st.session_state.update(sig=sig, chunks=chunks, matrix=embed(client, [c["text"] for c in chunks], "RETRIEVAL_DOCUMENT"))
    st.sidebar.success(f"ดัชนีพร้อม: {len(st.session_state.chunks)} ชิ้น")

st.session_state.setdefault("messages", [])

def show_sources(hits):
    with st.expander("📎 แหล่งอ้างอิง"):
        for h in hits:
            st.markdown(f"**{h['source']} — หน้า {h['page']}** (ความเกี่ยวข้อง {h['score']:.2f})")
            st.caption(h["text"])

for i, m in enumerate(st.session_state.messages):
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m["role"] == "assistant":
            show_sources(m["hits"])
            c1, c2, _ = st.columns([1, 1, 8])
            if c1.button("👍", key=f"up{i}"):
                m["fb"] = "up"
            if c2.button("👎", key=f"down{i}"):
                m["fb"] = "down"
            if m.get("fb"):
                st.caption("ขอบคุณสำหรับ feedback")

if not st.session_state.messages:
    st.markdown("**ลองถาม:** ลาป่วยได้กี่วัน? · เบิกค่ารักษาพยาบาลได้เท่าไหร่? · WFH ได้กี่วันต่อสัปดาห์? · ลาพักร้อนต้องแจ้งล่วงหน้ากี่วัน?")

if q := st.chat_input("พิมพ์คำถามเกี่ยวกับระเบียบ/สวัสดิการ..."):
    st.session_state.messages.append({"role": "user", "content": q})
    with st.chat_message("user"):
        st.markdown(q)
    with st.chat_message("assistant"):
        with st.spinner("กำลังค้นหาและเรียบเรียงคำตอบ..."):
            t0 = time.time()
            try:
                hits = retrieve(client, q, st.session_state.chunks, st.session_state.matrix, top_k)
                ans = answer(client, q, hits)
            except Exception as e:
                st.error(f"เกิดข้อผิดพลาด: {e}")
                st.stop()
            dt = time.time() - t0
        st.markdown(ans)
        show_sources(hits)
        st.caption(f"⏱️ {dt:.1f} วินาที")
    st.session_state.messages.append({"role": "assistant", "content": ans, "hits": hits})
    log({"time": datetime.datetime.now().isoformat(timespec="seconds"), "question": q, "answer": ans,
         "top_source": f"{hits[0]['source']} p.{hits[0]['page']}", "top_score": round(hits[0]["score"], 3),
         "latency_s": round(dt, 2), "feedback": ""})
    st.rerun()
