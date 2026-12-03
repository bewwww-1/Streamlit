# AI Knowledge Base & Policy Q&A Assistant (RAG)

IT232 AI Transformation Project - หัวข้อ 7

ผู้ช่วยตอบคำถามระเบียบ สวัสดิการ และคู่มือองค์กรด้วย RAG พร้อมอ้างอิงชื่อไฟล์และหน้า

## Workflow
พนักงานพิมพ์คำถาม → Embedding ค้นหาชิ้นเอกสารที่เกี่ยวข้อง → Gemini สกัดคำตอบ (ตอบจากเอกสารเท่านั้น) → แสดงคำตอบ + แหล่งอ้างอิง + ปุ่ม feedback

## วิธีรัน
```
pip install -r requirements.txt
streamlit run app.py
```
ใส่ Gemini API Key ที่แถบด้านซ้าย (หรือตั้งตัวแปร `GEMINI_API_KEY`)

## Deploy (Streamlit Community Cloud)
1. Push repo นี้ขึ้น GitHub
2. ไปที่ share.streamlit.io → New app → เลือก repo และไฟล์ `app.py`
3. Advanced settings → Secrets ใส่ `GEMINI_API_KEY = "your-key"`

## Tech
Streamlit, Google Gemini (gemini-embedding-001 + gemini-2.5-flash), pypdf, NumPy
