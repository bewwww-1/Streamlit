# Policy Q&A Assistant (RAG) - Vercel

หน้าเว็บ `index.html` + Python serverless `api/chat.py` (เรียก Gemini ผ่าน REST ไม่ต้องติดตั้งแพ็กเกจ)

## Deploy
1. Push โฟลเดอร์นี้ขึ้น GitHub (ให้ `index.html` และ `api/` อยู่ที่ root ของ repo)
2. vercel.com → Add New Project → เลือก repo → Framework Preset: **Other** → Deploy
3. Settings → Environment Variables เพิ่ม `GEMINI_API_KEY` (ขอฟรีที่ aistudio.google.com/apikey) แล้ว Redeploy

เปิดใช้งานแล้ว API Key อยู่ฝั่งเซิร์ฟเวอร์ ผู้ใช้ไม่ต้องกรอกเอง
