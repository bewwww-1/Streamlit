"""Vercel serverless function: RAG (Gemini embeddings + generation). ไม่ต้องติดตั้งแพ็กเกจเพิ่ม"""
from http.server import BaseHTTPRequestHandler
import json, os, math, time, hashlib, urllib.request, urllib.error

BASE = "https://generativelanguage.googleapis.com/v1beta/models/"
# เรียงตามลำดับที่จะลอง ถ้ารุ่นแรกคนใช้เยอะจะสลับไปรุ่นถัดไป
MODELS = ["gemini-3.8-flash", "gemini-3.6-flash", "gemini-3.5-flash-lite"]
SYSTEM = """คุณคือผู้ช่วยตอบคำถามเรื่องระเบียบและสวัสดิการขององค์กร
กฎ:
1. ตอบจาก "เอกสารอ้างอิง" ที่ให้มาเท่านั้น ห้ามเดาหรือใช้ความรู้ภายนอก
2. ถ้าเอกสารไม่มีข้อมูลที่ตอบได้ ให้ตอบว่า "ไม่พบข้อมูลนี้ในเอกสาร" และแนะนำให้ติดต่อฝ่าย HR
3. ตอบเป็นภาษาไทยสุภาพ กระชับ ชัดเจน
4. ท้ายประโยคที่อ้างข้อมูล ให้ใส่อ้างอิงในรูปแบบ [ชื่อไฟล์ หน้า X]"""

SAMPLE = {
 "คู่มือพนักงาน ABC (ตัวอย่าง)": [
  (1, "ข้อ 1 วันและเวลาทำงาน บริษัทกำหนดเวลาทำงานปกติ วันจันทร์ถึงศุกร์ เวลา 08:30-17:30 น. พักกลางวัน 1 ชั่วโมง พนักงานที่มาสายเกิน 15 นาที 3 ครั้งต่อเดือน จะถูกตักเตือนเป็นลายลักษณ์อักษร"),
  (2, "ข้อ 2 การลาป่วย พนักงานลาป่วยได้ปีละไม่เกิน 30 วันทำงานโดยได้รับค่าจ้าง หากลาตั้งแต่ 3 วันทำงานขึ้นไป ต้องแนบใบรับรองแพทย์ ข้อ 3 การลาพักร้อน พนักงานที่ทำงานครบ 1 ปี มีสิทธิลาพักร้อน 10 วันต่อปี ต้องแจ้งหัวหน้างานล่วงหน้าอย่างน้อย 3 วันทำงาน และสะสมได้ไม่เกิน 5 วัน"),
  (3, "ข้อ 4 การลากิจ ลากิจได้ปีละ 5 วันโดยได้รับค่าจ้าง ต้องได้รับอนุมัติจากหัวหน้างานก่อน ข้อ 5 การลาคลอด พนักงานหญิงลาคลอดได้ 98 วัน โดยบริษัทจ่ายค่าจ้าง 45 วัน")],
 "ระเบียบสวัสดิการและการเบิกจ่าย (ตัวอย่าง)": [
  (1, "หมวด 1 ค่ารักษาพยาบาล พนักงานเบิกค่ารักษาพยาบาลผู้ป่วยนอกได้ไม่เกิน 3,000 บาทต่อปี และผู้ป่วยในไม่เกิน 50,000 บาทต่อปี ต้องยื่นใบเสร็จตัวจริงภายใน 30 วันนับจากวันที่รักษา"),
  (2, "หมวด 2 ค่าเดินทางไปปฏิบัติงานนอกสถานที่ เบิกค่าที่พักได้ไม่เกิน 1,500 บาทต่อคืน และเบี้ยเลี้ยง 400 บาทต่อวัน การเดินทางโดยเครื่องบินต้องได้รับอนุมัติจากผู้อำนวยการฝ่ายล่วงหน้า หมวด 3 เงินโบนัส บริษัทพิจารณาจ่ายโบนัสประจำปีตามผลประกอบการและผลการประเมิน โดยพนักงานต้องผ่านการทดลองงานแล้วเท่านั้น"),
  (3, "หมวด 4 การทำงานจากที่บ้าน (WFH) พนักงานทำงานจากที่บ้านได้สูงสุด 2 วันต่อสัปดาห์ ต้องแจ้งหัวหน้างานล่วงหน้า 1 วัน และต้องพร้อมติดต่อได้ในเวลาทำงานปกติ หมวด 5 การติดต่อ ฝ่ายทรัพยากรบุคคล โทร 02-000-0000 อีเมล hr@abc.example")],
}
CACHE = {}  # sha1(text) -> เวกเตอร์ (ใช้ซ้ำเมื่อ instance ยังอุ่นอยู่)

def call(model_action, body, timeout=50):
    req = urllib.request.Request(BASE + model_action, json.dumps(body).encode(),
        {"Content-Type": "application/json", "x-goog-api-key": os.environ["GEMINI_API_KEY"]})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        # แสดงชื่อโมเดลและเหตุผลจาก Google เพื่อให้หาสาเหตุได้
        detail = e.read().decode("utf-8", "replace")[:300]
        err = RuntimeError(f"Gemini {e.code} ({model_action}): {detail}")
        err.code = e.code
        raise err

def generate(body):
    for i, model in enumerate(MODELS):
        try:
            return call(f"{model}:generateContent", body, timeout=15)
        except (RuntimeError, OSError) as e:
            # ลองรุ่นถัดไปเฉพาะกรณีชั่วคราว (คนใช้เยอะ/โควตาเต็ม/หมดเวลา) หรือไม่พบรุ่น
            code = getattr(e, "code", None)
            if i == len(MODELS) - 1 or code not in (None, 404, 429, 500, 503, 504):
                raise
            time.sleep(1)

def embed(texts, task):
    out = []
    for i in range(0, len(texts), 100):
        reqs = [{"model": "models/gemini-embedding-001", "content": {"parts": [{"text": t}]},
                 "taskType": task, "outputDimensionality": 768} for t in texts[i:i+100]]
        out += [e["values"] for e in call("gemini-embedding-001:batchEmbedContents", {"requests": reqs})["embeddings"]]
    return out

def norm(v):
    n = math.sqrt(sum(x * x for x in v)) or 1
    return [x / n for x in v]

def chunk(docs, size=700, overlap=100):
    cs = []
    for name, pages in docs.items():
        for page, text in pages:
            for s in range(0, len(text), size - overlap):
                t = text[s:s + size].strip()
                if t: cs.append({"source": name, "page": page, "text": t})
    return cs

def rag(p):
    t0 = time.time()
    q = str(p.get("question", "")).strip()[:500]
    if not q: raise ValueError("กรุณาพิมพ์คำถาม")
    docs = {k: v for k, v in SAMPLE.items()} if p.get("useSample", True) else {}
    for d in p.get("docs", [])[:5]:
        docs[str(d["name"])[:80]] = [(int(x["page"]), str(x["text"])) for x in d["pages"][:200]]
    cs = chunk(docs)[:300]
    if not cs: raise ValueError("ยังไม่มีเอกสาร: เปิดใช้เอกสารตัวอย่างหรืออัปโหลด PDF")
    keys = [hashlib.sha1(c["text"].encode()).hexdigest() for c in cs]
    miss = [i for i, k in enumerate(keys) if k not in CACHE]
    if miss:
        for i, v in zip(miss, embed([cs[i]["text"] for i in miss], "RETRIEVAL_DOCUMENT")):
            CACHE[keys[i]] = norm(v)
    qv = norm(embed([q], "RETRIEVAL_QUERY")[0])
    for c, k in zip(cs, keys):
        c["score"] = round(sum(a * b for a, b in zip(qv, CACHE[k])), 3)
    hits = sorted(cs, key=lambda c: -c["score"])[:int(p.get("topK", 4))]
    ctx = "\n\n".join(f"[{h['source']} หน้า {h['page']}]\n{h['text']}" for h in hits)
    r = generate({
        "systemInstruction": {"parts": [{"text": SYSTEM}]},
        "contents": [{"role": "user", "parts": [{"text": f"เอกสารอ้างอิง:\n{ctx}\n\nคำถาม: {q}"}]}],
        "generationConfig": {"thinkingConfig": {"thinkingLevel": "low"}}})
    ans = "".join(x.get("text", "") for x in r["candidates"][0]["content"]["parts"])
    return {"answer": ans, "sources": hits, "latency": round(time.time() - t0, 2)}

class handler(BaseHTTPRequestHandler):
    def do_POST(self):
        try:
            if not os.environ.get("GEMINI_API_KEY"): raise ValueError("ยังไม่ได้ตั้งค่า GEMINI_API_KEY บน Vercel")
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            code, data = 200, rag(body)
        except ValueError as e:
            code, data = 400, {"error": str(e)}
        except Exception as e:
            code, data = 500, {"error": f"เกิดข้อผิดพลาด: {e}"}
        out = json.dumps(data, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.end_headers()
        self.wfile.write(out)
