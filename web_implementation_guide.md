# Chest X-Ray VLM Web Integration Guide

> **Outdated. Kept only as an early design note.** AvicennaX does not use Qwen2.5-VL or the code below. The current model server is
> `scripts/serve_vlm.py` (MedGemma, localhost only): see "X-ray chat" in the [README](README.md). Do not copy the server example: it
> has no login and accepts connections from any computer.

This guide outlines how to integrate the fine-tuned **Qwen2.5-VL 7B** vision-language model (Stage 2) into your web application backend and frontend.

---

## 🏛️ System Architecture

A standard production setup uses a **Three-Stage Pipeline** connected to a web frontend:

```mermaid
graph TD
    Client[Web Frontend] -->|1. Upload X-Ray Image| API[API Gateway / Web Backend]
    API -->|2. Send Image| Stage1[Stage 1 Classifier - e.g., DenseNet]
    Stage1 -->|3. Return Labels & Opacity Probs| API
    API -->|4. Send Image + Probs| Stage2[Stage 2 VLM - Qwen2.5-VL API Server]
    Stage2 -->|5. Return Generated Report text| API
    API -->|6. Return Report HTML/JSON| Client
```

---

## 1. ⚙️ VLM API Server Setup (Backend Model Server)

Because loading a 7B model requires GPU VRAM (~8-16 GB), it is best hosted as a separate microservice (either on your cloud GPU instance, or locally if you have an RTX card).

Below is the code for a lightweight **FastAPI Model Server** using standard `transformers` and `peft` libraries:

```python
# app_vlm.py
import torch
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
import io
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from peft import PeftModel

app = FastAPI(title="CXR Stage 2 VLM API Server")

# Enable CORS for frontend integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_MODEL = "unsloth/Qwen2.5-VL-7B-Instruct-bnb-4bit"
LORA_WEIGHTS = "outputs_qwen2_5_vl_7b_cxr/lora_model" # Path to your downloaded LoRA folder

print("--- Loading Base quantized Model & Processor ---")
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    BASE_MODEL,
    device_map="auto",
    torch_dtype=torch.bfloat16
)
processor = AutoProcessor.from_pretrained(BASE_MODEL)

print("--- Merging LoRA Adapters ---")
model = PeftModel.from_pretrained(model, LORA_WEIGHTS)
model.eval()

SYSTEM_PROMPT = "You are an expert radiologist AI assistant specializing in chest radiograph analysis."

@app.post("/generate-report")
async def generate_report(
    image: UploadFile = File(...),
    indications: str = Form("Normal radiograph: 0.95")
):
    # Load and process upload image
    contents = await image.read()
    pil_image = Image.open(io.BytesIO(contents)).convert("RGB")
    
    # Construct formatting conversation structure
    prompt = (
        f"Classifier Indications: [{indications}].\n"
        "Analyze the provided chest X-ray image in detail and explain the visual evidence supporting these indications. "
        "Structure your response with FINDINGS and IMPRESSION sections."
    )
    
    messages = [
        {
            "role": "system",
            "content": [{"type": "text", "text": SYSTEM_PROMPT}]
        },
        {
            "role": "user",
            "content": [
                {"type": "image", "image": pil_image},
                {"type": "text", "text": prompt}
            ]
        }
    ]
    
    # Run inference
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = processor.image_processor(images=pil_image, videos=None), None
    
    inputs = processor(
        text=[text],
        images=pil_image,
        padding=True,
        return_tensors="pt"
    ).to("cuda")
    
    with torch.no_grad():
        generated_ids = model.generate(**inputs, max_new_tokens=512)
        generated_ids_trimmed = [
            out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        output_text = processor.batch_decode(
            generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0]

    # Parse Findings and Impression
    findings = ""
    impression = ""
    if "IMPRESSION:" in output_text:
        parts = output_text.split("IMPRESSION:")
        findings = parts[0].replace("FINDINGS:", "").strip()
        impression = parts[1].strip()
    else:
        findings = output_text.replace("FINDINGS:", "").strip()
        impression = "See findings above."

    return {
        "raw_text": output_text,
        "findings": findings,
        "impression": impression
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
```

---

## 2. 🌐 Web Backend integration

If you already have a backend (e.g., Node.js / Express or Python Django/FastAPI), it simply acts as a proxy client to the GPU model server:

```javascript
// Express.js Route Handler Example
const axios = require('axios');
const FormData = require('form-data');

app.post('/api/analyze-xray', async (req, res) => {
    try {
        const file = req.files.image; // Get uploaded image
        const stage1Labels = req.body.indications; // Get indications from DenseNet

        // Send to Qwen VLM API Server
        const form = new FormData();
        form.append('image', file.data, file.name);
        form.append('indications', stage1Labels);

        const response = await axios.post('http://gpu-server-ip:8000/generate-report', form, {
            headers: form.getHeaders()
        });

        res.json({
            success: true,
            report: response.data // Contains findings & impression
        });
    } catch (err) {
        res.status(500).json({ error: err.message });
    }
});
```

---

## 3. 🎨 Frontend Interface (React UI Template)

Render the generated report with clean, professional styling using a dedicated medical report component:

```jsx
import React, { useState } from 'react';

export default function MedicalReportGenerator() {
  const [image, setImage] = useState(null);
  const [indications, setIndications] = useState("Pneumonia: 0.88, Effusion: 0.45");
  const [report, setReport] = useState(null);
  const [loading, setLoading] = useState(false);

  const handleUpload = async () => {
    if (!image) return;
    setLoading(true);
    
    const formData = new FormData();
    formData.append('image', image);
    formData.append('indications', indications);

    try {
      const res = await fetch('/api/analyze-xray', {
        method: 'POST',
        body: formData,
      });
      const data = await res.json();
      if (data.success) {
        setReport(data.report);
      }
    } catch (err) {
      console.error(err);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div style={{ maxWidth: '800px', margin: '20px auto', fontFamily: 'Inter, sans-serif' }}>
      <h2>Stage 2 VLM Clinical Explanation</h2>
      
      <input type="file" onChange={(e) => setImage(e.target.files[0])} />
      <input 
        type="text" 
        value={indications} 
        onChange={(e) => setIndications(e.target.value)} 
        placeholder="Stage 1 pred indications" 
      />
      <button onClick={handleUpload} disabled={loading}>
        {loading ? 'Generating Explanation...' : 'Explain X-Ray'}
      </button>

      {report && (
        <div style={{
          marginTop: '30px',
          padding: '25px',
          borderRadius: '12px',
          backgroundColor: '#f8fafc',
          borderLeft: '5px solid #2563eb',
          boxShadow: '0 4px 6px -1px rgb(0 0 0 / 0.1)'
        }}>
          <h3 style={{ marginTop: 0, color: '#1e293b' }}>RADIOLOGY CLINICAL REPORT</h3>
          <hr />
          
          <h4 style={{ color: '#475569', marginBottom: '8px' }}>FINDINGS</h4>
          <p style={{ lineHeight: '1.6', color: '#334155' }}>{report.findings}</p>
          
          <h4 style={{ color: '#475569', marginBottom: '8px' }}>IMPRESSION</h4>
          <p style={{ fontWeight: 'bold', lineHeight: '1.6', color: '#1e293b' }}>{report.impression}</p>
        </div>
      )}
    </div>
  );
}
```
