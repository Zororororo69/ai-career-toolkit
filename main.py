import os
import io
import PyPDF2
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, UploadFile, File
from groq import Groq
from pydantic import BaseModel

# --- Setup ---
load_dotenv()
app = FastAPI()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# --- Models ---
class ChatRequest(BaseModel):
    name: str
    experience: str
    skills: str
    message: str

class InterviewRequest(BaseModel):
    skills: str
    experience: str
    job_role: str

# --- Routes ---
@app.get("/")
def home():
    return {"message": "AI Career Toolkit API"}

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/chat")
def chat(text: str):
    if not text or text.strip() == "":
        raise HTTPException(status_code=400, detail="Text cannot be empty!")
    try:
        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {"role": "system", "content": "You are an expert AI/ML engineer mentor. Help beginners learn AI and backend development. Keep answers simple, short and practical."},
                {"role": "user", "content": text}
            ]
        )
        return {"response": response.choices[0].message.content}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"AI service error: {str(e)}")

@app.post("/career-advice")
def career_advice(request: ChatRequest):
    if not request.message.strip():
        raise HTTPException(status_code=400, detail="Message cannot be empty!")
    try:
        prompt = f"My name is {request.name}. I have {request.experience} experience. My skills are {request.skills}. My question is: {request.message}"
        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {"role": "system", "content": "You are a career advisor for AI/ML engineers. Give practical, specific advice."},
                {"role": "user", "content": prompt}
            ]
        )
        return {"response": response.choices[0].message.content}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"AI service error: {str(e)}")

@app.post("/analyze-resume")
async def analyze_resume(file: UploadFile = File(...)):
    if not file.filename.endswith((".txt", ".pdf")):
        raise HTTPException(status_code=400, detail="Only .txt and .pdf files supported!")
    try:
        content = await file.read()
        if file.filename.endswith(".pdf"):
            pdf_reader = PyPDF2.PdfReader(io.BytesIO(content))
            resume_text = ""
            for page in pdf_reader.pages:
                resume_text += page.extract_text()
        else:
            resume_text = content.decode("utf-8")
        if not resume_text.strip():
            raise HTTPException(status_code=400, detail="Resume file is empty!")
        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {"role": "system", "content": """You are an expert resume analyzer. 
                When given a resume, analyze it and return:
                1. Key Strengths
                2. Missing Skills
                3. Areas to Improve
                4. Overall Score out of 10
                Be specific and practical."""},
                {"role": "user", "content": f"Analyze this resume:\n\n{resume_text}"}
            ]
        )
        return {"analysis": response.choices[0].message.content}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error analyzing resume: {str(e)}")

@app.post("/interview-prep")
def interview_prep(request: InterviewRequest):
    if not request.skills or not request.job_role:
        raise HTTPException(status_code=400, detail="Skills and job role are required!")
    try:
        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {"role": "system", "content": """You are an expert technical interviewer for AI/ML companies. 
                Generate 5 technical interview questions based on the candidate's skills and experience.
                For each question also provide the ideal answer.
                Format it clearly as Q1, Q2 etc."""},
                {"role": "user", "content": f"Generate interview questions for someone with these skills: {request.skills}, experience: {request.experience}, applying for: {request.job_role}"}
            ]
        )
        return {"interview_questions": response.choices[0].message.content}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error generating questions: {str(e)}")