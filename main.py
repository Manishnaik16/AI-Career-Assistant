import os
from io import BytesIO

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.vectorstores import FAISS

from docx import Document
import PyPDF2

# ======================================================
# ENTER OPENAI API KEY
# ======================================================

api_key = input("Enter OpenAI API Key: ").strip()

if not api_key:
    print("API Key is required")
    exit()

os.environ["GROQ_API_KEY"] = api_key

# ======================================================
# FASTAPI APP
# ======================================================

app = FastAPI(title="AI Career Assistant")

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ======================================================
# AI SETUP
# ======================================================

DB_PATH = "faiss_store"

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

llm = ChatGroq(
    model_name="llama-3.3-70b-versatile",
    temperature=0
)

# ======================================================
# VECTOR DB FUNCTIONS
# ======================================================

def load_vectorstore():

    if os.path.exists(DB_PATH):

        return FAISS.load_local(
            DB_PATH,
            embeddings,
            allow_dangerous_deserialization=True
        )

    return None


def save_vectorstore(vectorstore):

    vectorstore.save_local(DB_PATH)


def store_resume(user_id, text):

    vectorstore = load_vectorstore()

    if vectorstore is None:

        vectorstore = FAISS.from_texts(
            [text],
            embeddings,
            metadatas=[{"user_id": user_id}]
        )

    else:

        vectorstore.add_texts(
            [text],
            metadatas=[{"user_id": user_id}]
        )

    save_vectorstore(vectorstore)


def retrieve_context(user_id, question, k=3):

    vectorstore = load_vectorstore()

    if vectorstore is None:
        return ""

    results = vectorstore.similarity_search(question, k=k)

    filtered_results = []

    for r in results:

        if r.metadata.get("user_id") == user_id:
            filtered_results.append(r.page_content)

    return "\n".join(filtered_results)


def generate_answer(user_id, question):

    context = retrieve_context(user_id, question)

    if not context:
        return "No resume found. Upload resume first."

    prompt = ChatPromptTemplate.from_template(
        """
You are an AI Career Assistant.

Use the resume below to answer professionally.

Resume:
{context}

Question:
{question}

Answer:
"""
    )

    chain = prompt | llm

    response = chain.invoke({
        "context": context,
        "question": question
    })

    return response.content

# ======================================================
# FILE TEXT EXTRACTION
# ======================================================

def extract_text(file: UploadFile):

    filename = file.filename.lower()

    content = file.file.read()

    # TXT
    if filename.endswith(".txt"):

        return content.decode("utf-8")

    # DOCX
    elif filename.endswith(".docx"):

        doc = Document(BytesIO(content))

        return "\n".join(
            [p.text for p in doc.paragraphs]
        )

    # PDF
    elif filename.endswith(".pdf"):

        reader = PyPDF2.PdfReader(BytesIO(content))

        text = ""

        for page in reader.pages:

            extracted = page.extract_text()

            if extracted:
                text += extracted + "\n"

        return text

    else:

        raise HTTPException(
            status_code=400,
            detail="Only PDF, DOCX, TXT supported"
        )

# ======================================================
# REQUEST MODEL
# ======================================================

class QuestionRequest(BaseModel):

    user_id: str
    question: str

# ======================================================
# SIMPLE FRONTEND UI
# ======================================================

@app.get("/", response_class=HTMLResponse)
async def home():

    return """

<!DOCTYPE html>

<html>

<head>

<title>AI Career Assistant</title>

<style>

body{
    font-family: Arial;
    background:#f3f4f6;
    margin:0;
    padding:0;
}

.container{

    width:500px;
    margin:40px auto;
    background:white;
    padding:30px;
    border-radius:12px;
    box-shadow:0px 0px 10px rgba(0,0,0,0.1);
}

h1{
    text-align:center;
    color:#111827;
}

input, textarea{

    width:100%;
    padding:12px;
    margin-top:10px;
    border:1px solid #d1d5db;
    border-radius:8px;
    font-size:15px;
}

button{

    width:100%;
    padding:12px;
    margin-top:15px;
    border:none;
    border-radius:8px;
    background:#2563eb;
    color:white;
    font-size:16px;
    cursor:pointer;
}

button:hover{
    background:#1d4ed8;
}

.answer{

    margin-top:20px;
    background:#eef2ff;
    padding:15px;
    border-radius:10px;
    min-height:80px;
    white-space:pre-wrap;
}

</style>

</head>

<body>

<div class="container">

    <h1>AI Career Assistant</h1>

    <input
        type="text"
        id="user_id"
        placeholder="Enter User ID"
    >

    <input
        type="file"
        id="resume"
    >

    <button onclick="uploadResume()">
        Upload Resume
    </button>

    <textarea
        id="question"
        rows="4"
        placeholder="Ask career questions..."
    ></textarea>

    <button onclick="askQuestion()">
        Ask AI
    </button>

    <div
        class="answer"
        id="answer"
    >
        AI response will appear here...
    </div>

</div>

<script>

async function uploadResume(){

    const userId =
        document.getElementById("user_id").value;

    const file =
        document.getElementById("resume").files[0];

    if(!userId || !file){

        alert("Enter User ID and choose resume");

        return;
    }

    const formData = new FormData();

    formData.append("user_id", userId);

    formData.append("file", file);

    try{

        const response = await fetch(
            "/upload_resume",
            {
                method:"POST",
                body:formData
            }
        );

        const data = await response.json();

        if(response.ok){

            alert(data.message);

        }else{

            alert(data.detail);
        }

    }catch(error){

        console.log(error);

        alert("Error uploading resume");
    }
}

async function askQuestion(){

    const userId =
        document.getElementById("user_id").value;

    const question =
        document.getElementById("question").value;

    if(!userId || !question){

        alert("Please enter all fields");

        return;
    }

    try{

        const response = await fetch(
            "/ask_question",
            {
                method:"POST",

                headers:{
                    "Content-Type":"application/json"
                },

                body:JSON.stringify({
                    user_id:userId,
                    question:question
                })
            }
        );

        const data = await response.json();

        if(response.ok){

            document.getElementById("answer").innerText =
                data.answer;

        }else{

            document.getElementById("answer").innerText =
                data.detail;
        }

    }catch(error){

        console.log(error);

        document.getElementById("answer").innerText =
            "Server Error";
    }
}

</script>

</body>

</html>

"""

# ======================================================
# UPLOAD RESUME API
# ======================================================

@app.post("/upload_resume")
async def upload_resume(

    user_id: str = Form(...),
    file: UploadFile = File(...)

):

    try:

        text = extract_text(file)

        store_resume(user_id, text)

        return {
            "message": "Resume uploaded successfully"
        }

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )

# ======================================================
# ASK QUESTION API
# ======================================================

@app.post("/ask_question")
async def ask_question(request: QuestionRequest):

    try:

        answer = generate_answer(
            request.user_id,
            request.question
        )

        return {
            "answer": answer
        }

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )

# ======================================================
# RUN
# ======================================================

# Run command:
# uvicorn main:app --reload