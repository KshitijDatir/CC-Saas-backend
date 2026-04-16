from fastapi import FastAPI, File, UploadFile, Form
from fastapi.middleware.cors import CORSMiddleware
import os
from dotenv import load_dotenv
import PyPDF2
from io import BytesIO
import tiktoken
from nlp_engine import AIContextEngine, format_output
import requests

# Load environment
load_dotenv(override=True)
FASTROUTER_API_KEY = os.getenv("FASTROUTER_API_KEY")
FASTROUTER_BASE_URL = os.getenv("FASTROUTER_BASE_URL")

# Initialize NLP Engine
nlp_engine = AIContextEngine()

# ============================================================
# UTILITIES
# ============================================================

def count_tokens(text: str) -> int:
    """Accurate token counting"""
    try:
        encoding = tiktoken.get_encoding("cl100k_base")
        tokens = encoding.encode(text)
        return len(tokens)
    except:
        return len(text.split()) * 1

def extract_pdf_text(pdf_file) -> str:
    """Extract text from PDF"""
    try:
        pdf_reader = PyPDF2.PdfReader(pdf_file)
        text = ""
        
        for page in pdf_reader.pages:
            text += page.extract_text()
        
        return text
    except Exception as e:
        raise Exception(f"PDF error: {str(e)}")

def call_fastrouter_for_insights(structured_text: str) -> str:
    """
    Optional: Call LLM for enhanced insights
    """
    headers = {
        "Authorization": f"Bearer {FASTROUTER_API_KEY}",
        "Content-Type": "application/json"
    }
    
    prompt = f"""Based on this structured context, provide 2-3 key actionable insights:

{structured_text}

Keep it brief and practical."""
    
    payload = {
        "model": "gpt-3.5-turbo",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.7,
        "max_tokens": 500
    }
    
    try:
        response = requests.post(
            f"{FASTROUTER_BASE_URL}/chat/completions",
            headers=headers,
            json=payload,
            timeout=30
        )
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"]
    except:
        return ""  # Graceful fallback

# ============================================================
# FASTAPI APP
# ============================================================

app = FastAPI(title="AI Context Compiler - NLP + LLM Hybrid")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def read_root():
    return {
        "status": "operational",
        "system": "Hybrid NLP + LLM",
        "message": "AI Context Compiler - Production Ready"
    }

@app.post("/compile")
async def compile_context(
    text: str = Form(None),
    file: UploadFile = File(None),
    use_llm_insights: bool = Form(False)
):
    """
    Main compilation endpoint using NLP-first approach
    
    Optional: use_llm_insights = True to add LLM-based insights
    """
    
    try:
        # ========== INPUT HANDLING ==========
        input_text = text
        
        if file and file.filename.endswith('.pdf'):
            pdf_content = await file.read()
            input_text = extract_pdf_text(BytesIO(pdf_content))
        
        if not input_text or not input_text.strip():
            return {
                "success": False,
                "error": "No text provided"
            }
        
        # ========== TOKEN ANALYSIS ==========
        original_tokens = count_tokens(input_text)
        
        if original_tokens > 50000:
            return {
                "success": False,
                "error": f"Text too large ({original_tokens} tokens). Max: 50000"
            }
        
        # ========== NLP PROCESSING ==========
        nlp_result = nlp_engine.process(input_text, use_compression=True)
        
        if "error" in nlp_result:
            return {
                "success": False,
                "error": nlp_result["error"]
            }
        
        # ========== FORMAT OUTPUT ==========
        formatted_context = format_output(nlp_result, include_details=True)
        
        # ========== OPTIONAL: LLM INSIGHTS ==========
        llm_insights = ""
        if use_llm_insights:
            llm_insights = call_fastrouter_for_insights(formatted_context)
        
        # ========== TOKEN STATS ==========
        compressed_tokens = count_tokens(formatted_context)
        reduction_percent = ((original_tokens - compressed_tokens) / original_tokens * 100) if original_tokens > 0 else 0
        
        # ========== RESPONSE ==========
        return {
            "success": True,
            "context": formatted_context,
            "llm_insights": llm_insights if use_llm_insights else None,
            "nlp_analysis": {
                "concepts": nlp_result["concepts"],
                "relationships": nlp_result["relationships"],
                "graph_stats": nlp_result["graph_stats"]
            },
            "tokens_original": original_tokens,
            "tokens_compressed": compressed_tokens,
            "reduction_percent": round(reduction_percent, 2),
            "processing_method": "NLP (Primary) + Optional LLM (Insights)"
        }
    
    except Exception as e:
        return {
            "success": False,
            "error": str(e)
        }

@app.post("/compile-nlp-only")
async def compile_nlp_only(
    text: str = Form(None),
    file: UploadFile = File(None)
):
    """
    Pure NLP approach (NO LLM calls - fastest & cheapest)
    """
    
    try:
        input_text = text
        
        if file and file.filename.endswith('.pdf'):
            pdf_content = await file.read()
            input_text = extract_pdf_text(BytesIO(pdf_content))
        
        if not input_text or not input_text.strip():
            return {"success": False, "error": "No text provided"}
        
        original_tokens = count_tokens(input_text)
        nlp_result = nlp_engine.process(input_text, use_compression=True)
        formatted_context = format_output(nlp_result)
        compressed_tokens = count_tokens(formatted_context)
        reduction_percent = ((original_tokens - compressed_tokens) / original_tokens * 100) if original_tokens > 0 else 0
        
        return {
            "success": True,
            "context": formatted_context,
            "tokens_original": original_tokens,
            "tokens_compressed": compressed_tokens,
            "reduction_percent": round(reduction_percent, 2),
            "method": "Pure NLP (No LLM)"
        }
    
    except Exception as e:
        return {"success": False, "error": str(e)}

@app.post("/analyze-graph")
async def analyze_graph(
    text: str = Form(None),
    file: UploadFile = File(None)
):
    """
    Return detailed graph analysis
    """
    
    try:
        input_text = text
        
        if file and file.filename.endswith('.pdf'):
            pdf_content = await file.read()
            input_text = extract_pdf_text(BytesIO(pdf_content))
        
        if not input_text or not input_text.strip():
            return {"success": False, "error": "No text provided"}
        
        nlp_result = nlp_engine.process(input_text)
        
        return {
            "success": True,
            "concepts": nlp_result["concepts"],
            "relationships": nlp_result["relationships"],
            "insights": nlp_result["insights"],
            "graph_stats": nlp_result["graph_stats"]
        }
    
    except Exception as e:
        return {"success": False, "error": str(e)}

if __name__ == "__main__":
    import uvicorn
    # Get port from environment variable (default to 8000 for local dev)
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run("main:app", host="0.0.0.0", port=port, reload=True)
