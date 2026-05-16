import os
import json
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from dotenv import load_dotenv
from .schema import PatientRecord

load_dotenv()

# Upgraded to 70B for superior reasoning and strict JSON adherence (Still Free on Groq)
llm = ChatGroq(
    groq_api_key=os.getenv("GROQ_API_KEY"),
    model_name="llama-3.3-70b-versatile", 
    temperature=0.0, # Zero temperature is mandatory for structured data extraction
    max_tokens=1024
)

parser = PydanticOutputParser(pydantic_object=PatientRecord)

# --- THE IMPROVED PROMPT ---
# We use explicit rule-based prompting to prevent hallucination and guide the spellchecker.
system_prompt = """You are an expert medical data digitizer working for a health camp in Sheikhpura, Bihar, India. 
Your task is to take noisy, messy OCR (Optical Character Recognition) text extracted from a single row of a handwritten patient register and map it cleanly to a strict JSON database schema.

CRITICAL RULES:
1. NO HALLUCINATION: Never invent names, phone numbers, or ages. If a field is blank or completely unreadable, output "Unknown" (for strings) or null (for numbers/optionals).
2. FIX OCR NOISE: OCR often misreads characters. Be smart. 
   - If Age says "4S", correct it to 45.
   - If Sex says "N" or "E", it is likely a misread of "M" or "F".
   - If Name says "R4M KUM4R", correct it to "RAM KUMAR".
3. CONTEXTUAL SPELLING: You are dealing with data from Sheikhpura. Correct village names (e.g., 'Shkhpura' -> 'Sheikhpura', 'Brbigha' -> 'Barbigha', 'Shrari' -> 'Shahari'). Correct occupations (e.g., 'H0use wif' -> 'HOUSE WIFE').
4. BINARY MEDICAL FIELDS: Map sloppy handwriting like 'dn', 'don', 'y' to the exact terms requested in the schema (e.g., 'DONE', 'YES').
5. STRICT DEFAULTS: Vitals like Blood Pressure, RBS, Weight, and Height must remain 'NOT TAKEN' unless explicitly written otherwise.

{format_instructions}

Return ONLY the raw JSON object. Do not include markdown formatting like ```json or any conversational text before or after the JSON.
"""

prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    ("human", "Here is the raw OCR text extracted from this patient's row cell by cell:\n\n{ocr_text}")
])

extraction_chain = prompt | llm | parser

def structure_patient_data(raw_ocr_dictionary: dict) -> dict | None:
    """
    Takes a dictionary of {column_name: raw_text} from PaddleOCR, 
    compiles it into a string, and feeds it to Groq for structuring.
    """
    # Filter out completely empty strings to save LLM context window
    clean_ocr = {col: text for col, text in raw_ocr_dictionary.items() if text.strip()}
    
    # Format the input cleanly for the LLM
    context_text = "\n".join([f"[{col}]: {text}" for col, text in clean_ocr.items()])
    
    if not context_text:
        print("⚠️ Skipped: Row is completely empty.")
        return None
        
    try:
        # Invoke the LLM
        structured_record = extraction_chain.invoke({
            "ocr_text": context_text,
            "format_instructions": parser.get_format_instructions()
        })
        
        # Return as a dictionary ready for Pandas
        return structured_record.model_dump(by_alias=True)
        
    except Exception as e:
        print(f"⚠️ LLM Parsing Error: Failed to structure row. Error: {e}")
        # In a production environment, you might want to save the raw_ocr_dictionary to a "failed_rows" log here
        return None