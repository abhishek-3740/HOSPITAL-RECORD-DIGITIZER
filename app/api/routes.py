from fastapi import APIRouter, UploadFile, File, HTTPException
from fastapi.responses import FileResponse
import shutil
import os
import uuid
from pathlib import Path

from app.pipeline.orchestrator import process_document

router = APIRouter()

@router.post("/process")
async def process_upload(file: UploadFile = File(...)):
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file uploaded")

    # Generate a unique ID to prevent files from overwriting each other
    file_id = str(uuid.uuid4())[:8]
    ext = Path(file.filename).suffix
    
    input_path = os.path.join("data/uploads", f"upload_{file_id}{ext}")
    output_filename = f"processed_{file_id}.xlsx"
    output_path = os.path.join("data/exports", output_filename)

    try:
        # Save the uploaded image locally
        with open(input_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        # Trigger the main vision and OCR pipeline
        result_excel_path = process_document(input_path, output_path)
        
        # Return the generated Excel file to the user
        return FileResponse(
            path=result_excel_path,
            filename=output_filename,
            media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        )
        
    except Exception as e:
        print(f"API Error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))