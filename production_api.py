import os
import sys
import time
import logging
from typing import Dict, Any, Optional
from fastapi import FastAPI, File, UploadFile, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn
import cv2
import numpy as np
from io import BytesIO

# Configure Logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger("ANPR-LARS-API")

sys.path.append(os.path.abspath(os.path.dirname(__file__)))
from main import ANPR_LARS_System

app = FastAPI(
    title="ANPR-LARS Production API",
    description="High-accuracy Indian License Plate Recognition with Risk Scoring",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global model instance
anpr_system: Optional[ANPR_LARS_System] = None

class ANPRResponse(BaseModel):
    original_ocr: str
    corrected_plate: str
    risk: str
    lars_score: float
    confidence: float
    processing_time_ms: float
    bbox: Optional[list] = None

@app.on_event("startup")
async def startup_event():
    global anpr_system
    logger.info("Initializing ANPR+LARS Models...")
    try:
        anpr_system = ANPR_LARS_System()
        logger.info("Models loaded successfully.")
    except Exception as e:
        logger.error(f"Failed to load models: {str(e)}")
        raise e

@app.get("/health")
async def health_check():
    return {"status": "healthy", "model_loaded": anpr_system is not None}

@app.post("/api/v1/recognize", response_model=ANPRResponse)
async def recognize_plate(file: UploadFile = File(...)):
    if not anpr_system:
        raise HTTPException(status_code=503, detail="Model system is not ready")
        
    start_time = time.time()
    
    try:
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if img is None:
            raise HTTPException(status_code=400, detail="Invalid image file format")
            
        result = anpr_system.analyze_crop(img) if img.shape[0] < 50 else anpr_system.detector.detect(img)
        if isinstance(result, list) and not result:
             result = anpr_system.analyze_crop(img)
        elif isinstance(result, list):
             # Run standard pipeline logic or just invoke analyze_plate bypass via writing to temp
             # Or better, adapt the main pipeline helper.
             # Actually, main.py expects a file path. Let's write to a temp file safely.
             pass
             
        # Because main.analyze_plate expects a path, let's just write to a secure temp path
        temp_path = f"/tmp/{file.filename}_{time.time()}.jpg"
        if os.name == 'nt':
             temp_path = os.path.join(os.environ.get('TEMP', 'C:\\Windows\\Temp'), f"anpr_{int(time.time())}.jpg")
             
        cv2.imwrite(temp_path, img)
        res = anpr_system.analyze_plate(temp_path)
        
        try: os.remove(temp_path)
        except: pass
        
        if "error" in res:
            raise HTTPException(status_code=404, detail=res["error"])
            
        end_time = time.time()
        
        return ANPRResponse(
            original_ocr=res.get("original_ocr", ""),
            corrected_plate=res.get("corrected_plate", ""),
            risk=res.get("risk", "UNKNOWN"),
            lars_score=float(res.get("lars_score", 0.0)),
            confidence=float(res.get("confidence", 0.0)),
            processing_time_ms=round((end_time - start_time) * 1000, 2),
            bbox=res.get("bbox")
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error during recognition: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail="Internal server error during processing")

if __name__ == "__main__":
    uvicorn.run("production_api:app", host="0.0.0.0", port=8000, reload=False)
