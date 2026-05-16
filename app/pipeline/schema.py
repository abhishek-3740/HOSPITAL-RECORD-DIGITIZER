from pydantic import BaseModel, Field
from typing import Literal, Optional, List

# --- Strict Constraints (Absolute Binary/Medical Fields) ---
GenderType = Literal["MALE", "FEMALE", "Other", "Unknown"]
YesNoType = Literal["YES", "NO", "Unknown"]
DoneType = Literal["DONE", "NOT DONE", "Unknown"]
FindingType = Literal["NORMAL", "NOT DONE", "Unknown"]

class PatientRecord(BaseModel):
    """Pixel-perfect mapping to the April 2026 Sheikhpura CSV format."""
    
    # --- 1. Metadata & Indexing ---
    s_no: Optional[int] = Field(None, alias="S NO")
    regn_no: Optional[str] = Field(None, alias="Regn No")
    date: Optional[str] = Field(None, alias="Date (MM/DD/YYYY)")
    camp_type: Optional[str] = Field(None, alias="TYPES OF CAMP")
    camp_location: Optional[str] = Field(None, alias="Camp Location")

    # --- 2. Demographics & Contact ---
    name: str = Field(..., alias="Name", description="Patient Name")
    age: Optional[int] = Field(None, alias="Age")
    gender: GenderType = Field("Unknown", alias="Gender")
    guardian_name: Optional[str] = Field(None, alias="Fathers Name/ Husband Name")
    
    # Guided Extraction: Let the LLM clean it, but don't force it to fail if it's new.
    address: Optional[str] = Field(
        None, 
        alias="Address ( Ward No, Village, Panchayat, Block, District)",
        description="Extract the address. Correct obvious OCR spelling errors for known villages like 'Sheikhpura', 'Shahari', 'Barbigha', 'Budhauli', etc. Otherwise, output exact OCR."
    )
    contact_no: Optional[str] = Field("NOT GIVEN", alias="Contact No.")
    
    # --- 3. Socio-Economic Status ---
    # Guided Extraction for Enums
    education: str = Field(
        "Unknown", 
        alias="Education",
        description="Try to map to: 'Illiterate', 'Pre Matriculation', 'Matriculation', 'Intermediate', 'Graduate'. If it does not match, output the exact OCR text."
    )
    occupation: str = Field(
        "Unknown", 
        alias="Occupation",
        description="Try to map to: 'HOUSE WIFE', 'PVT. JOB', 'UNEMPOLYED', 'STUDENT', 'PANDIT', 'FARMER', 'SHOPKEEPER', 'LABOUR'. If different, output exact OCR text."
    )
    income: Optional[str] = Field(None, alias="Income (Rs) Per Month")
    religion: str = Field(
        "Unknown", 
        alias="Religion",
        description="Try to map to 'HINDU' or 'MUSLIM'. If another religion is written, output that text."
    )
    children: Optional[int] = Field(None, alias="No. Of Children")

    # --- 4. Habits & Vitals ---
    # Hardcoding defaults for "NOT TAKEN" fields saves massive AI processing time
    tobacco: YesNoType = Field("NO", alias="Tobacco Consumption")
    habit_details: Optional[str] = Field("NO ANY HABITS HISTORY", alias="Habit (Products/Frequency/Duration)")
    hypertension: YesNoType = Field("NO", alias="Hypertension")
    bp: Literal["NOT TAKEN"] = Field("NOT TAKEN", alias="Blood Pressure (mm/hg)")
    diabetic: YesNoType = Field("NO", alias="Diabetic")
    rbs: Literal["NOT TAKEN"] = Field("NOT TAKEN", alias="RBS (mg/dl)")
    weight: Literal["NOT TAKEN"] = Field("NOT TAKEN", alias="Weight (KG)")
    height: Literal["NOT TAKEN"] = Field("NOT TAKEN", alias="Height (CM)")

    # --- 5. Screenings ---
    ove_done: DoneType = Field("DONE", alias="OVE")
    cbe_done: DoneType = Field("NOT DONE", alias="CBE")
    via_done: DoneType = Field("NOT DONE", alias="VIA")
    
    # --- 6. Findings ---
    finding_ove: FindingType = Field("NORMAL", alias="Finding (OVE)")
    finding_cbe: FindingType = Field("NOT DONE", alias="Finding(CBE)")
    finding_via: FindingType = Field("NOT DONE", alias="Finding (VIA)")
    finding_others: Optional[str] = Field(None, alias="Finding (Others)")
    
    # --- 7. Clinical Conclusion ---
    diagnosis: str = Field(
        "NORMAL", 
        alias="Provisional Diagnosis",
        description="Usually 'NORMAL'. If the doctor wrote something else, extract the exact text."
    )
    chief_complain: Optional[str] = Field(None, alias="Chief Complain")
    duration: Optional[str] = Field(None, alias="Duration (Day)")

    class Config:
        populate_by_name = True


class RegistrationSheet(BaseModel):
    """A collection of valid patient records for the LLM output."""
    records: List[PatientRecord]