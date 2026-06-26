from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any

class Experience(BaseModel):
    title: str
    company: str
    duration_months: int
    description: Optional[str] = None

class Education(BaseModel):
    degree: str
    major: str
    institution: str
    graduation_year: Optional[int] = None

class Candidate(BaseModel):
    candidate_id: str = Field(..., pattern=r"^CAND_[0-9]{7}$")
    name: Optional[str] = None
    email: Optional[str] = None
    skills: List[str] = Field(default_factory=list)
    experience: List[Experience] = Field(default_factory=list)
    education: List[Education] = Field(default_factory=list)
    raw_resume_text: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)

class JobDescription(BaseModel):
    job_id: str
    title: str
    description: str
    required_skills: List[str] = Field(default_factory=list)
    preferred_skills: List[str] = Field(default_factory=list)
    min_experience_years: Optional[int] = None
    education_requirements: Optional[str] = None
