"""Patient model for the Trauma and Resuscitation Center."""

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Optional


class TriageLevel(Enum):
    IMMEDIATE = 1   # Red: life-threatening
    DELAYED = 2     # Yellow: serious but stable
    MINIMAL = 3     # Green: minor injuries
    EXPECTANT = 4   # Black: unsurvivable or deceased


class BloodType(Enum):
    A_POS = "A+"
    A_NEG = "A-"
    B_POS = "B+"
    B_NEG = "B-"
    AB_POS = "AB+"
    AB_NEG = "AB-"
    O_POS = "O+"
    O_NEG = "O-"
    UNKNOWN = "Unknown"


@dataclass
class VitalSigns:
    heart_rate: Optional[int] = None          # bpm
    systolic_bp: Optional[int] = None         # mmHg
    diastolic_bp: Optional[int] = None        # mmHg
    respiratory_rate: Optional[int] = None    # breaths/min
    oxygen_saturation: Optional[float] = None # %
    temperature: Optional[float] = None       # Celsius
    timestamp: datetime = field(default_factory=datetime.utcnow)

    def is_critical(self) -> bool:
        """Return True if any vital sign is outside critical thresholds."""
        if self.heart_rate is not None and (self.heart_rate < 40 or self.heart_rate > 150):
            return True
        if self.systolic_bp is not None and (self.systolic_bp < 70 or self.systolic_bp > 200):
            return True
        if self.oxygen_saturation is not None and self.oxygen_saturation < 90.0:
            return True
        if self.respiratory_rate is not None and (self.respiratory_rate < 8 or self.respiratory_rate > 30):
            return True
        return False


def _code_gcs(gcs: int) -> float:
    """Convert Glasgow Coma Scale (3-15) to RTS coded value."""
    if gcs >= 13:
        return 4.0
    if gcs >= 9:
        return 3.0
    if gcs >= 6:
        return 2.0
    if gcs >= 4:
        return 1.0
    return 0.0


def _code_sbp(sbp: int) -> float:
    """Convert systolic blood pressure (mmHg) to RTS coded value."""
    if sbp > 89:
        return 4.0
    if sbp >= 76:
        return 3.0
    if sbp >= 50:
        return 2.0
    if sbp > 0:
        return 1.0
    return 0.0


def _code_rr(rr: int) -> float:
    """Convert respiratory rate (breaths/min) to RTS coded value."""
    if 10 <= rr <= 29:
        return 4.0
    if rr > 29:
        return 3.0
    if 6 <= rr <= 9:
        return 2.0
    if 1 <= rr <= 5:
        return 1.0
    return 0.0


@dataclass
class Patient:
    patient_id: str
    name: str
    age: int
    blood_type: BloodType = BloodType.UNKNOWN
    triage_level: TriageLevel = TriageLevel.MINIMAL
    arrival_time: datetime = field(default_factory=datetime.utcnow)
    vitals_history: list[VitalSigns] = field(default_factory=list)
    allergies: list[str] = field(default_factory=list)
    medications: list[str] = field(default_factory=list)
    notes: str = ""

    def add_vitals(self, vitals: VitalSigns) -> None:
        """Record a new set of vital signs and update triage if critical."""
        self.vitals_history.append(vitals)
        if vitals.is_critical() and self.triage_level.value > TriageLevel.IMMEDIATE.value:
            self.triage_level = TriageLevel.IMMEDIATE

    def latest_vitals(self) -> Optional[VitalSigns]:
        """Return the most recently recorded vital signs."""
        return self.vitals_history[-1] if self.vitals_history else None

    def revised_trauma_score(self, gcs: int) -> Optional[float]:
        """Calculate the Revised Trauma Score (RTS) using TRISS methodology.

        RTS = 0.9368*GCS_coded + 0.7326*SBP_coded + 0.2908*RR_coded

        Requires the Glasgow Coma Scale (GCS, range 3-15) supplied by the
        caller, plus systolic blood pressure and respiratory rate from the
        most recently recorded vital signs.

        Returns None if the required vitals have not yet been recorded.
        A higher RTS (max ~7.84) indicates a less severe injury; values
        below 4 are associated with significantly increased mortality.
        """
        vitals = self.latest_vitals()
        if vitals is None or vitals.systolic_bp is None or vitals.respiratory_rate is None:
            return None

        gcs_coded = _code_gcs(gcs)
        sbp_coded = _code_sbp(vitals.systolic_bp)
        rr_coded = _code_rr(vitals.respiratory_rate)

        return 0.9368 * gcs_coded + 0.7326 * sbp_coded + 0.2908 * rr_coded

    def time_in_department(self) -> timedelta:
        """Return the elapsed time since the patient arrived."""
        return datetime.utcnow() - self.arrival_time

    def to_dict(self) -> dict:
        """Serialize the patient to a JSON-compatible dictionary."""
        return {
            "patient_id": self.patient_id,
            "name": self.name,
            "age": self.age,
            "blood_type": self.blood_type.value,
            "triage_level": self.triage_level.name,
            "arrival_time": self.arrival_time.isoformat(),
            "vitals_history": [
                {
                    "heart_rate": v.heart_rate,
                    "systolic_bp": v.systolic_bp,
                    "diastolic_bp": v.diastolic_bp,
                    "respiratory_rate": v.respiratory_rate,
                    "oxygen_saturation": v.oxygen_saturation,
                    "temperature": v.temperature,
                    "timestamp": v.timestamp.isoformat(),
                }
                for v in self.vitals_history
            ],
            "allergies": list(self.allergies),
            "medications": list(self.medications),
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Patient":
        """Restore a Patient from a dictionary produced by to_dict()."""
        vitals_history = [
            VitalSigns(
                heart_rate=v.get("heart_rate"),
                systolic_bp=v.get("systolic_bp"),
                diastolic_bp=v.get("diastolic_bp"),
                respiratory_rate=v.get("respiratory_rate"),
                oxygen_saturation=v.get("oxygen_saturation"),
                temperature=v.get("temperature"),
                timestamp=datetime.fromisoformat(v["timestamp"]),
            )
            for v in data.get("vitals_history", [])
        ]
        return cls(
            patient_id=data["patient_id"],
            name=data["name"],
            age=data["age"],
            blood_type=BloodType(data.get("blood_type", BloodType.UNKNOWN.value)),
            triage_level=TriageLevel[data.get("triage_level", TriageLevel.MINIMAL.name)],
            arrival_time=datetime.fromisoformat(data["arrival_time"]),
            vitals_history=vitals_history,
            allergies=data.get("allergies", []),
            medications=data.get("medications", []),
            notes=data.get("notes", ""),
        )
