"""Tests for the Patient model."""

import json
from datetime import datetime, timedelta

import pytest

from src.patients import BloodType, Patient, TriageLevel, VitalSigns


def make_patient(**kwargs) -> Patient:
    defaults = dict(patient_id="P001", name="Jane Doe", age=35)
    defaults.update(kwargs)
    return Patient(**defaults)


def make_vitals(**kwargs) -> VitalSigns:
    defaults = dict(
        heart_rate=80,
        systolic_bp=120,
        diastolic_bp=80,
        respiratory_rate=16,
        oxygen_saturation=98.0,
        temperature=37.0,
    )
    defaults.update(kwargs)
    return VitalSigns(**defaults)


# ---------------------------------------------------------------------------
# VitalSigns.is_critical
# ---------------------------------------------------------------------------

class TestIsCritical:
    def test_normal_vitals_not_critical(self):
        assert not make_vitals().is_critical()

    def test_low_heart_rate_is_critical(self):
        assert make_vitals(heart_rate=35).is_critical()

    def test_high_heart_rate_is_critical(self):
        assert make_vitals(heart_rate=160).is_critical()

    def test_low_sbp_is_critical(self):
        assert make_vitals(systolic_bp=60).is_critical()

    def test_low_spo2_is_critical(self):
        assert make_vitals(oxygen_saturation=88.0).is_critical()

    def test_low_rr_is_critical(self):
        assert make_vitals(respiratory_rate=5).is_critical()


# ---------------------------------------------------------------------------
# Patient.revised_trauma_score
# ---------------------------------------------------------------------------

class TestRevisedTraumaScore:
    def test_returns_none_without_vitals(self):
        p = make_patient()
        assert p.revised_trauma_score(gcs=15) is None

    def test_returns_none_without_sbp(self):
        p = make_patient()
        p.add_vitals(VitalSigns(respiratory_rate=16))
        assert p.revised_trauma_score(gcs=15) is None

    def test_maximum_score(self):
        """GCS=15 -> coded 4, SBP=120 -> coded 4, RR=16 -> coded 4."""
        p = make_patient()
        p.add_vitals(make_vitals(systolic_bp=120, respiratory_rate=16))
        rts = p.revised_trauma_score(gcs=15)
        expected = 0.9368 * 4 + 0.7326 * 4 + 0.2908 * 4
        assert rts == pytest.approx(expected, rel=1e-6)

    def test_critical_patient_low_score(self):
        """GCS=3 -> 0, SBP=0 -> 0, RR=0 -> 0 => RTS=0."""
        p = make_patient()
        p.add_vitals(make_vitals(systolic_bp=0, respiratory_rate=0))
        rts = p.revised_trauma_score(gcs=3)
        assert rts == pytest.approx(0.0)

    def test_intermediate_score(self):
        """GCS=9 -> 3, SBP=80 -> 3, RR=8 -> 2."""
        p = make_patient()
        p.add_vitals(make_vitals(systolic_bp=80, respiratory_rate=8))
        rts = p.revised_trauma_score(gcs=9)
        expected = 0.9368 * 3 + 0.7326 * 3 + 0.2908 * 2
        assert rts == pytest.approx(expected, rel=1e-6)

    def test_uses_latest_vitals(self):
        p = make_patient()
        p.add_vitals(make_vitals(systolic_bp=40, respiratory_rate=0))  # first (bad)
        p.add_vitals(make_vitals(systolic_bp=120, respiratory_rate=16))  # latest (good)
        rts = p.revised_trauma_score(gcs=15)
        expected = 0.9368 * 4 + 0.7326 * 4 + 0.2908 * 4
        assert rts == pytest.approx(expected, rel=1e-6)


# ---------------------------------------------------------------------------
# Patient.time_in_department
# ---------------------------------------------------------------------------

class TestTimeInDepartment:
    def test_returns_timedelta(self):
        p = make_patient()
        delta = p.time_in_department()
        assert isinstance(delta, timedelta)
        assert delta.total_seconds() >= 0

    def test_increases_with_time(self):
        past = datetime(2026, 1, 1, 12, 0, 0)
        p = make_patient(arrival_time=past)
        delta = p.time_in_department()
        assert delta.total_seconds() > 0


# ---------------------------------------------------------------------------
# Patient.to_dict / from_dict (serialization round-trip)
# ---------------------------------------------------------------------------

class TestSerialization:
    def test_round_trip_empty_vitals(self):
        p = make_patient(blood_type=BloodType.O_NEG, triage_level=TriageLevel.IMMEDIATE)
        restored = Patient.from_dict(p.to_dict())
        assert restored.patient_id == p.patient_id
        assert restored.name == p.name
        assert restored.age == p.age
        assert restored.blood_type == p.blood_type
        assert restored.triage_level == p.triage_level
        assert restored.arrival_time == p.arrival_time
        assert restored.vitals_history == []

    def test_round_trip_with_vitals(self):
        p = make_patient()
        v = make_vitals()
        p.add_vitals(v)
        restored = Patient.from_dict(p.to_dict())
        assert len(restored.vitals_history) == 1
        rv = restored.vitals_history[0]
        assert rv.heart_rate == v.heart_rate
        assert rv.systolic_bp == v.systolic_bp
        assert rv.oxygen_saturation == v.oxygen_saturation

    def test_to_dict_is_json_serializable(self):
        p = make_patient(allergies=["penicillin"], medications=["morphine"])
        p.add_vitals(make_vitals())
        # Should not raise
        json_str = json.dumps(p.to_dict())
        data = json.loads(json_str)
        assert data["patient_id"] == p.patient_id

    def test_round_trip_preserves_allergies_and_medications(self):
        p = make_patient(allergies=["penicillin", "aspirin"], medications=["ketamine"])
        restored = Patient.from_dict(p.to_dict())
        assert restored.allergies == ["penicillin", "aspirin"]
        assert restored.medications == ["ketamine"]

    def test_unknown_blood_type_default(self):
        p = make_patient()
        data = p.to_dict()
        del data["blood_type"]
        restored = Patient.from_dict(data)
        assert restored.blood_type == BloodType.UNKNOWN
