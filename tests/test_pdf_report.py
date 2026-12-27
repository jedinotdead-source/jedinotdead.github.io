"""Тесты генерации PDF-заключения (core/pdf_report)."""

from core.pdf_report import pdf_bytes
from core.risk_engine import PatientData, evaluate, load_thresholds


def test_pdf_bytes_generates_valid_pdf():
    thr = load_thresholds()
    patient = PatientData(
        sex="M",
        weight_kg=92.0,
        height_cm=178.0,
        glucose_mmol=5.9,
        triglycerides_mmol=2.1,
        hdl_mmol=0.95,
        systolic_mmhg=136,
        diastolic_mmhg=88,
        waist_cm=101.0,
    )
    result = evaluate(patient, thresholds=thr)
    raw = pdf_bytes(patient, result, age=49)
    assert isinstance(raw, bytes)
    assert raw.startswith(b"%PDF-")
    assert len(raw) > 2000
