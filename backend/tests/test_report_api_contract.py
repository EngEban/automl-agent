import pytest
from pydantic import ValidationError

from app.api.errors import _validation_detail
from app.schemas.analysis import AnalyzeURLRequest
from app.schemas.chat import ChatRequest
from app.schemas.reports import ReportGenerationRequest, ReportGenerationResponse


@pytest.mark.parametrize("report_mode", ["ai", "experimental"])
def test_report_request_rejects_unsupported_modes(report_mode):
    with pytest.raises(ValidationError):
        ReportGenerationRequest(report_mode=report_mode)

    with pytest.raises(ValidationError):
        ChatRequest(message="Generate a report", report_mode=report_mode)

    with pytest.raises(ValidationError):
        AnalyzeURLRequest(url="https://example.test/data.csv", report_mode=report_mode)


def test_openapi_and_response_schema_advertise_standard_mode_only():
    request_schema = ReportGenerationRequest.model_json_schema()
    response_schema = ReportGenerationResponse.model_json_schema()
    assert request_schema["properties"]["report_mode"]["const"] == "standard"
    assert response_schema["properties"]["report_mode"]["const"] == "standard"

    chat_schema = ChatRequest.model_json_schema()
    url_schema = AnalyzeURLRequest.model_json_schema()
    chat_report_mode = chat_schema["properties"]["report_mode"]["anyOf"][0]
    assert chat_report_mode["const"] == "standard"
    assert url_schema["properties"]["report_mode"]["const"] == "standard"


def test_unsupported_report_mode_error_is_clear_and_safe():
    detail = _validation_detail([{
        "loc": ("body", "report_mode"),
        "type": "literal_error",
    }])
    assert detail == [{
        "loc": ["body", "report_mode"],
        "msg": "Only standard report generation is supported.",
        "type": "literal_error",
    }]
