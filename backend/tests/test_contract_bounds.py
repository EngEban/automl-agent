import pytest
from pydantic import ValidationError

from app.schemas.predict import PredictRequest


def test_prediction_records_are_bounded():
    with pytest.raises(ValidationError):
        PredictRequest(records=[])
    with pytest.raises(ValidationError):
        PredictRequest(records=[{}] * 1001)
    with pytest.raises(ValidationError):
        PredictRequest(records=[{}], unexpected=True)
