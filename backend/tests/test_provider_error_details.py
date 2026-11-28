from app.api.errors import _safe_http_detail


def test_exact_provider_error_detail_is_preserved():
    assert _safe_http_detail(
        409,
        {
            "code": "provider_profile_assigned",
            "message": "Clear Agent assignments before removing this provider profile.",
        },
    ) == {
        "code": "provider_profile_assigned",
        "message": "Clear Agent assignments before removing this provider profile.",
    }


def test_provider_error_with_unrecognized_message_is_replaced():
    detail = _safe_http_detail(
        409,
        {
            "code": "provider_profile_assigned",
            "message": "token=secret at C:\\private\\provider.sql",
        },
    )

    assert detail == "The request conflicts with the current state."
    assert "secret" not in detail
    assert "provider.sql" not in detail


def test_safe_provider_detail_is_bound_to_its_http_status():
    assert _safe_http_detail(
        422,
        {
            "code": "provider_profile_assigned",
            "message": "Clear Agent assignments before removing this provider profile.",
        },
    ) == "Some request details are invalid."
