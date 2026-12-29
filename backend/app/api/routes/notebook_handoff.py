"""Direct notebook handoff endpoints (Colab via Drive, Kaggle).

Download stays on the existing artifacts export endpoint; these routes
only link provider accounts and transfer the generated notebook into the
user's own Colab/Kaggle account. Every route requires authentication
except the Google OAuth callback, which is protected by the one-time,
user-bound, expiring state plus an HttpOnly browser-binding cookie
created at connect time (CR3-02).
"""
from __future__ import annotations

import logging
from typing import Literal

from urllib.parse import urlsplit

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse, RedirectResponse

from app.api.deps import CurrentUser, DB
from app.config.settings import settings
from app.db import crud
from app.schemas.notebook_handoff import (
    GoogleConnectRequest,
    GoogleConnectResponse,
    KaggleConnectRequest,
    KaggleHandoffStatus,
    NotebookHandoffStatus,
    NotebookOpenResponse,
)
from app.services import notebook_handoff as handoff
from app.services.notebook_handoff import NotebookHandoffError

logger = logging.getLogger(__name__)
router = APIRouter()

# HttpOnly cookie binding the OAuth callback to the browser that
# started connect (CR3-02); scoped to the callback path only.
OAUTH_BINDING_COOKIE = "automl_notebook_oauth"
OAUTH_CALLBACK_PATH = "/api/notebook-handoff/google/callback"


def _binding_cookie_options() -> dict:
    redirect = urlsplit(handoff.google_redirect_uri())
    secure = redirect.scheme.lower() == "https"
    return {
        "httponly": True,
        "secure": secure,
        "samesite": "none" if secure else "lax",
        "path": OAUTH_CALLBACK_PATH,
    }


def _raise(exc: NotebookHandoffError) -> HTTPException:
    return HTTPException(
        status_code=exc.status_code,
        detail={"code": exc.code, "message": exc.message},
    )


def _owned_session(session_id: str, db: DB, current_user: CurrentUser):
    """Return a session only when it belongs to the authenticated user."""
    session = crud.get_session(db, session_id)
    if session is None or str(session.user_id) != str(current_user.id):
        # Do not disclose whether another user's session exists.
        raise HTTPException(status_code=404, detail="Session not found")
    return session


def _owned_run(session_id: str, session, run_id: str, db: DB):
    """Return a run only when it belongs to this session and its owner."""
    run = crud.get_run(db, run_id)
    if (
        run is None
        or str(run.session_id) != str(session_id)
        or str(run.requested_by) != str(session.user_id)
    ):
        raise HTTPException(status_code=404, detail="Notebook not found")
    return run


@router.get("/status", response_model=NotebookHandoffStatus)
def notebook_handoff_status(db: DB, current_user: CurrentUser):
    return handoff.get_status(db, str(current_user.id))


@router.post("/google/connect", response_model=GoogleConnectResponse)
def google_connect(
    db: DB, current_user: CurrentUser, payload: GoogleConnectRequest | None = None
):
    try:
        authorization_url, binding = handoff.start_google_connect(
            db, str(current_user.id), payload.return_to if payload else None
        )
    except NotebookHandoffError as exc:
        raise _raise(exc) from None
    response = JSONResponse({"authorization_url": authorization_url})
    response.set_cookie(
        OAUTH_BINDING_COOKIE, binding, max_age=600, **_binding_cookie_options()
    )
    return response


def _frontend_redirect(result: str, return_to: str | None = None) -> RedirectResponse:
    base = (settings.FRONTEND_URL or "").strip().rstrip("/")
    target = f"{base}{return_to}" if return_to else base
    separator = "&" if "?" in target else "?"
    return RedirectResponse(
        url=f"{target}{separator}notebook_handoff={result}", status_code=302
    )


@router.get("/google/callback")
def google_callback(
    request: Request,
    db: DB,
    code: str | None = None,
    state: str | None = None,
    error: str | None = None,
):
    if error or not code or not state:
        return _frontend_redirect("google_error")
    return_to = None
    try:
        connected, return_to = handoff.complete_google_callback(
            db,
            code,
            state,
            browser_binding=request.cookies.get(OAUTH_BINDING_COOKIE),
        )
    except Exception as exc:  # never leak internals to the redirect
        logger.warning(
            "Google Drive callback failed (error_type=%s)", type(exc).__name__
        )
        connected = False
    response = _frontend_redirect(
        "google_connected" if connected else "google_error", return_to
    )
    response.delete_cookie(
        OAUTH_BINDING_COOKIE, **_binding_cookie_options()
    )
    return response


@router.delete("/google", response_model=dict)
def google_disconnect(db: DB, current_user: CurrentUser):
    # BE-44: return the revocation outcome (incl.
    # revocation_unconfirmed) instead of hiding it behind 204.
    return handoff.disconnect_google(db, str(current_user.id))


@router.post("/kaggle", response_model=KaggleHandoffStatus)
def kaggle_connect(
    payload: KaggleConnectRequest, db: DB, current_user: CurrentUser
):
    try:
        return handoff.connect_kaggle(
            db, str(current_user.id), payload.username, payload.token
        )
    except NotebookHandoffError as exc:
        raise _raise(exc) from None


@router.delete("/kaggle", response_model=dict)
def kaggle_disconnect(db: DB, current_user: CurrentUser):
    return handoff.disconnect_kaggle(db, str(current_user.id))


@router.post(
    "/sessions/{session_id}/runs/{run_id}/open/{provider}",
    response_model=NotebookOpenResponse,
)
def open_run_notebook(
    session_id: str,
    run_id: str,
    provider: Literal["colab", "kaggle"],
    db: DB,
    current_user: CurrentUser,
):
    session = _owned_session(session_id, db, current_user)
    run = _owned_run(session_id, session, run_id, db)
    if run.status not in {"succeeded", "partially_completed"}:
        raise HTTPException(
            status_code=409,
            detail={
                "code": "run_not_completed",
                "message": "Wait for the run to finish before opening its notebook.",
            },
        )
    try:
        return handoff.open_notebook(
            db, str(current_user.id), session, run, provider
        )
    except NotebookHandoffError as exc:
        raise _raise(exc) from None
