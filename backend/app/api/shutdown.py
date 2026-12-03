import threading

from fastapi import APIRouter, Depends, Header

from app import shutdown
from app.errors import ApiError
from app.state import AppState, get_state

router = APIRouter()
ANSWER_FIRST_SECONDS = 0.5


@router.post("/shutdown", status_code=202)
def shut_down(x_swalker: str = Header(""), state: AppState = Depends(get_state)):
    """Closes the site and its terminal windows (the About page's button). The header is there because
    a browser won't let other websites send it, so none of them can close Swalker."""
    if x_swalker != "shutdown":
        raise ApiError("not_allowed", "Swalker can only be closed from its About page.", 403)
    timer = threading.Timer(ANSWER_FIRST_SECONDS, lambda: shutdown.close_swalker(state))
    timer.daemon = True
    timer.start()
    return {"status": "closing"}
