import inspect
import app.main as main
from app.worker.worker import celery_app

def test_beat_is_production_scheduler_and_lifespan_loop_is_local_only():
    assert "maintenance" in celery_app.conf.beat_schedule
    src = inspect.getsource(main.lifespan)
    assert "is_remote_deployment(settings)" in src
