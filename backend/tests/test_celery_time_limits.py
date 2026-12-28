from app.config.settings import settings
from app.worker.worker import celery_app
import app.tasks.agent_tasks  # noqa: F401
import app.tasks.analyze  # noqa: F401
import app.tasks.standard_tasks  # noqa: F401
import app.tasks.targetless_tasks  # noqa: F401


def test_all_long_tasks_have_soft_and_hard_limits():
    for name in (
        "run_agent_task",
        "run_standard_automl_task",
        "analyze_dataset",
        "run_targetless_task",
    ):
        task = celery_app.tasks[name]
        assert task.soft_time_limit == settings.CELERY_TASK_SOFT_TIME_LIMIT_SECONDS
        assert task.time_limit > task.soft_time_limit
