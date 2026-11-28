from app.agents.pipeline_agent.planning import prepare_request_plan


def test_guided_simple_prompt_preserves_explicit_target_and_task_choice():
    plan = prepare_request_plan(
        session_id="session-1",
        user_message='Run a complete analysis of my dataset. The target column is "churn". Treat this as a classification task.',
        mode="simple",
    )

    assert plan.intent == "run_full_analysis"
    assert plan.target_column == "churn"
    assert plan.task_type == "classification"


def test_simple_prompt_does_not_guess_when_task_language_is_ambiguous():
    plan = prepare_request_plan(
        session_id="session-1",
        user_message="Run a complete analysis of my dataset and compare classification and regression.",
        mode="simple",
    )

    assert plan.task_type is None
