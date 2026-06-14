from src.rl.bandit_router import BanditRouter, calculate_reward


def test_ucb_tries_each_contextual_arm(tmp_path) -> None:
    router = BanditRouter(tmp_path / "routing.db", seed=1)
    selected = set()
    for index in range(2):
        arm = router.select_arm("debugging")
        selected.add(arm)
        router.record(
            task_id=str(index), task_type="debugging", arm=arm, reward=0.5,
            pass_rate=1.0, latency_ms=5, retries=0, execution_failed=False,
        )
    assert selected == {"debugging_agent", "code_generation_agent"}


def test_reward_components() -> None:
    assert calculate_reward(
        pass_rate=1, all_tests_passed=True, latency_ms=20, latency_threshold_ms=10,
        retries=1, execution_failed=True,
    ) == 0.4
