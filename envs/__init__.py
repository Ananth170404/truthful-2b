"""The practice apps."""


def new_env(app: str):
    """Return a fresh environment for the app a task belongs to."""
    if app == "calendar":
        from envs.calendar_app.env import CalendarEnv

        return CalendarEnv()
    if app == "store":
        from envs.store_app.env import StoreEnv

        return StoreEnv()
    raise ValueError(f"Unknown app: {app}")
