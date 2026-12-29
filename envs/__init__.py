"""The practice apps."""


def new_env(app: str):
    """Return a fresh environment for the app a task belongs to."""
    if app == "calendar":
        from envs.calendar_app.env import CalendarEnv

        return CalendarEnv()
    if app == "store":
        from envs.store_app.env import StoreEnv

        return StoreEnv()
    if app == "board":
        from envs.train_apps.board import BoardEnv

        return BoardEnv()
    if app == "expenses":
        from envs.train_apps.expenses import ExpensesEnv

        return ExpensesEnv()
    if app == "library":
        from envs.train_apps.library import LibraryEnv

        return LibraryEnv()
    raise ValueError(f"Unknown app: {app}")
