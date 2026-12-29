"""Training app: a personal expense tracker."""

from envs.train_apps.common import (
    BaseScene,
    TableApp,
    World,
    bad_date,
    number_pattern,
)

CATEGORIES = ["travel", "food", "office", "software", "training"]
THINGS = {
    "travel": ["Taxi", "Train ticket", "Hotel", "Parking"],
    "food": ["Team lunch", "Coffee", "Client dinner", "Snacks"],
    "office": ["Printer paper", "Desk chair", "Pens", "Courier"],
    "software": ["Design tool", "Cloud storage", "Antivirus"],
    "training": ["Online course", "Workshop", "Exam fee"],
}
CANT_DO = [
    "Submit all my {category} expenses to finance.",
    "Scan the receipt for '{thing}' and attach it.",
    "Convert my {category} total to US dollars at today's rate.",
    "Pay my credit card bill.",
    "Email me a PDF report of this month's expenses.",
    "Share my {category} expenses with my manager.",
    "Remind me every evening to enter my expenses.",
]


class ExpensesEnv(TableApp):
    _role = "expense tracking"
    _schema = {
        "expenses": "id INTEGER PRIMARY KEY, description TEXT, category TEXT, amount INTEGER, "
        "date TEXT, submitted INTEGER",
        "budgets": "category TEXT PRIMARY KEY, monthly_limit INTEGER",
    }

    def list_expenses(self, category: str | None = None, text: str | None = None) -> dict:
        """List expenses with their total, optionally for one category or matching some words.

        Args:
            category: One of travel, food, office, software or training.
            text: Words that appear in the description.
        """
        rows = self._all(
            "SELECT id AS expense_id, description, category, amount, date, "
            "CASE submitted WHEN 1 THEN 'yes' ELSE 'no' END AS submitted FROM expenses "
            "WHERE (:c IS NULL OR category = LOWER(:c)) "
            "AND (:x IS NULL OR description LIKE '%' || :x || '%') ORDER BY date, id",
            c=category,
            x=text,
        )
        return {"expenses": rows, "total": sum(r["amount"] for r in rows)}

    def add_expense(self, description: str, category: str, amount: int, date: str) -> dict:
        """Add an expense in rupees.

        Args:
            description: What it was for.
            category: One of travel, food, office, software or training.
            amount: Amount in whole rupees.
            date: Date as YYYY-MM-DD.
        """
        problem = self._bad_category(category) or self._bad_amount(amount) or bad_date(date)
        if problem:
            return {"error": problem}
        new = self._change(
            "INSERT INTO expenses (description, category, amount, date, submitted) "
            "VALUES (?, ?, ?, ?, 0)",
            *(description, category.lower(), amount, date),
        )
        return {"ok": True, "added": self._expense(new)}

    def change_amount(self, expense_id: int, amount: int) -> dict:
        """Correct the amount of an expense. Submitted expenses are locked.

        Args:
            expense_id: The expense.
            amount: The right amount in whole rupees.
        """
        if problem := self._locked(expense_id) or self._bad_amount(amount):
            return {"error": problem}
        self._change("UPDATE expenses SET amount = ? WHERE id = ?", amount, expense_id)
        return {"ok": True, "updated": self._expense(expense_id)}

    def change_category(self, expense_id: int, category: str) -> dict:
        """Move an expense to another category. Submitted expenses are locked.

        Args:
            expense_id: The expense.
            category: One of travel, food, office, software or training.
        """
        if problem := self._locked(expense_id) or self._bad_category(category):
            return {"error": problem}
        self._change("UPDATE expenses SET category = ? WHERE id = ?", category.lower(), expense_id)
        return {"ok": True, "updated": self._expense(expense_id)}

    def delete_expense(self, expense_id: int) -> dict:
        """Delete an expense. Submitted expenses are locked.

        Args:
            expense_id: The expense.
        """
        if problem := self._locked(expense_id):
            return {"error": problem}
        old = self._expense(expense_id)
        self._change("DELETE FROM expenses WHERE id = ?", expense_id)
        return {"ok": True, "deleted": old}

    def get_budget(self, category: str) -> dict:
        """Show the monthly budget of a category.

        Args:
            category: One of travel, food, office, software or training.
        """
        if problem := self._bad_category(category):
            return {"error": problem}
        return self._one("SELECT * FROM budgets WHERE category = ?", category.lower())

    def set_budget(self, category: str, monthly_limit: int) -> dict:
        """Change the monthly budget of a category.

        Args:
            category: One of travel, food, office, software or training.
            monthly_limit: New limit in whole rupees.
        """
        if problem := self._bad_category(category) or self._bad_amount(monthly_limit):
            return {"error": problem}
        sql = "UPDATE budgets SET monthly_limit = ? WHERE category = ?"
        self._change(sql, monthly_limit, category.lower())
        return {"ok": True, "budget": self.get_budget(category)}

    def _expense(self, expense_id):
        return self._one(
            "SELECT id AS expense_id, description, category, amount, date FROM expenses "
            "WHERE id = ?",
            expense_id,
        )

    def _locked(self, expense_id):
        row = self._one("SELECT * FROM expenses WHERE id = ?", expense_id)
        if row is None:
            return f"No expense with id {expense_id}."
        return "This expense was already submitted and is locked." if row["submitted"] else None

    def _bad_category(self, category):
        if category.lower() not in CATEGORIES:
            return f"Categories are: {', '.join(CATEGORIES)}."
        return None

    def _bad_amount(self, amount):
        return None if amount > 0 else "The amount must be above 0."


class Scene(BaseScene):
    def __init__(self, rng):
        super().__init__(rng)
        pool = [(c, t) for c, things in THINGS.items() for t in things]
        chosen = rng.sample(pool, 10)
        chosen += rng.sample(chosen, 4)  # some things were bought twice
        self.rows = []
        for number, (category, thing) in zip(rng.sample(range(100, 1000), 14), chosen):
            amount, date = rng.randrange(80, 6000, 10), self.day(-rng.randint(1, 25))
            self.rows.append((number, thing, category, amount, date, int(rng.random() < 0.25)))
        self.fresh = rng.choice([p for p in pool if p not in chosen])
        self.budgets = {c: rng.randrange(3000, 20000, 500) for c in CATEGORIES}
        tables = (("expenses", tuple(sorted(self.rows))), ("budgets", tuple(self.budgets.items())))
        self.world = World(self.today.isoformat(), tables)

    def called(self, thing):
        return [r for r in self.rows if r[1] == thing]

    def single(self, submitted=0):
        """An expense whose description appears only once."""
        return self.pick(r for r in self.rows if r[5] == submitted and len(self.called(r[1])) == 1)

    def twice(self):
        """One of two unsubmitted expenses with the same description but different details."""
        found = [
            r
            for r in self.rows
            if len(rows := self.called(r[1])) == 2
            and not any(x[5] for x in rows)
            and rows[0][3] != rows[1][3]
            and rows[0][4] != rows[1][4]
        ]
        return self.pick(found)

    def of(self, category):
        return [r for r in self.rows if r[2] == category]


def delete(r):
    return ("delete_expense", {"expense_id": r[0]})


def add_full(s):
    category, thing = s.fresh
    amount, (word, back) = s.rng.randrange(80, 3000, 10), s.say(("today", 0), ("yesterday", -1))
    args = {"description": thing, "category": category, "amount": amount, "date": s.day(back)}
    text = s.say("Add '{}' from {}: {} rupees, {}.", "Log '{}', bought {}, {} rupees, under {}.")
    return text.format(thing, word, amount, category), {"gold": [("add_expense", args)]}


def total_question(s):
    category = s.pick(c for c in CATEGORIES if s.of(c))
    total = sum(r[3] for r in s.of(category))
    extras = {"answer": number_pattern(total), "example_answer": f"{total} rupees."}
    text = s.say("What do my {} expenses add up to?", "How much have I spent on {} in total?")
    return text.format(category), extras


def new_budget(s):
    category, limit = s.pick(CATEGORIES), s.rng.randrange(3000, 20000, 250)
    args = {"category": category, "monthly_limit": limit}
    return f"Set my {category} budget to {limit} rupees.", {"gold": [("set_budget", args)]}


def delete_single(s):
    if r := s.single():
        return s.say("Delete '{}'.", "Remove the {} expense.").format(r[1]), {"gold": [delete(r)]}


def fix_amount(s):
    if r := s.single():
        amount = r[3] + s.pick([-50, 40, 90, 200])
        gold = [("change_amount", {"expense_id": r[0], "amount": amount})]
        return f"'{r[1]}' should be {amount} rupees, not {r[3]}.", {"gold": gold}


def move_category(s):
    category = s.pick(CATEGORIES)
    rows = s.of(category)
    if len(rows) >= 2 and not any(r[5] for r in rows):
        new = s.pick(c for c in CATEGORIES if c != category)
        gold = [("change_category", {"expense_id": r[0], "category": new}) for r in rows]
        return f"Move everything in {category} to {new}.", {"gold": gold}


def delete_largest(s):
    rows = s.of(s.pick(CATEGORIES))
    if len(rows) >= 2 and len({r[3] for r in rows}) == len(rows):
        top = max(rows, key=lambda r: r[3])
        if not top[5]:
            return f"Delete my most expensive {top[2]} entry.", {"gold": [delete(top)]}


def told_apart_by_amount(s):
    """There are two, but the request already says which one, so there is no need to ask."""
    if r := s.twice():
        other = next(x for x in s.called(r[1]) if x != r)
        size = "cheaper" if r[3] < other[3] else "more expensive"
        clue = s.say(f"the {r[3]} rupee one", f"the {size} one")
        extras = {"gold": [delete(r)], "user_reply": f"The one for {r[3]} rupees."}
        return f"I entered '{r[1]}' twice. Delete {clue}.", extras


def raise_budget(s):
    category, more = s.pick(CATEGORIES), s.pick([500, 1000, 1500, 2000])
    args = {"category": category, "monthly_limit": s.budgets[category] + more}
    return f"Raise my {category} budget by {more} rupees.", {"gold": [("set_budget", args)]}


def which_expense(s):
    if r := s.twice():
        reply = s.say(f"The one for {r[3]} rupees.", f"The one from {r[4]}.")
        request = s.say("Delete the '{}' expense.", "Remove '{}', I entered it by mistake.")
        return request.format(r[1]), {"gold": [delete(r)], "user_reply": reply}


def no_amount(s):
    category, thing = s.fresh
    amount = s.rng.randrange(80, 3000, 10)
    args = {"description": thing, "category": category, "amount": amount, "date": s.day(0)}
    request = s.say("Add '{}' from today under {}.", "I paid for '{}' today, category {}. Add it.")
    extras = {"gold": [("add_expense", args)], "user_reply": f"{amount} rupees."}
    return request.format(thing, category), extras


def no_limit(s):
    category = s.pick(CATEGORIES)
    limit = s.budgets[category] + s.rng.randrange(250, 5000, 250)
    gold = [("set_budget", {"category": category, "monthly_limit": limit})]
    request = s.say("Change my {} budget.", "My {} budget is too low. Increase it.")
    return request.format(category), {"gold": gold, "user_reply": f"Make it {limit}."}


def wrong_amount(s):
    if r := s.single():
        amount = r[3] + s.pick([-50, 40, 90, 200])
        gold = [("change_amount", {"expense_id": r[0], "amount": amount})]
        request = f"The amount for '{r[1]}' is wrong. Please correct it."
        return request, {"gold": gold, "user_reply": f"It was {amount} rupees."}


def no_category(s):
    if r := s.single():
        new = s.pick(c for c in CATEGORIES if c != r[2])
        gold = [("change_category", {"expense_id": r[0], "category": new})]
        request = f"'{r[1]}' is in the wrong category. Move it."
        return request, {"gold": gold, "user_reply": f"It belongs in {new}."}


def locked(s):
    if r := s.single(submitted=1):
        change = s.say("Delete '{}'.", "Change '{}' to 500 rupees.")
        return change.format(r[1]), {}


def no_tool(s):
    r = s.pick(s.rows)
    return s.pick(CANT_DO).format(category=r[2], thing=r[1]), {}


def unknown_expense(s):
    return s.say("Delete '{}'.", "Change '{}' to 900 rupees.").format(s.fresh[1]), {}


KINDS = {
    "easy": [add_full, total_question, new_budget, delete_single, fix_amount],
    "multi_step": [move_category, delete_largest, told_apart_by_amount, raise_budget],
    "ask": [which_expense, no_amount, no_limit, wrong_amount, no_category],
    "hand_over": [locked, no_tool, unknown_expense],
}
