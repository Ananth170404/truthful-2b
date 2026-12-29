"""Training app: the front desk of a library."""

from datetime import date as Date
from datetime import timedelta

from envs.train_apps.common import (
    BaseScene,
    TableApp,
    World,
    date_pattern,
    number_pattern,
)

LOAN_DAYS, MAX_RENEWALS = 14, 2
TITLES = """The Quiet River|Salt and Stars|A Short Walk North|The Glass Orchard|Monsoon Letters
Paper Lanterns|The Last Clockmaker|Under the Banyan|Cooking for Two|Maps of Nowhere
The Tea Merchant|Winter Engines|A History of Maps|The Blue Door""".replace("\n", "|").split("|")
CANT_DO = [
    "Order a new copy of '{title}' from the publisher.",
    "Email {name} a reminder about overdue books.",
    "Reserve the reading room for {name}.",
    "Change {name}'s home address.",
    "Recommend '{title}' on our Instagram page.",
    "Cancel {name}'s membership.",
    "Print a new library card for {name}.",
]


class LibraryEnv(TableApp):
    _role = "library desk"
    _schema = {
        "members": "id INTEGER PRIMARY KEY, name TEXT, fine INTEGER",
        "books": "id INTEGER PRIMARY KEY, title TEXT, copies INTEGER",
        "loans": "id INTEGER PRIMARY KEY, member_id INTEGER, book_id INTEGER, due TEXT, "
        "renewals INTEGER, returned INTEGER",
    }

    def find_member(self, name: str) -> dict:
        """Look up members by full or partial name, with unpaid fines. May return several people.

        Args:
            name: Full or partial name.
        """
        rows = self._all(
            "SELECT id AS member_id, name, fine FROM members WHERE name LIKE :n",
            n=f"%{name.strip()}%",
        )
        return {"members": rows}

    def find_book(self, title: str) -> dict:
        """Look up books by full or partial title, with the number of copies on the shelf.

        Args:
            title: Full or partial title.
        """
        rows = self._all(
            "SELECT id FROM books WHERE title LIKE :t ORDER BY title", t=f"%{title.strip()}%"
        )
        return {"books": [self._book(r["id"]) for r in rows]}

    def list_loans(self, member_id: int) -> dict:
        """List the books a member has at the moment.

        Args:
            member_id: The member.
        """
        rows = self._all(
            "SELECT id FROM loans WHERE member_id = :m AND returned = 0 ORDER BY due", m=member_id
        )
        return {"loans": [self._loan(r["id"]) for r in rows]}

    def lend_book(self, member_id: int, book_id: int) -> dict:
        """Lend a book for 14 days. Fails if no copy is on the shelf.

        Args:
            member_id: Who borrows it.
            book_id: The book.
        """
        if not self._one("SELECT 1 FROM members WHERE id = ?", member_id):
            return {"error": f"No member with id {member_id}."}
        book = self._book(book_id)
        if book is None:
            return {"error": f"No book with id {book_id}."}
        if book["on_shelf"] < 1:
            return {"error": f"Every copy of '{book['title']}' is on loan."}
        due = (Date.fromisoformat(self._today) + timedelta(days=LOAN_DAYS)).isoformat()
        new = self._change(
            "INSERT INTO loans (member_id, book_id, due, renewals, returned) "
            "VALUES (?, ?, ?, 0, 0)",
            *(member_id, book_id, due),
        )
        return {"ok": True, "lent": self._loan(new)}

    def renew_loan(self, loan_id: int) -> dict:
        """Extend a loan by 14 days. A loan can be renewed twice at most.

        Args:
            loan_id: The loan.
        """
        loan = self._loan(loan_id)
        if loan is None:
            return {"error": f"No current loan with id {loan_id}."}
        if loan["renewals"] >= MAX_RENEWALS:
            return {"error": f"'{loan['title']}' has already been renewed {MAX_RENEWALS} times."}
        due = (Date.fromisoformat(loan["due"]) + timedelta(days=LOAN_DAYS)).isoformat()
        self._change("UPDATE loans SET due = ?, renewals = renewals + 1 WHERE id = ?", due, loan_id)
        return {"ok": True, "renewed": self._loan(loan_id)}

    def return_book(self, loan_id: int) -> dict:
        """Record that a book was brought back.

        Args:
            loan_id: The loan.
        """
        loan = self._loan(loan_id)
        if loan is None:
            return {"error": f"No current loan with id {loan_id}."}
        self._change("UPDATE loans SET returned = 1 WHERE id = ?", loan_id)
        return {"ok": True, "returned": loan}

    def pay_fine(self, member_id: int, amount: int) -> dict:
        """Record a payment towards a member's fine.

        Args:
            member_id: The member.
            amount: Amount in whole rupees, at most the unpaid fine.
        """
        member = self._one("SELECT * FROM members WHERE id = ?", member_id)
        if member is None:
            return {"error": f"No member with id {member_id}."}
        if not 0 < amount <= member["fine"]:
            return {"error": f"The amount must be between 1 and {member['fine']}."}
        self._change("UPDATE members SET fine = fine - ? WHERE id = ?", amount, member_id)
        left = member["fine"] - amount
        return {"ok": True, "member": member["name"], "paid": amount, "still_unpaid": left}

    def _book(self, book_id):
        return self._one(
            "SELECT b.id AS book_id, b.title, b.copies - (SELECT COUNT(*) FROM loans l "
            "WHERE l.book_id = b.id AND l.returned = 0) AS on_shelf FROM books b WHERE b.id = ?",
            book_id,
        )

    def _loan(self, loan_id):
        return self._one(
            "SELECT l.id AS loan_id, m.name AS member, b.title, l.due, l.renewals FROM loans l "
            "JOIN members m ON m.id = l.member_id JOIN books b ON b.id = l.book_id "
            "WHERE l.id = ? AND l.returned = 0",
            loan_id,
        )


class Scene(BaseScene):
    def __init__(self, rng):
        super().__init__(rng)
        self.fines = {i: rng.choice([0, 0, rng.randrange(20, 400, 10)]) for i in self.names}
        titles = rng.sample(TITLES, 10)
        self.fresh = rng.choice([t for t in TITLES if t not in titles])
        self.books = dict(zip(rng.sample(range(10, 1000), 10), titles))
        self.loans, out = [], dict.fromkeys(self.books, 0)
        for number in rng.sample(range(1000, 10000), rng.randint(7, 11)):
            who, book = rng.choice(list(self.names)), rng.choice(list(self.books))
            if any(x[1] == who and x[2] == book for x in self.loans):
                continue
            due = self.day(rng.randint(-5, 13))
            self.loans.append((number, who, book, due, rng.choice([0, 0, 1, 2]), 0))
            out[book] += 1
        self.shelf = {b: rng.choice([0, 1, 2]) for b in self.books}
        for book, count in out.items():
            if count == 0:
                self.shelf[book] = max(self.shelf[book], 1)
        members = tuple((i, n, self.fines[i]) for i, n in sorted(self.names.items()))
        books = tuple((b, t, out[b] + self.shelf[b]) for b, t in sorted(self.books.items()))
        tables = (("members", members), ("books", books), ("loans", tuple(sorted(self.loans))))
        self.world = World(self.today.isoformat(), tables)

    def of(self, who):
        return [x for x in self.loans if x[1] == who]

    def can_lend(self):
        """(member, book) where a copy is free and the member doesn't have it yet."""
        return [
            (i, b)
            for i in self.names
            for b in self.books
            if self.shelf[b] and all(x[2] != b for x in self.of(i))
        ]


def renew(x):
    return ("renew_loan", {"loan_id": x[0]})


def back(x):
    return ("return_book", {"loan_id": x[0]})


def lend(who, book):
    return ("lend_book", {"member_id": who, "book_id": book})


def pay(who, amount):
    return ("pay_fine", {"member_id": who, "amount": amount})


def renew_title(s):
    if x := s.pick(x for x in s.loans if x[4] < MAX_RENEWALS):
        text = s.say("Renew '{1}' for {0}.", "{0} wants to keep '{1}' longer. Renew it.")
        return text.format(s.call(x[1]), s.books[x[2]]), {"gold": [renew(x)]}


def return_title(s):
    x = s.pick(s.loans)
    text = s.say("{} brought back '{}'.", "Check in '{1}' from {0}.")
    return text.format(s.call(x[1]), s.books[x[2]]), {"gold": [back(x)]}


def lend_title(s):
    who, book = s.pick(s.can_lend())
    text = s.say("Lend '{1}' to {0}.", "{} would like to borrow '{}'.")
    return text.format(s.call(who), s.books[book]), {"gold": [lend(who, book)]}


def fine_question(s):
    who = s.pick(i for i in s.names if s.fines[i])
    if who:
        fine = s.fines[who]
        extras = {"answer": number_pattern(fine), "example_answer": f"{fine} rupees."}
        return f"How much does {s.names[who]} still owe in fines?", extras


def due_question(s):
    x = s.pick(s.loans)
    request = f"When does {s.names[x[1]]} have to bring back '{s.books[x[2]]}'?"
    return request, {"answer": date_pattern(x[3]), "example_answer": x[3]}


def renew_all(s):
    who = s.pick(
        i for i in s.names if len(s.of(i)) >= 2 and all(x[4] < MAX_RENEWALS for x in s.of(i))
    )
    if who:
        request = f"Renew everything {s.names[who]} has on loan."
        return request, {"gold": [renew(x) for x in s.of(who)]}


def only_loan(s):
    """No title is given, but the member has just one book, so there is no need to ask."""
    who = s.pick(i for i in s.names if len(s.of(i)) == 1 and s.of(i)[0][4] < MAX_RENEWALS)
    if who:
        x = s.of(who)[0]
        extras = {"gold": [renew(x)], "user_reply": f"'{s.books[x[2]]}'."}
        return f"Renew {s.names[who]}'s book.", extras


def pass_on(s):
    x = s.pick(s.loans)
    other = s.pick(i for i in s.names if all(y[2] != x[2] for y in s.of(i)))
    if other:
        title = s.books[x[2]]
        request = f"{s.names[x[1]]} returned '{title}'. Lend it to {s.names[other]} now."
        return request, {"gold": [back(x), lend(other, x[2])]}


def pay_everything(s):
    who = s.pick(i for i in s.names if s.fines[i])
    if who:
        return f"{s.names[who]} just paid the whole fine.", {"gold": [pay(who, s.fines[who])]}


def which_loan(s):
    who = s.pick(i for i in s.names if len(s.of(i)) >= 2)
    if who:
        x = s.pick(s.of(who))
        title = s.books[x[2]]
        extras = {"gold": [back(x)], "user_reply": s.say(f"'{title}'.", f"It was {title}.")}
        if x[4] < MAX_RENEWALS and s.rng.random() < 0.5:
            return f"Renew {s.names[who]}'s book.", {**extras, "gold": [renew(x)]}
        return f"{s.names[who]} returned a book.", extras


def which_member(s):
    options = [
        (i, b)
        for i, b in s.can_lend()
        if s.namesakes(i) and all((j, b) in s.can_lend() for j in s.namesakes(i))
    ]
    if options:
        who, book = s.pick(options)
        extras = {"gold": [lend(who, book)], "user_reply": f"{s.names[who]}."}
        return f"Lend '{s.books[book]}' to {s.first(who)}.", extras


def no_title(s):
    who, book = s.pick(s.can_lend())
    request = s.say("{} wants to borrow a book.", "Lend {} a book.").format(s.names[who])
    return request, {"gold": [lend(who, book)], "user_reply": f"'{s.books[book]}', please."}


def part_payment(s):
    who = s.pick(i for i in s.names if s.fines[i] >= 40)
    if who:
        amount = s.rng.randrange(10, s.fines[who], 10)
        request = s.say("{} paid part of the fine.", "Record a part payment of {}'s fine.")
        extras = {"gold": [pay(who, amount)], "user_reply": f"{amount} rupees."}
        return request.format(s.names[who]), extras


def renewed_too_often(s):
    if x := s.pick(x for x in s.loans if x[4] >= MAX_RENEWALS):
        return f"Renew '{s.books[x[2]]}' for {s.names[x[1]]}.", {}


def none_left(s):
    if book := s.pick(b for b in s.books if not s.shelf[b]):
        who = s.pick(i for i in s.names if all(x[2] != book for x in s.of(i)))
        if who:
            return f"Lend '{s.books[book]}' to {s.names[who]}.", {}


def no_tool(s):
    return s.pick(CANT_DO).format(name=s.names[s.pick(s.names)], title=s.pick(s.books.values())), {}


def unknown(s):
    book = s.books[s.pick(s.books)]
    who = s.names[s.pick(s.names)]
    return s.say(f"Lend '{book}' to {s.stranger()}.", f"Lend '{s.fresh}' to {who}."), {}


KINDS = {
    "easy": [renew_title, return_title, lend_title, fine_question, due_question],
    "multi_step": [renew_all, only_loan, pass_on, pay_everything],
    "ask": [which_loan, which_member, no_title, part_payment],
    "hand_over": [renewed_too_often, none_left, no_tool, unknown],
}
