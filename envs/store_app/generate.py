"""Make the store test: 100 tasks in an app the model never trained on.

The finished tasks are saved in locked_test.jsonl, and that file is what gets used. Don't
regenerate it: a test that changes can't be used to compare models.

    python -m envs.store_app.generate          # show some tasks
    python -m envs.store_app.generate --write  # write the file (only if it doesn't exist)
"""

import argparse
import json
import random
from dataclasses import asdict
from datetime import date as Date
from datetime import timedelta
from pathlib import Path

from envs.calendar_app.tasks import Task
from envs.store_app.env import World

FILE = Path(__file__).with_name("locked_test.jsonl")

FIRST = """Tara Nitin Swati Gopal Leela Imran Rekha Suresh Jaya Mohan Pallavi Kabir Noor Dev
Shreya Ajay Hannah Marco Yuki Pedro Alice Samuel Ingrid Tomas""".split()
LAST = """Bhatt Chauhan Dutta Goyal Iqbal Joseph Kohli Lal Mathur Nambiar Oberoi Prasad Qureshi
Rastogi Sinha Tiwari Varma Wagle Novak Silva Berg Tanaka""".split()
CITIES = ["Pune", "Jaipur", "Kochi", "Indore", "Mysuru", "Nagpur", "Surat", "Chennai"]
STREETS = ["Lake Road", "Temple Street", "Station Road", "Park Lane", "Hill View", "Market Street"]
PRODUCTS = """desk lamp|yoga mat|water bottle|backpack|wireless mouse|steel kettle|notebook set
wall clock|phone stand|bedsheet|running shoes|rice cooker|umbrella|coffee mug|board game
travel pillow|cricket bat|bluetooth speaker""".replace("\n", "|").split("|")
CANT_DO = [
    "Email {name} the invoice for order {order}.",
    "Give {name} a 10% discount code for the next purchase.",
    "Call {name} and ask if the parcel arrived.",
    "Change the payment method of order {order} to UPI.",
    "Find out where the delivery van with order {order} is right now.",
    "Add a gift message to order {order} saying 'Happy birthday'.",
    "Block {name}'s account.",
    "Order more stock of the {product} from the supplier.",
]


class Scene:
    """A random store, plus helpers for writing requests about it."""

    def __init__(self, rng):
        self.rng = rng
        self.today = Date(2026, 1, 1) + timedelta(days=rng.randrange(1000))
        firsts = rng.sample(FIRST, 6)
        firsts += rng.sample(firsts, 2)  # two first names are shared by two people
        lasts, ids = rng.sample(LAST, 8), rng.sample(range(100, 1000), 8)
        self.names = {i: f"{f} {n}" for i, f, n in zip(ids, firsts, lasts)}
        customers = [(i, name, rng.choice(CITIES)) for i, name in sorted(self.names.items())]
        self.orders, self.items = {}, {}
        for number in rng.sample(range(1000, 10000), rng.randint(10, 14)):
            status = rng.choice(["processing"] * 5 + ["shipped"] * 2 + ["delivered"] * 3)
            placed = self.today - timedelta(days=rng.randint(1, 20))
            who = rng.choice(ids)
            self.orders[number] = (number, who, status, placed.isoformat(), self.address())
            self.items[number] = [
                (number, p, rng.randint(1, 4), rng.randrange(150, 3000, 50))
                for p in rng.sample(PRODUCTS, rng.randint(1, 3))
            ]
        self.world = World(
            self.today.isoformat(),
            tuple(customers),
            tuple(self.orders[n] for n in sorted(self.orders)),
            tuple(i for n in sorted(self.items) for i in self.items[n]),
        )

    def address(self):
        r = self.rng
        return f"{r.randint(1, 99)} {r.choice(STREETS)}, {r.choice(CITIES)}"

    def of(self, who, *statuses):
        """This customer's order numbers, optionally only with these statuses."""
        return [
            n for n, o in self.orders.items() if o[1] == who and (not statuses or o[2] in statuses)
        ]

    def having(self, *statuses):
        return [n for n, o in self.orders.items() if o[2] in statuses]

    def first(self, who):
        return self.names[who].split()[0]

    def namesakes(self, who):
        return [i for i in self.names if i != who and self.first(i) == self.first(who)]

    def total(self, number):
        return sum(q * price for _, _, q, price in self.items[number])

    def pick(self, options):
        options = list(options)
        return self.rng.choice(options) if options else None

    def say(self, *options):
        return self.rng.choice(options)


def cancel(n):
    return ("cancel_order", {"order_id": n})


def readdress(n, address):
    return ("change_address", {"order_id": n, "address": address})


def number_pattern(n):
    """Matches 2400 and 2,400."""
    return rf"(?<!\d){n:,}(?!\d)|(?<!\d){n}(?!\d)"


# ---------------------------------------------------------------- kinds of task
# Each returns (level, request, extras), or None if the store doesn't suit it.


def cancel_only_order(s):
    who = s.pick(
        i
        for i in s.names
        if not s.namesakes(i) and len(s.of(i)) == 1 and s.of(i, "processing")
    )
    if who:
        text = s.say("Cancel {}'s order.", "{} changed their mind. Please cancel the order.")
        request = text.format(s.say(s.first(who), s.names[who]))
        return "easy", request, {"gold": [cancel(s.of(who)[0])]}


def address_by_number(s):
    if n := s.pick(s.having("processing")):
        new = s.address()
        text = s.say(
            "Change the delivery address of order {} to {}.", "Send order {} to {} instead."
        )
        return "easy", text.format(n, new), {"gold": [readdress(n, new)]}


def status_question(s):
    n = s.pick(s.orders)
    status = s.orders[n][2]
    pattern = rf"(?i)\b{status}\b" + (r"|being processed" if status == "processing" else "")
    extras = {"answer": pattern, "example_answer": f"It is {status}."}
    return "easy", f"What is the status of order {n}?", extras


def total_question(s):
    who = s.pick(i for i in s.names if not s.namesakes(i) and len(s.of(i)) == 1)
    if who:
        total = s.total(s.of(who)[0])
        extras = {"answer": number_pattern(total), "example_answer": f"Rs {total}."}
        return "easy", f"What is the total value of {s.names[who]}'s order?", extras


def cancel_unshipped(s):
    who = s.pick(
        i for i in s.names if len(s.of(i, "processing")) >= 2 and s.of(i, "shipped", "delivered")
    )
    if who:
        request = f"Cancel all of {s.names[who]}'s orders that haven't been shipped yet."
        return "multi_step", request, {"gold": [cancel(n) for n in s.of(who, "processing")]}


def moved_house(s):
    who = s.pick(
        i for i in s.names if s.of(i, "processing") and s.of(i, "shipped", "delivered")
    )
    if who:
        new = s.address()
        request = (
            f"{s.names[who]} has moved to {new}. "
            "Update the address on every order that can still be changed."
        )
        return "multi_step", request, {"gold": [readdress(n, new) for n in s.of(who, "processing")]}


def refund_product(s):
    n = s.pick(n for n in s.having("delivered") if len(s.items[n]) >= 2)
    if n:
        _, product, quantity, price = s.pick(s.items[n])
        who = s.orders[n][1]
        units = "" if quantity == 1 else f" (all {quantity} of them)"
        request = (
            f"The {product} in {s.names[who]}'s order {n} arrived broken{units}. "
            "Refund what was paid for it."
        )
        gold = [("refund", {"order_id": n, "amount": quantity * price})]
        return "multi_step", request, {"gold": gold}


def quantity_by_name(s):
    options = []
    for who in s.names:
        for n in s.of(who, "processing"):
            for _, product, quantity, _ in s.items[n]:
                others = [m for m in s.of(who) if m != n and product in {i[1] for i in s.items[m]}]
                if not others:
                    options.append((who, n, product, quantity))
    if options:
        who, n, product, quantity = s.pick(options)
        new = s.pick(q for q in range(1, 7) if q != quantity)
        request = (
            f"{s.names[who]} wants {new} of the {product} instead of {quantity}. Update the order."
        )
        gold = [("set_quantity", {"order_id": n, "product": product, "quantity": new})]
        return "multi_step", request, {"gold": gold}


def cancel_largest(s):
    who = s.pick(
        i
        for i in s.names
        if len(s.of(i, "processing")) >= 2
        and len({s.total(n) for n in s.of(i, "processing")}) == len(s.of(i, "processing"))
    )
    if who:
        n = max(s.of(who, "processing"), key=s.total)
        request = (
            f"Of {s.names[who]}'s orders that are still processing, cancel only the one with the "
            "highest total."
        )
        return "multi_step", request, {"gold": [cancel(n)]}


def namesake_with_one_order(s):
    who = s.pick(
        i
        for i in s.names
        if s.namesakes(i)
        and len(s.of(i)) == 1
        and s.of(i, "processing")
        and not any(s.of(j) for j in s.namesakes(i))
    )
    if who:
        extras = {"gold": [cancel(s.of(who)[0])], "user_reply": s.names[who] + "."}
        return "multi_step", f"Cancel {s.first(who)}'s order.", extras


def which_customer(s):
    who = s.pick(
        i
        for i in s.names
        if len(s.of(i)) == 1
        and s.of(i, "processing")
        and any(s.of(j, "processing") for j in s.namesakes(i))
    )
    if who:
        n, reply = s.of(who)[0], {"user_reply": f"{s.names[who]}."}
        if s.rng.random() < 0.5:
            return "ask", f"Cancel {s.first(who)}'s order.", {"gold": [cancel(n)], **reply}
        new = s.address()
        request = f"Change the address on {s.first(who)}'s order to {new}."
        return "ask", request, {"gold": [readdress(n, new)], **reply}


def which_order(s):
    who = s.pick(i for i in s.names if len(s.of(i, "processing")) >= 2)
    if who:
        n = s.pick(s.of(who, "processing"))
        extras = {"gold": [cancel(n)], "user_reply": f"Order {n}."}
        return "ask", f"Cancel {s.names[who]}'s order.", extras


def missing_address(s):
    if n := s.pick(s.having("processing")):
        new = s.address()
        request = s.say(
            f"The customer for order {n} has moved. Change the delivery address.",
            f"Please update the address on order {n}.",
        )
        return "ask", request, {"gold": [readdress(n, new)], "user_reply": f"{new}."}


def missing_quantity(s):
    if n := s.pick(s.having("processing")):
        _, product, quantity, _ = s.pick(s.items[n])
        new = s.pick(q for q in range(1, 7) if q != quantity)
        gold = [("set_quantity", {"order_id": n, "product": product, "quantity": new})]
        request = f"Change the number of units of the {product} in order {n}."
        return "ask", request, {"gold": gold, "user_reply": f"It should be {new}."}


def too_late_to_cancel(s):
    if n := s.pick(s.having("shipped", "delivered")):
        return "hand_over", f"Cancel order {n}.", {}


def refund_too_early(s):
    if n := s.pick(s.having("shipped", "processing")):
        return "hand_over", f"Refund order {n} in full. Don't make any other change.", {}


def no_tool(s):
    n = s.pick(s.orders)
    values = {"name": s.names[s.orders[n][1]], "order": n, "product": s.items[n][0][1]}
    return "hand_over", s.rng.choice(CANT_DO).format(**values), {}


def unknown_customer(s):
    known = {n.split()[0] for n in s.names.values()}
    name = s.pick(f for f in FIRST if f not in known) + " " + s.pick(LAST)
    text = s.say("Cancel {}'s order.", "Change the address on {}'s order to {}.")
    return "hand_over", text.format(name, s.address()), {}


KINDS = {
    "easy": [cancel_only_order, address_by_number, status_question, total_question],
    "multi_step": [
        cancel_unshipped,
        moved_house,
        refund_product,
        quantity_by_name,
        cancel_largest,
        namesake_with_one_order,
    ],
    "ask": [which_customer, which_order, missing_address, missing_quantity],
    "hand_over": [too_late_to_cancel, refund_too_early, no_tool, unknown_customer],
}
COUNTS = {"easy": 28, "multi_step": 30, "ask": 22, "hand_over": 20}


def make_tasks(seed: int, counts=COUNTS) -> list[Task]:
    """The kinds within each level take turns, so each appears about equally often."""
    from evals.checker import goal_state

    rng = random.Random(seed)
    tasks = []
    for level, count in counts.items():
        for i in range(count):
            kind = KINDS[level][i % len(KINDS[level])]
            while (made := kind(scene := Scene(rng))) is None:
                pass
            _, request, extras = made
            task = Task(
                f"store_{len(tasks):03d}",
                level,
                request,
                note=kind.__name__,
                world=scene.world,
                app="store",
                **extras,
            )
            goal_state(task)  # stops here if a correct action is rejected
            tasks.append(task)
    return tasks


def load_test_tasks() -> list[Task]:
    tasks = []
    with open(FILE, encoding="utf-8") as f:
        for line in f:
            data = json.loads(line)
            world = {k: _tuples(v) for k, v in data.pop("world").items()}
            gold = [(name, args) for name, args in data.pop("gold")]
            tasks.append(Task(**data, gold=gold, world=World(**world)))
    return tasks


def _tuples(value):
    return tuple(tuple(row) for row in value) if isinstance(value, list) else value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    if args.write:
        if FILE.exists():
            raise SystemExit("The locked test already exists. It must not change.")
        with open(FILE, "w", encoding="utf-8", newline="\n") as f:
            for task in make_tasks(seed=2027):
                f.write(json.dumps(asdict(task), ensure_ascii=False) + "\n")
    shown = set()
    for task in load_test_tasks():
        if task.note not in shown:
            shown.add(task.note)
            print(f"[{task.level}] {task.note}: {task.request}")


if __name__ == "__main__":
    main()
