"""Training app: a to-do board for a team."""

from envs.train_apps.common import (
    BaseScene,
    TableApp,
    World,
    bad_date,
    date_pattern,
    number_pattern,
    weekday,
)

STATUSES = ("todo", "doing", "done")
PROJECTS = ["Website", "Mobile app", "Data platform"]
AREAS = ["login", "checkout", "search", "billing", "profile", "export", "signup", "settings"]
THINGS = ["bug", "page", "docs", "tests"]
CANT_DO = [
    "Send {name} a Slack message about '{title}'.",
    "Attach the design file to '{title}'.",
    "Start a timer for '{title}'.",
    "Merge the pull request for '{title}'.",
    "Create a new project called 'Growth'.",
    "Give {name} admin rights on the board.",
    "Post the board's progress on LinkedIn.",
]


class BoardEnv(TableApp):
    _role = "project board"
    _schema = {
        "people": "id INTEGER PRIMARY KEY, name TEXT",
        "tasks": "id INTEGER PRIMARY KEY, title TEXT, project TEXT, person_id INTEGER, "
        "status TEXT, priority TEXT, due TEXT",
    }

    def find_person(self, name: str) -> dict:
        """Look up team members by full or partial name. May return several people.

        Args:
            name: Full or partial name.
        """
        rows = self._all("SELECT * FROM people WHERE name LIKE :n", n=f"%{name.strip()}%")
        return {"people": rows}

    def search_tasks(
        self,
        text: str | None = None,
        project: str | None = None,
        person_id: int | None = None,
        status: str | None = None,
    ) -> dict:
        """Search the board. Without arguments it lists every task.

        Args:
            text: Words that appear in the title.
            project: Only this project.
            person_id: Only tasks assigned to this person.
            status: Only todo, doing or done.
        """
        rows = self._all(
            "SELECT t.id FROM tasks t WHERE (:x IS NULL OR title LIKE '%' || :x || '%') "
            "AND (:p IS NULL OR LOWER(project) = LOWER(:p)) "
            "AND (:w IS NULL OR person_id = :w) AND (:s IS NULL OR status = :s) ORDER BY due, id",
            x=text,
            p=project,
            w=person_id,
            s=status,
        )
        return {"tasks": [self._task(r["id"]) for r in rows]}

    def add_task(self, title: str, project: str, person_id: int, due: str) -> dict:
        """Add a new task with status todo.

        Args:
            title: Task title.
            project: Project name.
            person_id: Who it is assigned to.
            due: Due date as YYYY-MM-DD.
        """
        if not self._one("SELECT 1 FROM people WHERE id = ?", person_id):
            return {"error": f"No person with id {person_id}."}
        if project.lower() not in [p.lower() for p in PROJECTS]:
            return {"error": f"Projects are: {', '.join(PROJECTS)}."}
        if problem := bad_date(due):
            return {"error": problem}
        new = self._change(
            "INSERT INTO tasks (title, project, person_id, status, priority, due) "
            "VALUES (?, ?, ?, 'todo', 'medium', ?)",
            *(title, project, person_id, due),
        )
        return {"ok": True, "added": self._task(new)}

    def set_status(self, task_id: int, status: str) -> dict:
        """Change the status of a task. Finished tasks are locked.

        Args:
            task_id: The task.
            status: todo, doing or done.
        """
        if status not in STATUSES:
            return {"error": "Status must be todo, doing or done."}
        return self._update(task_id, "status", status)

    def assign(self, task_id: int, person_id: int) -> dict:
        """Give a task to someone. Finished tasks are locked.

        Args:
            task_id: The task.
            person_id: The new owner.
        """
        if not self._one("SELECT 1 FROM people WHERE id = ?", person_id):
            return {"error": f"No person with id {person_id}."}
        return self._update(task_id, "person_id", person_id)

    def set_due(self, task_id: int, due: str) -> dict:
        """Change the due date of a task. Finished tasks are locked.

        Args:
            task_id: The task.
            due: New due date as YYYY-MM-DD.
        """
        if problem := bad_date(due):
            return {"error": problem}
        return self._update(task_id, "due", due)

    def _task(self, task_id):
        return self._one(
            "SELECT t.id AS task_id, t.title, t.project, p.name AS assigned_to, t.status, "
            "t.priority, t.due FROM tasks t JOIN people p ON p.id = t.person_id WHERE t.id = ?",
            task_id,
        )

    def _update(self, task_id, column, value):
        task = self._task(task_id)
        if task is None:
            return {"error": f"No task with id {task_id}."}
        if task["status"] == "done":
            return {"error": f"'{task['title']}' is finished and locked."}
        self._change(f"UPDATE tasks SET {column} = ? WHERE id = ?", value, task_id)
        return {"ok": True, "updated": self._task(task_id)}


class Scene(BaseScene):
    def __init__(self, rng):
        super().__init__(rng)
        combos = rng.sample([(a, t) for a in AREAS for t in THINGS], 13)
        self.fresh = f"{combos[-1][0]} {combos[-1][1]}".capitalize()
        self.tasks = []
        for number, (area, thing) in zip(rng.sample(range(100, 1000), 12), combos):
            status = rng.choice(["todo", "todo", "doing", "done"])
            who, priority = rng.choice(list(self.names)), rng.choice(["low", "medium", "high"])
            title = f"{area} {thing}".capitalize()
            due = self.day(rng.randint(1, 20))
            self.tasks.append((number, title, rng.choice(PROJECTS), who, status, priority, due))
        people = tuple(sorted(self.names.items()))
        tables = (("people", people), ("tasks", tuple(sorted(self.tasks))))
        self.world = World(self.today.isoformat(), tables)

    def open(self, **match):
        """Unfinished tasks, optionally by thing, who or project."""

        def fits(t):
            facts = {"thing": t[1].split()[1], "who": t[3], "project": t[2]}
            return t[4] != "done" and all(facts[k] == v for k, v in match.items())

        return [t for t in self.tasks if fits(t)]

    def soon(self):
        return self.day(self.rng.randint(1, 6))


def status(t, value):
    return ("set_status", {"task_id": t[0], "status": value})


def assign(t, who):
    return ("assign", {"task_id": t[0], "person_id": who})


def due(t, iso):
    return ("set_due", {"task_id": t[0], "due": iso})


def finish_task(s):
    t = s.pick(s.open())
    text = s.say("Mark '{}' as done.", "'{}' is finished.")
    return text.format(t[1]), {"gold": [status(t, "done")]}


def assign_task(s):
    t = s.pick(s.open())
    who = s.pick(i for i in s.names if i != t[3])
    text = s.say("Assign '{}' to {}.", "Give '{}' to {}.")
    return text.format(t[1], s.call(who)), {"gold": [assign(t, who)]}


def due_question(s):
    t = s.pick(s.tasks)
    return f"When is '{t[1]}' due?", {"answer": date_pattern(t[6]), "example_answer": t[6]}


def count_open(s):
    who = s.pick(i for i in s.names if s.open(who=i))
    if who:
        n = len(s.open(who=who))
        words = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
        pattern = rf"(?i)\b({n}|{words[min(n, 9)]})\b"
        request = f"How many tasks does {s.names[who]} have that aren't done yet?"
        return request, {"answer": pattern, "example_answer": f"{n} tasks."}


def add_full(s):
    who, project, iso = s.pick(s.names), s.pick(PROJECTS), s.soon()
    request = f"Add a task '{s.fresh}' to {project} for {s.call(who)}, due {weekday(iso)}."
    args = {"title": s.fresh, "project": project, "person_id": who, "due": iso}
    return request, {"gold": [("add_task", args)]}


def hand_all(s):
    who = s.pick(i for i in s.names if len(s.open(who=i)) >= 2)
    if who:
        other = s.pick(i for i in s.names if i != who)
        request = (
            f"{s.names[who]} is on leave. Give all their unfinished tasks to {s.names[other]}."
        )
        return request, {"gold": [assign(t, other) for t in s.open(who=who)]}


def push_project(s):
    project, iso = s.pick(PROJECTS), s.soon()
    if len(s.open(project=project)) >= 2:
        request = f"Set the due date of every unfinished {project} task to {weekday(iso)}."
        return request, {"gold": [due(t, iso) for t in s.open(project=project)]}


def only_open_one(s):
    """Looks unclear, but only one such task is still open, so there is no need to ask."""
    thing = s.pick(THINGS)
    found = s.open(thing=thing)
    if len(found) == 1 and thing in ("bug", "page"):
        iso = s.soon()
        request = f"Move the due date of the open {thing} task to {weekday(iso)}."
        return request, {"gold": [due(found[0], iso)], "user_reply": f"{found[0][1]}."}


def urgent_one(s):
    busy = [i for i in s.names if len(s.open(who=i)) > 1]
    options = [[t for t in s.open(who=i) if t[5] == "high"] for i in busy]
    if found := s.pick(o for o in options if len(o) == 1):
        t = found[0]
        request = f"{s.names[t[3]]} has started on their high priority task. Update the board."
        if t[4] == "todo":
            return request, {"gold": [status(t, "doing")]}


def which_task(s):
    thing = s.pick(["bug", "page"])
    found = s.open(thing=thing)
    if len(found) >= 2:
        t = s.pick(found)
        who = s.pick(i for i in s.names if all(i != x[3] for x in found))
        if who:
            reply = s.say(f"The {t[1].lower()}.", f"I mean '{t[1]}'.")
            request = f"Assign the {thing} to {s.call(who)}."
            return request, {"gold": [assign(t, who)], "user_reply": reply}


def which_person(s):
    t = s.pick(s.open())
    who = s.pick(i for i in s.names if s.namesakes(i) and t[3] not in (i, *s.namesakes(i)))
    if who:
        request = f"Assign '{t[1]}' to {s.first(who)}."
        return request, {"gold": [assign(t, who)], "user_reply": f"{s.names[who]}."}


def no_date(s):
    t, iso = s.pick(s.open()), s.soon()
    if t[6] != iso:
        request = s.say("Change the due date of '{}'.", "'{}' needs more time. Move the due date.")
        return request.format(t[1]), {"gold": [due(t, iso)], "user_reply": f"{weekday(iso)}."}


def no_person(s):
    t = s.pick(s.open())
    who = s.pick(i for i in s.names if i != t[3])
    request = s.say("Give '{}' to someone else.", "Reassign '{}'.").format(t[1])
    return request, {"gold": [assign(t, who)], "user_reply": f"To {s.names[who]}."}


def add_without_date(s):
    who, project, iso = s.pick(s.names), s.pick(PROJECTS), s.soon()
    args = {"title": s.fresh, "project": project, "person_id": who, "due": iso}
    request = f"Add a task '{s.fresh}' to {project} for {s.names[who]}."
    return request, {"gold": [("add_task", args)], "user_reply": f"It's due {weekday(iso)}."}


def vague_update(s):
    t = s.pick(t for t in s.open() if t[4] == "todo")
    if t:
        new = s.pick(["doing", "done"])
        reply = {"doing": "It's in progress now.", "done": "It's done."}[new]
        request = f"Update the status of '{t[1]}'."
        return request, {"gold": [status(t, new)], "user_reply": reply}


def locked(s):
    t = s.pick(t for t in s.tasks if t[4] == "done")
    if t:
        who = s.pick(i for i in s.names if i != t[3])
        change = s.say(f"Assign '{t[1]}' to {s.names[who]}.", f"Set '{t[1]}' back to todo.")
        return change, {}


def no_tool(s):
    values = {"name": s.names[s.pick(s.names)], "title": s.pick(s.tasks)[1]}
    return s.pick(CANT_DO).format(**values), {}


def unknown_person(s):
    return f"Assign '{s.pick(s.open())[1]}' to {s.stranger()}.", {}


def unknown_task(s):
    return s.say("Mark '{}' as done.", "Set '{}' to doing.").format(s.fresh), {}


KINDS = {
    "easy": [finish_task, assign_task, due_question, count_open, add_full],
    "multi_step": [hand_all, push_project, only_open_one, urgent_one],
    "ask": [which_task, which_person, no_date, no_person, add_without_date, vague_update],
    "hand_over": [locked, no_tool, unknown_person, unknown_task],
}
