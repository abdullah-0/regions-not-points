import csv
import time
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from page import PAGES, link_bar, text, write_page

RESULTS = Path.home() / "results"
GOALS_FILE = PAGES / "goals.toml"
PAGE_FILE = PAGES / "status.html"
LOST = "lost"
EMPTY_CELL = '<td class="num empty">·</td>'
WIDEST_BAR_PERCENT = 78
STATE_WORDS = {"done": "done", "next": "next", "later": "later"}
NOT_BUILT = "not built yet"
GATE_EXPERIMENT = "region_score"
GATES = (
    ("no_gate", "No gate"),
    ("their_gate", "Their gate: Dynam-SLAM's test"),
    ("ours", "Our gate, 1 picture pair"),
    ("ours_window", "Our gate, 5 pictures"),
    ("labels", "True labels: the ceiling"),
)
OUR_GATES = ("ours", "ours_window")
GATE_COLUMNS = (
    ("on_cars_percent_crowded", "Corners on moving cars", "crowded pictures, %"),
    ("corners_mean_crowded", "Corners left", "crowded pictures, mean"),
    ("still_corners_mean_crowded", "Still corners left", "crowded pictures, mean"),
    ("still_hidden_percent_mean", "Still world hidden", "mean, %"),
    ("pictures_over_20_percent_still_hidden", "Pictures losing over 20%", "of the still world"),
)


@dataclass(frozen=True)
class System:
    name: str
    kind: str
    sessions: tuple = ()
    measured: dict = field(default_factory=dict)
    published: dict = field(default_factory=dict)
    published_source: str = ""
    tag: str = ""

    def measured_metres(self, recording_name):
        return metres(self.measured.get(recording_name, {}).get("median_ate_m"))


@dataclass(frozen=True)
class Mark:
    label: str
    value: float
    holder: str


def metres(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def sessions_oldest_first(experiment):
    return sorted(folder for folder in (RESULTS / experiment).glob("*") if (folder / "summary.csv").is_file())


def load_system(entry):
    measured, session_of = {}, {}
    for session in sessions_oldest_first(entry["experiment"]) if "experiment" in entry else []:
        with open(session / "summary.csv", newline="") as rows:
            for row in csv.DictReader(rows):
                measured[row["recording"]] = row
                session_of[row["recording"]] = session
    printed_with_results = {name: row["published"] for name, row in measured.items() if row.get("published")}
    return System(
        name=entry["name"],
        kind=entry["kind"],
        sessions=tuple(sorted(set(session_of.values()))),
        measured=measured,
        published=printed_with_results or entry.get("published", {}),
        published_source=entry.get("published_source", ""),
        tag=entry.get("tag", ""),
    )


def lost_chip():
    return f'<span class="chip lost">{LOST}</span>'


def published_cell(value, highlight):
    if not value:
        return EMPTY_CELL
    shown = lost_chip() if value == LOST else text(value)
    return f'<td class="num{highlight}">{shown}</td>'


def measured_cell(row, highlight):
    if not row:
        return EMPTY_CELL
    median = row["median_ate_m"]
    shown = lost_chip() if median == LOST else text(median)
    details = [f"{row['runs']} runs"]
    if row.get("min_ate_m"):
        details.append(f"{row['min_ate_m']} to {row['max_ate_m']}")
    hung = int(row.get("timed_out") or 0)
    lost = int(row.get("lost") or 0)
    if hung:
        details.append(f"{hung} hung")
    if lost - hung:
        details.append(f"{lost - hung} lost")
    lines = "".join(f"<small>{text(detail)}</small>" for detail in details)
    return f'<td class="num{highlight}">{shown}{lines}</td>'


def group_table(systems, recordings):
    def highlight(recording):
        return " target" if recording["role"] == "target" else ""

    head = "".join(
        f'<th class="num{highlight(recording)}">{text(recording["label"])}'
        f'<small>{text(recording["scene"])}</small><small>{text(recording["role"])}</small></th>'
        for recording in recordings
    )
    body = []
    for system in systems:
        names = [recording["name"] for recording in recordings]
        if any(name in system.measured for name in names):
            cells = "".join(
                measured_cell(system.measured.get(recording["name"]), highlight(recording)) for recording in recordings
            )
            body.append(
                f'<tr class="measured"><th>{text(system.name)} <span class="tag here">measured here</span></th>{cells}</tr>'
            )
        if any(name in system.published for name in names):
            cells = "".join(
                published_cell(system.published.get(recording["name"]), highlight(recording)) for recording in recordings
            )
            body.append(
                f'<tr><th>{text(system.name)} <span class="tag">printed in papers</span></th>{cells}</tr>'
            )
        if not system.measured and not system.published:
            cells = EMPTY_CELL * len(recordings)
            body.append(f'<tr><th>{text(system.name)} <span class="tag">{text(system.tag or NOT_BUILT)}</span></th>{cells}</tr>')
    return (
        f'<div class="scroll"><table class="results"><thead><tr><th>System</th>{head}</tr></thead>'
        f'<tbody>{"".join(body)}</tbody></table></div>'
    )


def results_tables(systems, recordings):
    groups = list(dict.fromkeys(recording["group"] for recording in recordings))
    tables = "".join(
        f"<h3>{text(group)}</h3>"
        + group_table(systems, [recording for recording in recordings if recording["group"] == group])
        for group in groups
    )
    printed_from = "".join(
        f"<li><b>{text(system.name)}:</b> {text(system.published_source)}</li>"
        for system in systems
        if system.published and system.published_source
    )
    return f'{tables}<ul class="footnotes">{printed_from}</ul>'


def best_mark(recording, candidates):
    marks = [Mark(recording["label"], value, holder) for value, holder in candidates if value is not None]
    return min(marks, key=lambda mark: mark.value, default=None)


def target_marks(systems, targets):
    baseline = [system for system in systems if system.kind == "baseline"]
    rivals = [system for system in systems if system.kind == "rival"]
    return {
        "baseline": [
            best_mark(target, [(system.measured_metres(target["name"]), system.name) for system in baseline])
            for target in targets
        ],
        "rival": [
            best_mark(target, [(system.measured_metres(target["name"]), system.name) for system in rivals])
            for target in targets
        ],
        "published": [
            best_mark(
                target,
                [(metres(system.published.get(target["name"])), system.name) for system in baseline + rivals],
            )
            for target in targets
        ],
    }


def our_marks(systems, recordings):
    ours = [system for system in systems if system.kind == "ours"]
    return [
        best_mark(recording, [(system.measured_metres(recording["name"]), system.name) for system in ours])
        for recording in recordings
    ]


def marks_cell(marks, missing):
    if not any(marks):
        return f'<td class="empty">{text(missing)}</td>'
    lines = "".join(
        f"<span>{mark.value:.3f} <small>{text(mark.label)}, {text(mark.holder)}</small></span>"
        for mark in marks
        if mark
    )
    return f'<td class="numbers">{lines}</td>'


def step_state(marks, ours):
    if not any(ours):
        return '<span class="chip later">not started</span>'
    if not all(marks):
        return '<span class="chip later">nothing to beat yet</span>'
    beaten = all(our and our.value < mark.value for mark, our in zip(marks, ours))
    return '<span class="chip done">reached</span>' if beaten else '<span class="chip next">not yet</span>'


def ladder_table(systems, recordings):
    targets = [recording for recording in recordings if recording["role"] == "target"]
    guards = [recording for recording in recordings if recording["role"] == "guard"]
    marks = target_marks(systems, targets)
    ours = our_marks(systems, targets)
    guard_marks = target_marks(systems, guards)["baseline"]
    steps = [
        ("1", "The baseline, measured here", marks["baseline"], "Baseline not measured yet"),
        ("2", "The rivals, run on our bench", marks["rival"], "No rival has run here yet"),
        ("3", "The best numbers printed in papers", marks["published"], "No published number on file"),
    ]
    rows = "".join(
        f"<tr><td>{step}</td><th>{text(what)}</th>{marks_cell(step_marks, missing)}"
        f"<td>{step_state(step_marks, ours)}</td></tr>"
        for step, what, step_marks, missing in steps
    )
    guard_row = (
        f"<tr><td>Guard</td><th>Do no harm on the still scene</th>"
        f"{marks_cell(guard_marks, 'Baseline not measured yet')}"
        f"<td>{step_state(guard_marks, our_marks(systems, guards))}</td></tr>"
    )
    return (
        '<div class="scroll"><table class="ladder"><thead><tr><th>Step</th><th>Our method must beat</th>'
        f"<th>Number to beat</th><th>State</th></tr></thead><tbody>{rows}{guard_row}</tbody></table></div>"
    )


def gap_chart(systems, recordings):
    targets = [recording for recording in recordings if recording["role"] == "target"]
    marks = target_marks(systems, targets)
    series = [
        ("baseline", "Baseline, measured here", marks["baseline"]),
        ("rival", "Best rival, measured here", marks["rival"]),
        ("published", "Best printed in papers", marks["published"]),
        ("ours", "Our method", our_marks(systems, targets)),
    ]
    drawn = [(kind, label, series_marks) for kind, label, series_marks in series if any(series_marks)]
    values = [mark.value for _, _, series_marks in drawn for mark in series_marks if mark]
    if not values:
        return ""
    legend = "".join(f'<li><span class="swatch {kind}"></span>{text(label)}</li>' for kind, label, _ in drawn)
    groups = []
    for index, target in enumerate(targets):
        bars = "".join(
            f'<span class="name">{text(series_marks[index].holder)}</span>'
            f'<span class="track" title="{text(label)}: {series_marks[index].value:.3f} m">'
            f'<span class="bar {kind}" style="width: {series_marks[index].value / max(values) * WIDEST_BAR_PERCENT:.1f}%"></span>'
            f'<span class="value">{series_marks[index].value:.3f}</span></span>'
            for kind, label, series_marks in drawn
            if series_marks[index]
        )
        groups.append(f'<div class="gap-group"><h3>{text(target["label"])}</h3>{bars}</div>')
    return (
        '<div class="plot"><h3>The gap on the target flights</h3>'
        '<p class="sub">Error in metres. Shorter bar is better.</p>'
        f'<ul class="legend">{legend}</ul>{"".join(groups)}</div>'
    )


def milestone_list(milestones):
    items = "".join(
        f'<li class="{text(milestone["state"])}"><span class="chip {text(milestone["state"])}">'
        f'{STATE_WORDS[milestone["state"]]}</span><span class="what">{text(milestone["title"])}</span>'
        + (f'<small>{text(milestone["note"])}</small>' if milestone.get("note") else "")
        + "</li>"
        for milestone in milestones
    )
    done = sum(milestone["state"] == "done" for milestone in milestones)
    return f'<p class="note">{done} of {len(milestones)} done.</p><ul class="milestones">{items}</ul>'


def titled_list(entries):
    items = "".join(f"<li><b>{text(entry['title'])}</b><span>{text(entry['detail'])}</span></li>" for entry in entries)
    return f'<ol class="items">{items}</ol>'


def gate_scores():
    scores, session_of = {}, {}
    for session in sessions_oldest_first(GATE_EXPERIMENT):
        with open(session / "summary.csv", newline="") as rows:
            for row in csv.DictReader(rows):
                scores.setdefault(row["recording"], {})[row["gate"]] = row
                session_of[row["recording"]] = session
    return scores, tuple(sorted(set(session_of.values())))


def gate_cell(value):
    return f'<td class="num">{text(value)}</td>' if value else EMPTY_CELL


def gate_table(label, by_gate):
    head = "".join(f'<th class="num">{text(title)}<small>{text(unit)}</small></th>' for _, title, unit in GATE_COLUMNS)
    body = []
    for gate, name in GATES:
        row = by_gate.get(gate)
        if not row:
            continue
        cells = "".join(gate_cell(row.get(column)) for column, _, _ in GATE_COLUMNS)
        row_class = ' class="measured"' if gate in OUR_GATES else ""
        body.append(f"<tr{row_class}><th>{text(name)}</th>{cells}</tr>")
    return (
        f"<h3>{text(label)}</h3>"
        f'<div class="scroll"><table class="results"><thead><tr><th>Gate</th>{head}</tr></thead>'
        f'<tbody>{"".join(body)}</tbody></table></div>'
    )


def gate_tables(recordings, scores):
    tables = "".join(
        gate_table(recording["label"], scores[recording["name"]]) for recording in recordings if recording["name"] in scores
    )
    return tables or '<p class="note">No gate has been scored yet.</p>'


def sources(systems, gate_sessions):
    sessions = sorted(
        {str(session.relative_to(RESULTS)) for system in systems for session in system.sessions}
        | {str(session.relative_to(RESULTS)) for session in gate_sessions}
    )
    measured_from = ", ".join(f"results/{session}" for session in sessions) or "no experiment yet"
    return (
        f"<p>Built {time.strftime('%Y-%m-%d %H:%M', time.gmtime())} UTC. Measured numbers: {text(measured_from)}.</p>"
        "<p>Rebuild after an experiment or an edit: <code>scripts/session.sh page status</code>. "
        "The target, milestones, open problems, and next steps are in <code>pages/goals.toml</code>.</p>"
    )


def page_body(goals):
    recordings = goals["recordings"]
    systems = [load_system(entry) for entry in goals["systems"]]
    scores, gate_sessions = gate_scores()
    return f"""<header class="top">
{link_bar(PAGE_FILE)}
<p class="eyebrow">{text(goals["title"])}</p>
<h1>Where we stand</h1>
<p class="lede">{text(goals["target"])}</p>
<p class="stamp">{text(goals["metric"])}</p>
</header>
<section class="piece">
<h2>The target</h2>
{ladder_table(systems, recordings)}
{gap_chart(systems, recordings)}
</section>
<section class="piece">
<h2>Where we are</h2>
{milestone_list(goals["milestones"])}
</section>
<section class="piece">
<h2>Results so far</h2>
<p class="note">One table per place. One row per system, one column per flight. Shaded columns are the target flights.</p>
{results_tables(systems, recordings)}
</section>
<section class="piece">
<h2>Our gate against theirs, without SLAM</h2>
<p class="note">{text(goals["gate_note"])}</p>
{gate_tables(recordings, scores)}
</section>
<section class="piece">
<h2>What is left to improve</h2>
{titled_list(goals["open_problems"])}
</section>
<section class="piece">
<h2>Next steps</h2>
{titled_list(goals["next_steps"])}
</section>
<footer class="sources">
{sources(systems, gate_sessions)}
</footer>
"""


if __name__ == "__main__":
    goals = tomllib.loads(GOALS_FILE.read_text())
    write_page(PAGE_FILE, f"{goals['title']} Status", page_body(goals))
