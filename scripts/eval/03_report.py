"""Collect lm-eval results from logs/eval/*/ into ui/eval.html.

usage: python scripts/eval/03_report.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TASKS = [  # task, metric, random baseline, what it tests
    ("sciq", "acc_norm,none", 25, "School science"),
    ("arc_easy", "acc_norm,none", 25, "Grade 3-9 science"),
    ("arc_challenge", "acc_norm,none", 25, "Harder science"),
    ("openbookqa", "acc_norm,none", 25, "Science facts"),
    ("hellaswag", "acc_norm,none", 25, "Common sense"),
    ("piqa", "acc_norm,none", 50, "Physical reasoning"),
    ("winogrande", "acc,none", 50, "Pronoun reasoning"),
    ("gsm8k", "exact_match,flexible-extract", 0, "Math word problems (5-shot)"),
]


def load(run_dir):
    res = {}
    for f in sorted(run_dir.rglob("results_*.json")):
        res.update(json.loads(f.read_text())["results"])
    return res


def main():
    runs = {d.name: load(d) for d in sorted((ROOT / "logs/eval").iterdir()) if d.is_dir()}
    runs = {k: v for k, v in runs.items() if v}
    head = "".join(f"<th>{n}</th>" for n in runs)
    rows, avg = [], {n: [] for n in runs}
    for task, metric, rnd, desc in TASKS:
        cells = ""
        for n, r in runs.items():
            v = r.get(task, {}).get(metric)
            if v is None:
                cells += "<td>-</td>"
                continue
            v *= 100
            avg[n].append(v)
            cells += f'<td><div class="bar" style="width:{v:.0f}%"></div>{v:.1f}</td>'
        rows.append(f"<tr><td><b>{task}</b><br><small>{desc}</small></td><td>{rnd}</td>{cells}</tr>")
    rows.append("<tr class=avg><td><b>Average</b></td><td></td>" +
                "".join(f"<td>{sum(a) / len(a):.1f}</td>" if a else "<td>-</td>" for a in avg.values()) + "</tr>")
    html = (ROOT / "ui/eval_template.html").read_text().replace("{{HEAD}}", head).replace("{{ROWS}}", "\n".join(rows))
    (ROOT / "ui/eval.html").write_text(html)
    print(f"wrote ui/eval.html ({len(runs)} models)")


if __name__ == "__main__":
    main()
