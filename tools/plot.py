"""Render a dependency-free, static SVG for the held-out warm measurements."""

import argparse
from html import escape
from pathlib import Path
from .replay import records, ratios


def chart():
    data = records("warm.csv", ("main", "low"))
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 510" width="1000" height="510" role="img" aria-labelledby="title desc">',
        '<title id="title">H200 assignment shapes above each latency gap</title>',
        '<desc id="desc">Among 1,280 shapes per run, counts over a ten percent gap fell from 127 to 6 on A and 129 to 8 on B.</desc>',
        """<style>
    text{font-family:Arial,Helvetica,sans-serif;font-variant-numeric:tabular-nums;fill:#163347}
    .bg{fill:#ffffff}.note{fill:#495f73}.old{fill:#798695}.new{fill:#007862}
    .grid{stroke:#d9e1e6;stroke-width:1}.feature{fill:#eaf7f3}
    @media(prefers-color-scheme:dark){
      text{fill:#ebf0f4}.bg{fill:#101822}.note{fill:#b7c9d9}.old{fill:#98a4b3}
      .new{fill:#5fd8b9}.grid{stroke:#344451}.feature{fill:#16332f}
    }
  </style>""",
        '<rect width="1000" height="510" class="bg"/>',
    ]

    def label(x, y, text, size=16, kind="", bold=False, anchor="start"):
        weight = 700 if bold else 400
        svg.append(
            f'<text x="{x}" y="{y}" class="{kind}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}">{escape(text)}</text>'
        )

    def rect(x, y, w, h, kind):
        svg.append(f'<rect x="{x}" y="{y}" width="{w:.3f}" height="{h}" class="{kind}"/>')

    label(28, 40, "Shapes slower than the fastest measured schedule", 27, bold=True)
    label(
        28,
        69,
        "Warm BF16 assignment on H200  ·  1,280 held-out shapes per run  ·  Lower counts are better",
        17,
        "note",
    )
    rect(28, 92, 24, 10, "old")
    label(62, 103, "Previous", 16)
    rect(176, 92, 24, 10, "new")
    label(210, 103, "Calibrated", 16)
    label(28, 148, "Gap", 17, "note", True)
    rect(15, 348, 970, 60, "feature")
    levels = (1, 2, 5, 10, 20)
    for i, level in enumerate(levels):
        label(28, 191 + 64 * i, f"> {level}%", 18, "", level == 10)
    for run, x0 in (("A", 142), ("B", 570)):
        label(x0, 148, "Run " + run, 18, bold=True)
        rows = data["main", run]
        for x in (x0, x0 + 160, x0 + 320):
            svg.append(f'<path class="grid" d="M{x},158V470"/>')
        for role, dy in (("old", -12), ("new", 9)):
            timing = ratios(rows, "live_" + role + "_us", "live_best_us")
            for i, level in enumerate(levels):
                total = sum(x > 1 + level / 100 for x in timing)
                width = total * 0.4
                y = 185 + dy + 64 * i
                rect(x0, y - 6, width, 12, role)
                label(
                    round(x0 + width + 9, 1),
                    y + 5,
                    str(total),
                    16,
                    "new" if role == "new" else "",
                    role == "new",
                )
        for j in range(3):
            label(x0 + 160 * j, 492, str(j * 400), 15, "note", anchor="middle")
    svg.append("</svg>")
    return "\n".join(svg) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    path = Path(__file__).resolve().parents[1] / "docs" / "gaps.svg"
    generated = chart()
    if parser.parse_args().check:
        if path.read_text(encoding="utf-8") != generated:
            raise SystemExit("Figure differs from warm.csv")
    else:
        path.write_text(generated, encoding="utf-8", newline="\n")
