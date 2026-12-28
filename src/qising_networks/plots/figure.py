"""Figure sizes, panel letters and saving, following Nature's figure guide:
full width 183 mm, text 5-7 pt, lines at least 0.5 pt, panel letters 8 pt
bold lowercase. Importing this module applies these sizes on top of
matplotlibrc."""

import io
import json
import string
from pathlib import Path

import matplotlib as mpl
import numpy as np
from lxml import etree
from matplotlib.text import Text

COL1_WIDTH = 89 / 25.4  # inches
MAX_FIG_WIDTH = 183 / 25.4  # inches, full width
MAX_FIG_HEIGHT = 170 / 25.4  # inches
LABEL_FONT = 8.0  # pt
LABEL_BOLD = True
MIN_LINE_PT = 0.5

mpl.rcParams["lines.linewidth"] = max(
    mpl.rcParams["lines.linewidth"], MIN_LINE_PT
)
mpl.rcParams["axes.linewidth"] = max(
    mpl.rcParams["axes.linewidth"], MIN_LINE_PT
)
mpl.rcParams["font.size"] = 7
mpl.rcParams["figure.figsize"] = (COL1_WIDTH, COL1_WIDTH * 2.1 / 3.4)
NO_DATE = {"pdf": {"CreationDate": None}, "svg": {"Date": None}}


def journal_labels(letters: str) -> list[str]:
    """Panel letters as Nature prints them: lowercase, no parentheses."""
    return [c.lower() for c in letters]


# ── Panel-letter placement ────────────────────────────────────────────────
def _rows_of(boxes, tol: float):
    """Group indices of window bboxes into rows by overlapping vertical span."""
    order = sorted(range(len(boxes)), key=lambda i: -boxes[i].y1)
    rows: list[list[int]] = []
    for i in order:
        for row in rows:
            r0 = min(boxes[j].y0 for j in row)
            r1 = max(boxes[j].y1 for j in row)
            if min(r1, boxes[i].y1) - max(r0, boxes[i].y0) > tol:
                row.append(i)
                break
        else:
            rows.append([i])
    return rows


def align_panel_labels_to_yaxis(
    fig,
    axes,
    labels,
    *,
    y: float | None = None,
    gap_pt: float | None = None,
    fontsize: float | None = None,
    bold: bool | None = None,
    italic: bool | None = None,
    freeze_layout: bool = True,
    max_iter: int = 6,
):
    """Place panel letters above the top-left corner of each axes frame.

    Rule (python.md § Figure making): the letter's left edge is flush with
    the left edge of the axes frame, and its bottom sits above every other
    artist of its row (titles, top tick labels, colour bars, outside
    legends), so a straight horizontal cut across the top of the row
    removes the letter without cutting panel ink. Letters of one row share
    one y in figure coordinates; letters of one column share one x when
    their frames do.

    Rows are the labelled axes whose frames overlap vertically; every axes
    of the figure that overlaps a row vertically (colour bars, unlabelled
    panels) counts toward that row's top. `gap_pt` is the clearance between
    that top and the letter's bottom (default 0.2 x the label font size).
    `y` is accepted for backward compatibility and ignored.

    `labels` is any sequence of strings (a plain str works, as does
    journal_labels() output such as "(a)"). fontsize/bold default to the current
    LABEL_FONT/LABEL_BOLD, read at call time; italic defaults to False.

    constrained_layout makes room for the letters; since moving them
    changes the layout, placement is iterated until it moves < 0.1 pt.
    If freeze_layout, constrained_layout is then disabled so savefig()
    cannot reshuffle the axes. Raises if a letter still sits below the top
    of another artist of its row.
    """
    from matplotlib.transforms import ScaledTranslation

    fontsize = LABEL_FONT if fontsize is None else fontsize
    bold = LABEL_BOLD if bold is None else bold
    italic = False if italic is None else italic
    gap_pt = 0.2 * fontsize if gap_pt is None else gap_pt
    axes_flat = list(np.ravel(axes))
    labels = list(labels)
    if len(labels) != len(axes_flat):
        raise ValueError(f"{len(axes_flat)} axes but {len(labels)} labels")

    offsets = [0.0] * len(axes_flat)  # points above the frame top
    panel_artists = []
    for ax, label in zip(axes_flat, labels):
        pt = ax.text(
            0,
            1,
            label,
            transform=ax.transAxes
            + ScaledTranslation(0, 0, fig.dpi_scale_trans),
            fontfamily="Helvetica",
            fontweight="bold" if bold else "normal",
            fontstyle="italic" if italic else "normal",
            fontsize=fontsize,
            va="bottom",
            ha="left",
        )
        panel_artists.append(pt)
    own = set(map(id, panel_artists))

    def _row_tops(renderer):
        frames = [ax.get_window_extent(renderer) for ax in axes_flat]
        rows = _rows_of(frames, tol=1.0)
        tops = [0.0] * len(axes_flat)
        for row in rows:
            r0 = min(frames[j].y0 for j in row)
            r1 = max(frames[j].y1 for j in row)
            top = r1
            for other in fig.get_axes():
                if not other.get_visible():
                    continue
                fr = other.get_window_extent(renderer)
                if min(r1, fr.y1) - max(r0, fr.y0) <= 1.0:
                    continue
                extra = [
                    a
                    for a in other.get_default_bbox_extra_artists()
                    if id(a) not in own
                ]
                bb = other.get_tightbbox(renderer, bbox_extra_artists=extra)
                if bb is not None:
                    top = max(top, bb.y1)
            for j in row:
                tops[j] = top
        return frames, tops

    px_per_pt = fig.dpi / 72
    for _ in range(max_iter):
        fig.savefig(io.BytesIO(), format="png")
        renderer = fig.canvas.get_renderer()
        frames, tops = _row_tops(renderer)
        new = [
            (top - fr.y1) / px_per_pt + gap_pt for fr, top in zip(frames, tops)
        ]
        moved = max(abs(a - b) for a, b in zip(new, offsets))
        offsets = new
        for ax, pt, off in zip(axes_flat, panel_artists, offsets):
            pt.set_transform(
                ax.transAxes
                + ScaledTranslation(0, off / 72, fig.dpi_scale_trans)
            )
        if moved < 0.1:
            break

    fig.savefig(io.BytesIO(), format="png")
    if freeze_layout:
        fig.set_constrained_layout(False)

    renderer = fig.canvas.get_renderer()
    frames, tops = _row_tops(renderer)
    for pt, top, label in zip(panel_artists, tops, labels):
        bottom = pt.get_window_extent(renderer).y0
        if bottom < top - 0.5:
            raise RuntimeError(
                f"panel label {label!r} sits {(top - bottom) / px_per_pt:.2f} pt "
                "below the top of its row; add top margin"
            )
    return panel_artists


# ── Save ────────────────────────────────────────────────────────────────
def save_figure(
    fig,
    out_dir: Path,
    name: str,
    formats: tuple[str, ...] = ("pdf", "svg"),
    png_dpi: int = 600,
    bbox_inches: str | None = None,
) -> dict[str, Path]:
    """Save `fig` as out_dir/name.<fmt> for each requested format.

    PNG gets a white background; PDF/SVG stay transparent
    (savefig.transparent in matplotlibrc). No creation date is written, so
    the same figure gives the same file.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for fmt in formats:
        path = out_dir / f"{name}.{fmt}"
        if fmt == "png":
            fig.savefig(
                path, dpi=png_dpi, bbox_inches=bbox_inches, facecolor="white"
            )
        else:
            fig.savefig(
                path, bbox_inches=bbox_inches, metadata=NO_DATE.get(fmt)
            )
        paths[fmt] = path
    return paths


def save_unlabeled(
    fig,
    out_dir: Path,
    name: str,
    formats: tuple[str, ...] = ("pdf", "svg", "png"),
    png_dpi: int = 600,
    bbox_inches: str | None = None,
) -> dict[str, Path]:
    """Save `fig` without its panel labels and record where they were.

    Panel labels are the Text artists whose string is one lowercase
    letter and whose size and weight are LABEL_FONT/LABEL_BOLD. They
    are made transparent (so the layout is unchanged), the figure is
    saved as out_dir/name.<fmt>, and each label's baseline anchor is
    written to out_dir/name.labels.json in SVG points (origin top-left).
    The letters of the published figures are drawn at these anchors.
    Transparent labels still count toward bbox_inches="tight", so the
    saved canvas keeps the labelled extent.
    Returns the saved paths, as save_figure.
    """
    to_letter = dict(
        zip(journal_labels(string.ascii_lowercase), string.ascii_lowercase)
    )
    fig.draw_without_rendering()  # settles layout on any canvas type

    def is_label(t):
        weight = t.get_fontweight()
        bold = weight == "bold" or (isinstance(weight, int) and weight >= 700)
        return (
            t.get_visible()
            and t.get_text() in to_letter
            and abs(t.get_fontsize() - LABEL_FONT) < 1e-6
            and bold == LABEL_BOLD
        )

    labels = [t for t in fig.findobj(Text) if is_label(t)]
    # Label anchors from matplotlib's own SVG (<text> at the baseline).
    for i, t in enumerate(labels):
        t.set_gid(f"panel-label-{i}")
    buf = io.BytesIO()
    fig.savefig(buf, format="svg", bbox_inches=bbox_inches)
    tree = etree.fromstring(buf.getvalue())
    anchors = []
    for i, t in enumerate(labels):
        (el,) = tree.xpath(
            f"//*[@id='panel-label-{i}']//*[local-name()='text']"
        )
        anchors.append(
            {
                "letter": to_letter[t.get_text()],
                "x": float(el.get("x")),
                "y": float(el.get("y")),
            }
        )
        t.set_gid(None)
    colors = [t.get_color() for t in labels]
    for t in labels:
        t.set_color("none")
    try:
        paths = save_figure(
            fig, out_dir, name, formats, png_dpi, bbox_inches=bbox_inches
        )
    finally:
        for t, c in zip(labels, colors):
            t.set_color(c)
    anchors.sort(key=lambda a: a["letter"])
    path = Path(out_dir) / f"{name}.labels.json"
    path.write_text(json.dumps(anchors, indent=2))
    print(
        f"{name}: unlabeled canvas, labels "
        + "".join(a["letter"] for a in anchors)
    )
    return paths
