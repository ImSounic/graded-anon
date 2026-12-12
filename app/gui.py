"""Gradio front end for graded anonymisation: detect, review, then choose a level.

The three screens follow the pipeline:

1. **Detect** — pooled spans from the baseline detectors, merged into units.
2. **Review** — only the units conformal routing is unsure about, each in its sentence,
   with the clock running. This is the screen RQ1 exists for: the router promises that
   routing this many units keeps the expected miss rate under alpha.
3. **Levels** — L1, L2 and L3 of the reviewed document, produced together.

The level is chosen *after* review on purpose. Review decides which units are identifiers
at all, which is a level-independent question, so one review pass yields all three levels.

Routing uses the `agreement` scorer and the thresholds calibrated on TAB dev_calib
(`results/routing/tab_dev_calib_thresholds.json`). Agreement is the share of the five
detectors of RQ1 that proposed a unit; the LLM detector runs only on the cluster, so in
this app it never fires and a unit can score at most 0.8. The denominator stays 5 so the
scores mean what the calibration measured.

Run:  uv run python app/gui.py
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass

import gradio as gr

from anon import RESULTS_DIR
from anon.anonymise.identifier_type import label_spans
from anon.anonymise.levels import apply_level, merge_units
from anon.detectors.base import Span

MAX_ROWS = 100  # review rows built up front; Gradio needs a fixed component count
N_RQ1_DETECTORS = 5  # llm + the four below, as calibrated
DETECTOR_CHOICES = ["llm", "gliner_t0.3", "spacy_trf", "spacy_lg", "presidio_default"]
DEFAULT_DETECTORS = ["gliner_t0.3", "spacy_lg", "presidio_default"]
THRESHOLD_FILE = RESULTS_DIR / "routing" / "tab_dev_calib_thresholds.json"

_detectors: dict[str, object] = {}


def get_detector(name: str, model: str = "", base_url: str = ""):
    """Build a detector once and keep it; GLiNER and the spaCy transformer are slow to load."""
    if name == "llm":
        key = f"llm::{model}::{base_url}"
        if key not in _detectors:
            from anon.detectors.llm_detector import LlmDetector

            # v3, propagate and filter_generic reproduce the cluster run
            # llm_Qwen3.5-9B_v3_doc_filt, so GUI spans mean the same thing as the paper's.
            _detectors[key] = LlmDetector(model, base_url, prompt_version="v3",
                                          propagate=True, filter_generic=True, name="llm")
        return _detectors[key]
    if name not in _detectors:
        if name.startswith("gliner"):
            from anon.detectors.gliner_detector import GlinerDetector

            threshold = float(name.split("_t")[1]) if "_t" in name else 0.3
            _detectors[name] = GlinerDetector(threshold=threshold)
        elif name.startswith("spacy_"):
            from anon.detectors.spacy_detector import SpacyNerDetector

            _detectors[name] = SpacyNerDetector("en_core_web_" + name.removeprefix("spacy_"))
        elif name.startswith("presidio_"):
            from anon.detectors.presidio_detector import PresidioDetector

            _detectors[name] = PresidioDetector(name.removeprefix("presidio_"))
        else:
            raise ValueError(name)
    return _detectors[name]


def load_thresholds(scorer: str, target: str, alpha: float,
                    beta: float) -> tuple[float, float]:
    """(t_keep, t_mask) for this scorer and budget, from the calibration file."""
    rows = json.loads(THRESHOLD_FILE.read_text(encoding="utf-8"))["thresholds"]
    for row in rows:
        if (row["scorer"] == scorer and row["target"] == target
                and abs(row["alpha"] - alpha) < 1e-9 and abs(row["beta"] - beta) < 1e-9):
            if not row["feasible"]:
                workable = sorted({r["alpha"] for r in rows if r["scorer"] == scorer
                                   and r["target"] == target and r["feasible"]})
                hint = (f"Calibration found one at alpha {workable}."
                        if workable else
                        "Calibration found none at any alpha for this target; "
                        "try target 'direct'.")
                raise gr.Error(
                    f"No feasible threshold for the '{scorer}' scorer at alpha={alpha}, "
                    f"target '{target}'. {hint}"
                )
            t_mask = row["t_mask"]
            return row["t_keep"], (1.1 if t_mask is None else t_mask)
    raise gr.Error(
        f"scorer={scorer}, target={target}, alpha={alpha}, beta={beta} "
        f"is not in the calibration file."
    )


@dataclass
class RoutedUnit:
    start: int
    end: int
    text: str
    label: str
    identifier_type: str
    agreement: float
    sources: tuple[str, ...]
    llm_p: float = float("nan")

    def score(self, scorer: str) -> float:
        """A unit the chosen scorer cannot see scores 0, which routes it to auto-keep."""
        if scorer == "agreement":
            return self.agreement
        value = self.llm_p
        return 0.0 if value != value else value


@dataclass
class Session:
    text: str = ""
    auto_mask: list[RoutedUnit] = None
    review: list[RoutedUnit] = None
    auto_keep: list[RoutedUnit] = None
    started: float = 0.0


def highlight(text: str, start: int, end: int, width: int = 160) -> str:
    """The span in its surroundings, the span itself in bold, as Markdown."""
    lo, hi = max(0, start - width), min(len(text), end + width)
    if lo > 0 and (cut := text.find(" ", lo, start)) != -1:
        lo = cut + 1
    if hi < len(text) and (cut := text.rfind(" ", end, hi)) != -1:
        hi = cut
    before = " ".join(text[lo:start].split())
    span = " ".join(text[start:end].split())
    after = " ".join(text[end:hi].split())
    lead = "… " if lo > 0 else ""
    tail = " …" if hi < len(text) else ""
    return f"{lead}{before} **{span}** {after}{tail}"


def detect(text, names, target, alpha, beta, mask_direct, person, model, base_url,
           scorer_choice, progress=gr.Progress()):
    if not text or not text.strip():
        raise gr.Error("Paste some text first, or upload a .txt file.")
    if not names:
        raise gr.Error("Pick at least one detector.")

    if "llm" in names and not server_is_up(base_url):
        raise gr.Error(
            f"The 'llm' detector needs a local LLM server, and nothing answered at "
            f"{base_url}. Start llama-server, or untick 'llm'."
        )

    # Agreement is meaningless with one detector: everything scores 1/5 and the keep
    # threshold throws the lot away. RQ1 calibrated a second scorer for exactly that
    # case, the LLM's own token probability, so prefer it whenever the LLM is running.
    scorer = scorer_choice
    if scorer == "auto":
        scorer = "llm" if "llm" in names else "agreement"
    if scorer == "llm" and "llm" not in names:
        raise gr.Error("The 'llm' scorer needs the 'llm' detector ticked.")

    t_keep, t_mask = load_thresholds(scorer, target, float(alpha), float(beta))

    pooled: list[Span] = []
    for i, name in enumerate(names):
        began = time.perf_counter()
        progress(i / (len(names) + 1), desc=f"Running {name} (first load can take a minute)")
        print(f"[detect] {name}: loading and running...", flush=True)
        engine = get_detector(name, model, base_url)
        # Only the LLM detector takes the protected person; the prompt drops the line
        # when it is empty, so an unnamed document still works.
        found = (engine.detect(text, person=person.strip() or None) if name == "llm"
                 else engine.detect(text))
        print(f"[detect] {name}: {len(found)} spans in "
              f"{time.perf_counter() - began:.1f}s", flush=True)
        pooled += [Span(s.start, s.end, s.label, s.score, name, s.identifier_type)
                   for s in found]

    units = merge_units(text, label_spans(pooled))
    llm_spans = [sp for sp in pooled if sp.source == "llm"]

    def llm_p(u) -> float:
        """Best LLM probability among the LLM spans inside this unit, NaN when none."""
        hits = [sp.score for sp in llm_spans if sp.start < u.end and sp.end > u.start]
        return max(hits) if hits else float("nan")

    routed = [RoutedUnit(u.start, u.end, u.text, u.label, u.identifier_type,
                         len(u.sources) / N_RQ1_DETECTORS, u.sources, llm_p(u))
              for u in units]

    progress(len(names) / (len(names) + 1), desc="Routing")
    top = max(t_keep, t_mask)

    def forced(u) -> bool:
        """Direct identifiers bypass agreement routing when the safeguard is on.

        Agreement routes them badly: an email, a phone number or an ID number is found by
        Presidio pattern rules and by nothing else, so it scores low and gets filed as not
        worth a reviewer's time, precisely because it is unambiguous."""
        return mask_direct and u.identifier_type == "DIRECT"

    auto_mask = [u for u in routed if forced(u) or u.score(scorer) >= top]
    auto_keep = [u for u in routed if not forced(u) and u.score(scorer) < t_keep]
    review = [u for u in routed if u not in auto_keep and u not in auto_mask]

    session = Session(text=text, auto_mask=auto_mask, review=review,
                      auto_keep=auto_keep, started=0.0)

    reachable = len(names) / N_RQ1_DETECTORS
    warn = ""
    if scorer == "agreement" and reachable <= t_keep:
        warn = (f"\n\n**Heads up:** agreement is scored out of {N_RQ1_DETECTORS} detectors "
                f"and you ran {len(names)}, so nothing can score above {reachable:.1f} "
                f"while the keep threshold is {t_keep:.2f}. Almost everything will be left "
                f"alone. Tick the `llm` detector to use its own confidence instead, add "
                f"detectors, or raise alpha.")

    shown = review[:MAX_ROWS]
    overflow = ("\n\nOnly the first %d of %d are shown; the rest are treated as masked."
                % (MAX_ROWS, len(review))) if len(review) > MAX_ROWS else ""
    summary = (
        f"**{len(routed)} units found.** "
        f"{len(auto_mask)} masked automatically, {len(auto_keep)} left alone, "
        f"**{len(review)} need your decision**.\n\n"
        f"Scored by **{scorer}**"
        + (f" (chosen automatically because you ran {'the llm detector' if scorer == 'llm' else 'no llm detector'})"
           if scorer_choice == "auto" else "")
        + f", thresholds from the TAB dev_calib calibration: keep below {t_keep:.2f}, "
        f"mask at or above {max(t_keep, t_mask):.2f}."
        + warn + overflow
    )

    updates = []
    for i in range(MAX_ROWS):
        if i < len(shown):
            u = shown[i]
            caption = (f"`{u.label}` · {u.identifier_type.lower()} · agreement "
                       f"{u.agreement:.1f} · {', '.join(u.sources)}")
            updates += [gr.update(visible=True),
                        gr.update(value=f"{caption}\n\n{highlight(text, u.start, u.end)}"),
                        gr.update(value="mask")]
        else:
            updates += [gr.update(visible=False), gr.update(value=""), gr.update(value="mask")]

    status = (f"Done: {len(routed)} units found, **{len(review)} need your decision**. "
              f"Open the **2. Review** tab.")
    return ([session, summary, gr.Tabs(selected="review_tab"), gr.update(value=""), status]
            + updates)


def start_timer(session: Session):
    if session is None:
        raise gr.Error("Run the detector first.")
    session.started = time.perf_counter()
    return session, "Clock running. Decide each one, then press **Apply decisions**."


def server_is_up(base_url: str) -> bool:
    import httpx

    try:
        httpx.get(f"{base_url.rstrip('/')}/models", timeout=3.0).raise_for_status()
        return True
    except Exception:
        return False


def apply_decisions(session: Session, model, base_url, *choices, progress=gr.Progress()):
    if session is None:
        raise gr.Error("Run the detector first.")
    elapsed = (time.perf_counter() - session.started) if session.started else 0.0

    shown = session.review[:MAX_ROWS]
    decisions = list(choices)[:len(shown)]
    accepted = [u for u, c in zip(shown, decisions) if c == "mask"]
    rejected = [u for u, c in zip(shown, decisions) if c != "mask"]
    kept = session.auto_mask + accepted + session.review[MAX_ROWS:]

    spans = [Span(u.start, u.end, u.label, 1.0, "+".join(u.sources), u.identifier_type)
             for u in kept]

    texts, logs = {}, {}
    generaliser = None
    l2_note = ""
    progress(0.1, desc="Looking for an LLM server")
    if server_is_up(base_url):
        from anon.anonymise.generalise import LlmGeneraliser

        generaliser = LlmGeneraliser(model, base_url)
    else:
        l2_note = (f"\n\n**L2 was skipped**: no LLM server answered at `{base_url}`. "
                   f"Start one and press Apply again.")

    for n, level in enumerate(("L1", "L2", "L3")):
        busy = " (the generaliser is writing, this is the slow one)" if (
            level == "L2" and generaliser is not None) else ""
        progress(0.2 + 0.25 * n, desc=f"Building {level}{busy}")
        if level == "L2" and generaliser is None:
            texts[level] = "(L2 needs a running LLM server for the generaliser.)"
            logs[level] = []
            continue
        out, log = apply_level(session.text, spans, level,
                               generaliser=generaliser, doc_id="gui")
        texts[level] = out
        logs[level] = log

    per_unit = (elapsed / len(shown)) if shown else 0.0
    stats = (
        f"**Review took {elapsed:.0f} s** for {len(shown)} units, {per_unit:.1f} s each.\n\n"
        f"You masked {len(accepted)} and kept {len(rejected)}. "
        f"With {len(session.auto_mask)} masked automatically, "
        f"{len(kept)} units are hidden in the output below."
        + l2_note
    )

    counts = {}
    for level, log in logs.items():
        if log:
            tally: dict[str, int] = {}
            for row in log:
                tally[row["action"]] = tally.get(row["action"], 0) + 1
            counts[level] = ", ".join(f"{k} {v}" for k, v in sorted(tally.items()))
    breakdown = "\n".join(f"- **{k}**: {v}" for k, v in counts.items())

    return (stats + ("\n\n" + breakdown if breakdown else ""),
            texts["L1"], texts["L2"], texts["L3"], gr.Tabs(selected="levels_tab"))


def read_upload(path):
    if not path:
        return gr.update()
    return gr.update(value=open(path, encoding="utf-8", errors="replace").read())


with gr.Blocks(title="Graded anonymisation") as demo:
    gr.Markdown(
        "# Graded anonymisation\n"
        "Detect identifiers, review the ones the router is unsure about, then read the "
        "document back at three levels of anonymisation."
    )
    session_state = gr.State(None)

    with gr.Tabs() as tabs:
        with gr.Tab("1. Detect", id="detect_tab"):
            with gr.Row():
                with gr.Column(scale=3):
                    text_in = gr.Textbox(label="Document", lines=18,
                                         placeholder="Paste the text to anonymise…")
                    upload = gr.File(label="…or upload a .txt file", file_types=[".txt"])
                with gr.Column(scale=1):
                    person_in = gr.Textbox(
                        value="", label="Person to protect (optional)",
                        info="Only the llm detector uses this; it is told whom to shield.")
                    mask_direct_in = gr.Checkbox(
                        value=True, label="Always mask direct identifiers",
                        info=("Emails, phones and ID numbers are found by Presidio alone, "
                              "so agreement routing skips them. Untick to see that happen."))
                    detectors_in = gr.CheckboxGroup(
                        DETECTOR_CHOICES, value=DEFAULT_DETECTORS, label="Detectors",
                        info="spacy_trf and gliner_t0.3 are slow to load the first time.")
                    scorer_in = gr.Dropdown(
                        ["auto", "agreement", "llm"], value="auto", label="Routing score",
                        info="auto picks llm when the llm detector is on, else agreement. "
                             "Agreement needs several detectors to mean anything.")
                    target_in = gr.Radio(["all", "direct"], value="all",
                                         label="Protect which identifiers")
                    alpha_in = gr.Dropdown([0.02, 0.05, 0.1, 0.15, 0.2], value=0.1,
                                           label="alpha — miss budget",
                                           info="Share of identifiers allowed to slip through.")
                    beta_in = gr.Dropdown([0.0, 0.05, 0.1, 0.2], value=0.1,
                                          label="beta — over-masking budget")
                    gr.Markdown("**Local LLM server** — used by the `llm` detector "
                                "and by L2.")
                    model_in = gr.Textbox(value="Qwen3.5-9B", label="Model",
                                          info="Whatever llama-server is serving.")
                    url_in = gr.Textbox(value="http://127.0.0.1:8080/v1", label="Server URL")
                    detect_btn = gr.Button("Detect", variant="primary")
                    status_out = gr.Markdown()

        with gr.Tab("2. Review", id="review_tab"):
            summary_out = gr.Markdown()
            with gr.Row():
                start_btn = gr.Button("Start review (starts the clock)", variant="primary")
                apply_btn = gr.Button("Apply decisions", variant="primary")
            timer_note = gr.Markdown()
            gr.Markdown("Mask = this really is an identifier. Keep = the detector was wrong.")
            review_rows = []
            for _ in range(MAX_ROWS):
                with gr.Row(visible=False) as row:
                    row_md = gr.Markdown()
                    row_choice = gr.Radio(["mask", "keep"], value="mask", show_label=False,
                                          container=False, scale=0)
                review_rows.append((row, row_md, row_choice))

        with gr.Tab("3. Levels", id="levels_tab"):
            stats_out = gr.Markdown()
            with gr.Tab("L1 — direct identifiers pseudonymised"):
                l1_out = gr.Textbox(lines=20, label="Anonymised text", buttons=["copy"])
            with gr.Tab("L2 — indirect details generalised"):
                l2_out = gr.Textbox(lines=20, label="Anonymised text", buttons=["copy"])
            with gr.Tab("L3 — indirect details removed"):
                l3_out = gr.Textbox(lines=20, label="Anonymised text", buttons=["copy"])

    upload.change(read_upload, upload, text_in)

    row_outputs = [c for row in review_rows for c in row]
    detect_btn.click(
        lambda: "Running the detectors… the first run loads spaCy and can take a minute.",
        None,
        status_out,
    ).then(
        detect,
        [text_in, detectors_in, target_in, alpha_in, beta_in, mask_direct_in,
         person_in, model_in, url_in, scorer_in],
        [session_state, summary_out, tabs, timer_note, status_out] + row_outputs,
        show_progress_on=[status_out],
    )
    start_btn.click(start_timer, session_state, [session_state, timer_note])
    apply_btn.click(
        apply_decisions,
        [session_state, model_in, url_in] + [row[2] for row in review_rows],
        [stats_out, l1_out, l2_out, l3_out, tabs],
    )

if __name__ == "__main__":
    demo.launch(inbrowser=True)
