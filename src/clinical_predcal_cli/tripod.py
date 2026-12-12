"""TRIPOD+AI (2024) reporting-checklist scaffold.

The 27 items below are an original, condensed paraphrase of the TRIPOD+AI
topic structure for use as an authoring scaffold.  They are not the official
wording; cite the TRIPOD+AI statement and use its checklist when submitting.
"""

from __future__ import annotations

from dataclasses import dataclass, field

SECTION_ORDER = [
    "title",
    "abstract",
    "introduction",
    "methods",
    "results",
    "discussion",
    "other",
]

SECTION_TITLES = {
    "title": "Title",
    "abstract": "Abstract",
    "introduction": "Introduction",
    "methods": "Methods",
    "results": "Results",
    "discussion": "Discussion",
    "other": "Other information",
}

BOTH = ("development", "validation")


@dataclass(frozen=True)
class ChecklistItem:
    number: int
    section: str
    topic: str
    prompt: str
    applies_to: tuple[str, ...] = BOTH
    guidance: tuple[str, ...] = field(default_factory=tuple)


ITEMS: tuple[ChecklistItem, ...] = (
    ChecklistItem(
        1,
        "title",
        "Title",
        "Identify the study as developing and/or validating a multivariable "
        "prediction model, name the target population and outcome, and state "
        "that artificial intelligence or machine learning was used when relevant.",
    ),
    ChecklistItem(
        2,
        "abstract",
        "Abstract",
        "Provide a structured summary covering the objective, data sources, "
        "participants, predictors, outcome, sample size, model type, performance "
        "measures, calibration, validation and main conclusions.",
    ),
    ChecklistItem(
        3,
        "introduction",
        "Rationale",
        "Explain the clinical problem, the existing evidence for prediction "
        "models in this setting, and why a new or updated model is needed.",
    ),
    ChecklistItem(
        4,
        "introduction",
        "Objectives",
        "State the objectives, including whether the work is model development, "
        "validation, updating, or a combination, and specify the intended use.",
    ),
    ChecklistItem(
        5,
        "methods",
        "Data sources",
        "Describe data sources, recruitment settings, dates of data collection, "
        "and how development and validation data relate to each other.",
    ),
    ChecklistItem(
        6,
        "methods",
        "Participants",
        "Report eligibility criteria, the flow of participants, and the number "
        "of individuals and events available for model development and validation.",
    ),
    ChecklistItem(
        7,
        "methods",
        "Outcome",
        "Define the outcome, its measurement, timing and adjudication, and how "
        "the prediction horizon was chosen.",
    ),
    ChecklistItem(
        8,
        "methods",
        "Predictors",
        "Define all candidate predictors, their measurement, timing, and any "
        "pre-processing, feature engineering or representation learning used.",
    ),
    ChecklistItem(
        9,
        "methods",
        "Sample size",
        "Justify the sample size and the number of events relative to model "
        "complexity, and describe any simulation or power calculation.",
    ),
    ChecklistItem(
        10,
        "methods",
        "Missing data",
        "Report the amount and pattern of missing data and the methods used for "
        "imputation or handling, including at validation.",
    ),
    ChecklistItem(
        11,
        "methods",
        "Model development",
        "Describe the model form, algorithm and hyperparameter tuning, predictor "
        "selection, internal validation, and how overfitting was controlled.",
        ("development",),
    ),
    ChecklistItem(
        12,
        "methods",
        "Performance measures",
        "Define discrimination, calibration and clinical-utility measures, the "
        "estimands, and any planned subgroup or fairness analyses.",
    ),
    ChecklistItem(
        13,
        "methods",
        "Internal validation",
        "Describe internal validation (for example bootstrapping or cross-"
        "validation), including how optimism was estimated and corrected.",
        ("development",),
    ),
    ChecklistItem(
        14,
        "methods",
        "External validation",
        "Describe external validation data, how the model was applied without "
        "refitting, and any recalibration or updating procedure.",
        ("validation",),
    ),
    ChecklistItem(
        15,
        "methods",
        "Fairness and subgroups",
        "Pre-specify subgroup and fairness analyses, including protected or "
        "clinically important groups, and how performance differences are judged.",
    ),
    ChecklistItem(
        16,
        "methods",
        "Model updating",
        "If the model was updated or recalibrated, describe what was changed, in "
        "which data, and how the updated model was evaluated.",
        ("validation",),
    ),
    ChecklistItem(
        17,
        "methods",
        "Open science",
        "State whether the protocol, data, code, model weights and prediction "
        "pipeline are available, and under what conditions.",
    ),
    ChecklistItem(
        18,
        "methods",
        "Patient and public involvement",
        "Describe any involvement of patients, the public or intended users in "
        "designing the study, choosing outcomes or interpreting results.",
    ),
    ChecklistItem(
        19,
        "results",
        "Participants",
        "Report participant flow, baseline characteristics, event counts and the "
        "number of records used in each analysis.",
    ),
    ChecklistItem(
        20,
        "results",
        "Model development",
        "Present the final model, its predictors and coefficients or architecture, "
        "and a worked example of how to obtain an individual prediction.",
        ("development",),
    ),
    ChecklistItem(
        21,
        "results",
        "Discrimination",
        "Report discrimination with confidence intervals in development and "
        "validation data, including any optimism-corrected estimates.",
    ),
    ChecklistItem(
        22,
        "results",
        "Calibration",
        "Report calibration-in-the-large, slope, calibration plots, and "
        "calibration measures with confidence intervals across the risk range.",
    ),
    ChecklistItem(
        23,
        "results",
        "Fairness and subgroups",
        "Report performance within pre-specified subgroups and any evidence of "
        "differential calibration or clinical utility.",
    ),
    ChecklistItem(
        24,
        "results",
        "External validation and updating",
        "Report all validation results, including any updating or recalibration, "
        "and compare performance with the original model.",
        ("validation",),
    ),
    ChecklistItem(
        25,
        "discussion",
        "Limitations",
        "Discuss limitations of the data, model, validation strategy and "
        "generalizability, including risks of bias.",
    ),
    ChecklistItem(
        26,
        "discussion",
        "Interpretation",
        "Interpret the findings in context, state the intended clinical use and "
        "avoid claims of benefit that the study did not evaluate.",
    ),
    ChecklistItem(
        27,
        "other",
        "Funding and declarations",
        "Report funding, conflicts of interest, protocol or registration details, "
        "and data and code availability.",
    ),
)


def parse_sections(text: str | None) -> list[str]:
    if not text:
        return list(SECTION_ORDER)
    wanted: list[str] = []
    for chunk in text.split(","):
        name = chunk.strip().lower()
        if not name:
            continue
        if name not in SECTION_TITLES:
            raise ValueError(
                f"unknown section {name!r}; choose from {', '.join(SECTION_ORDER)}"
            )
        if name not in wanted:
            wanted.append(name)
    if not wanted:
        raise ValueError("no sections selected")
    return [name for name in SECTION_ORDER if name in wanted]


def select_items(
    sections: list[str], study_type: str = "both"
) -> list[ChecklistItem]:
    if study_type not in ("development", "validation", "both"):
        raise ValueError("study type must be development, validation or both")
    selected: list[ChecklistItem] = []
    for item in ITEMS:
        if item.section not in sections:
            continue
        if study_type != "both" and study_type not in item.applies_to:
            continue
        selected.append(item)
    return selected


def checklist(study_type: str = "both", sections: str | None = None) -> dict:
    chosen_sections = parse_sections(sections)
    items = select_items(chosen_sections, study_type)
    return {
        "checklist": "TRIPOD+AI 2024 scaffold",
        "study_type": study_type,
        "sections": chosen_sections,
        "items_count": len(items),
        "items": [
            {
                "number": item.number,
                "section": item.section,
                "topic": item.topic,
                "item": item.prompt,
                "applies_to": list(item.applies_to),
                "reported": "",
                "page_or_section": "",
                "evidence": "",
            }
            for item in items
        ],
    }


def checklist_markdown(study_type: str = "both", sections: str | None = None) -> str:
    data = checklist(study_type, sections)
    lines = [
        "# TRIPOD+AI (2024) reporting checklist scaffold",
        "",
        f"- Study type: `{data['study_type']}`",
        f"- Items included: {data['items_count']} of 27",
        "- Status: scaffold only; fill `Where reported` and `Evidence` before submission.",
        "",
    ]
    current = None
    for item in data["items"]:
        if item["section"] != current:
            current = item["section"]
            lines.extend(["", f"## {SECTION_TITLES[current]}", ""])
        scope = "both" if item["applies_to"] == list(BOTH) else item["applies_to"][0]
        lines.append(f"- [ ] **{item['number']}. {item['topic']}** ({scope})")
        lines.append(f"  - {item['item']}")
        lines.append("  - Where reported:")
        lines.append("  - Evidence / comment:")
    lines.append("")
    lines.append(
        "Cite the TRIPOD+AI statement for the official checklist wording: "
        "Collins GS et al., BMJ 2024;385:e078378."
    )
    return "\n".join(lines) + "\n"
