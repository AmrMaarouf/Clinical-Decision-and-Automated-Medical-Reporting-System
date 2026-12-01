"""Assemble and verify the complete 7-section Arabic Report."""
import os
from typing import Optional

from mica_schemas import Extraction, Labs, Report, ReportMeta, Sections, Xray

from .guardrails import check_report
from .narrative import REPORT_PROMPT_VERSION, write_assessment, write_hpi
from .sections import (
    build_chief_complaint,
    build_investigations,
    build_past_history,
    not_mentioned_section,
)


def build_report(
    ex: Extraction,
    labs: Optional[Labs] = None,
    xray: Optional[Xray] = None,
    client=None,
    model: Optional[str] = None,
) -> Report:
    """Build a complete, guardrail-checked Report from Extraction, Labs, and Xray."""
    model = model or os.environ.get("LLM_MODEL")
    sections = Sections(
        chief_complaint=build_chief_complaint(ex),
        hpi=write_hpi(ex, client=client, model=model),
        past_history=build_past_history(ex),
        examination=not_mentioned_section(),
        investigations=build_investigations(labs=labs, xray=xray),
        assessment=write_assessment(ex, labs=labs, xray=xray, client=client, model=model),
        plan=not_mentioned_section(),
    )
    report = Report(
        case_id=ex.case_id,
        status="draft",
        sections=sections,
        meta=ReportMeta(model=model, prompt_version=REPORT_PROMPT_VERSION),
    )
    claims = check_report(report, ex, labs=labs, xray=xray)
    return report.model_copy(update={"unsupported_claims": claims})