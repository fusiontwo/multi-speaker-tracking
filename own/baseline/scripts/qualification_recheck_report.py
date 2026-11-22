"""Append a measured replay to a copy of the frozen seven-page qualification report."""
from io import BytesIO
from pathlib import Path
import json

import pymupdf
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from evaluation.io import digest, read_jsonl

R = Path("results/metrics/qualification_recheck")
PREVIOUS = Path("results/observations/six_method_reliability.pdf")
FINAL = PREVIOUS.with_name("six_method_reliability_rechecked.pdf")


def main():
    prior = json.loads(Path("results/logs/method_reliability_delivery.json").read_text())
    if digest(PREVIOUS) != prior["files"][str(PREVIOUS)]:
        raise ValueError("The signed report differs")
    trace = json.loads((R/"arraydps/summary.json").read_text())
    scores = json.loads((R/"rescored.json").read_text())
    rows = read_jsonl(R/"arraydps/guidance.jsonl")
    body = []
    def paragraph(text, size=10):
        style=ParagraphStyle("appendix",fontName="Helvetica-Bold" if size>10 else "Helvetica",
                             fontSize=size, leading=size*1.34,spaceAfter=6,textColor=colors.HexColor("#20313c"))
        body.append(Paragraph(text,style))
    def table(cols, data, widths):
        obj=Table([cols,*data],colWidths=widths,repeatRows=1,hAlign="LEFT")
        obj.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#e5eef1")),
            ("FONTNAME",(0,0),(-1,0),"Helvetica-Bold"),("FONTSIZE",(0,0),(-1,-1),9),
            ("LINEBELOW",(0,-1),(-1,-1),.5,colors.HexColor("#8097a2")),
            ("ALIGN",(1,1),(-1,-1),"RIGHT")]))
        body.extend([obj,Spacer(1,7)])
    paragraph("Appendix | Independent score recount and sampler replay",16)
    paragraph("23 November 2026. The preceding seven pages reproduce the sealed report. This appendix checks the qualifications using the original recordings, saved predictions and a deterministic replay on one previously evaluated meeting.")
    paragraph("Beyond DER and PhaseCoder",12)
    b=scores['beyond']
    paragraph(f"All {b['meetings']} NOTSOFAR session DER and JER scores agreed when recalculated from original UEM, references and decoded intervals. The empty-collar, overlap-inclusive pooled DER is {100*b['DER']:.2f}% and confusion is {100*b['CF']:.2f}%. First-stop count six occurred in all {b['counts']['6']} sessions. For PhaseCoder the archived 38-way azimuth probabilities were decoded again. Among 270 single-active LOCATA windows, the Colab convention scored 0 at either gain, the signed convention scored 31 at the raw level and 235 at common gain. Abstentions remain in each denominator.")
    paragraph("ArrayDPS | Differentiated observation terms",12)
    paragraph(f"The first NOTSOFAR excerpt in the frozen roster ({trace['session']}, {trace['start_s']:.0f}-{trace['start_s']+trace['duration_s']:.0f} s) used three microphones, two supplied sources, the released solver and seed {trace['seed']}. We observed the scalar actually passed to autograd and its component losses on padded input. All {trace['guidance_evaluations']} evaluations had a finite nonzero input gradient. The IVA filter was held fixed for {trace['filters_fixed']} evaluations. The reference penalty was active for {trace['reference_active']}.")
    table(["Step (0-based)","Filter","Reference gate","Array SSE","Reference SSE","Guidance loss"],
        [[str(a["step"]),"IVA" if a["fixed_iva_filter"] else "Refit","On" if a["reference_active"] else "Off",*[f"{a[k]:.5g}" for k in ("all_mic_sse","reference_sse","effective_guidance_loss")]]
          for a in rows if a["evaluation"]=="predictor" and a["step"] in {0,99,100,199,200,399}],
        [70,66,82,77,87,80])
    paragraph(f"The array SSE sums squared residuals over samples and averages over microphones. It rose on {trace['all_mic_step_increases']} of 399 successive predictor transitions. The effective loss also changes definition at the reference gate. These values quantify the observation term; the full diffusion posterior density was unavailable. The two virtual sources and two reference images were each 32,000 samples at 8 kHz. All four decoded float32 outputs were bit-identical to their archived counterparts. WAV container comparisons excluded only the generated PEAK timestamp.")
    a=scores["arraydps"]["transcripts"]
    paragraph("Downstream transfer",12)
    paragraph(f"On this excerpt the raw microphone transcript had 9 errors in 15 words and the separated images had 15 errors. Across both frozen 18-excerpt cohorts a fresh MeetEval score and independent exhaustive word-edit permutations reproduced all totals. LibriCSS had {a['libricss/raw']['errors']} raw and {a['libricss/oracle']['errors']} separated errors in 409 words. NOTSOFAR had {a['notsofar/raw']['errors']} and {a['notsofar/oracle']['errors']} in 259 words. The verified lowering of the observation residual is compatible with worse target recognition.")
    paragraph("Replay from the project root",12)
    paragraph(".venv-gpu/bin/python -m experiments.arraydps_guidance_replay<br/>.venv/bin/python -m experiments.recheck_qualified_scores<br/>.venv/bin/python -m scripts.qualification_recheck_report",9)
    one=BytesIO()
    doc=SimpleDocTemplate(one,pagesize=A4,leftMargin=20*mm,rightMargin=20*mm,topMargin=14*mm,bottomMargin=16*mm,invariant=True)
    doc.build(body)
    with pymupdf.open(PREVIOUS) as original, pymupdf.open(stream=one.getvalue(),filetype="pdf") as add, pymupdf.open() as result:
        assert len(original)==7 and len(add)==1
        result.insert_pdf(original)
        result.insert_pdf(add)
        data=result.tobytes(garbage=4,deflate=True,no_new_id=True)
        with pymupdf.open(stream=data,filetype="pdf") as check:
            assert all(check[i].get_text()==page.get_text() for i,page in enumerate(original))
            assert "Downstream transfer" in check[-1].get_text()
    if FINAL.exists():
        if FINAL.read_bytes()!=data:raise ValueError("Existing final report differs")
    else:
        FINAL.write_bytes(data)
    print(FINAL)

if __name__=="__main__":
    main()
