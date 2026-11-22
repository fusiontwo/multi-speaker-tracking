"""Attach individual visual observations and visible PDF font metadata to the 60 reviewed figures."""
import csv
import json
import re
from pathlib import Path

import pymupdf as fitz

from evaluation.io import digest


SCHEMATICS = [
    'Blue scheduling modules and peach state-check modules share a left-to-right flow. Braces label subsystem boundaries.',
    'Two horizontal schedules align service and agent rows. Hatched request bars keep the two requests distinguishable on the same clock.',
    'Orange execution intervals, hatched interference and separate start/completion arrows distinguish kinds of time on one axis.',
    'The scalar and vector tables share one magnified dashed frame. Row examples clarify lookup indexing; small cell text requires a wide panel.',
    'Parallel weight and activation columns converge into one output. Dashed rectangles enclose the two computational stages.',
    'Three black-outline tensors use matching gray selected tiles and braces for dimensions. Stacked sheets encode the third axis.',
    'Four equation boxes are connected by arrows labelled with arithmetic operations; row numbers sit above the equations.',
    'Scene thumbnails, processor lanes and feature maps align at the same frame boundaries. Narrow vertical guides connect representations.',
    'Image-like feature maps sit in a data-flow diagram; a yellow NPU path contrasts with a gray GPU path.',
    'Paired masks, padded values and decoder output share a flow; a thick red bypass arrow remains visible over black local edges.',
    'A thermal marker on a processor timeline points to a numeric latency table and two magnified execution insets.',
    'Three tinted bands separate generation, assessment and selection. The distributions are explanatory icons without measurement axes.',
    'Two simple distribution cartoons use both point shape and outline color. The domain captions identify the two mechanisms.',
    'The model input, losses and pseudo-label assignment are grouped into tinted regions; dashed boxes organize the losses.',
    'Matched task inputs top two aligned panels. Dotted phone-screen links make visible how many interactions each approach requires.',
    'A horizontal split separates offline and online actions; the central application document is reused in both flows.',
    'Highlighted screen components are linked to machine-readable text by matching colors and dashed guides.',
    'Signal-processing, network and modular paths use arrows and three consistently colored blocks, with symbols repeated below.',
    'Two lettered panels use black operation boxes and green trainable boxes for operator and iterative unrolling.',
    'Two algorithm rows share a right-hand grid of directional plots; target, interference and response curves occupy common angle grids.',
    'A branching pipeline shares raw input across three tasks. Dashed colored modules mark the operations replaced on each branch.',
    'A two-by-three montage presents the same scene via six modalities. Each view retains its own physical axes or color scale.',
    'A room schematic labels the sensor, target and nuisance object at physical positions. An enlarged inset explains the optical geometry.',
    'Original thermal data, primitive estimates, geometric fusion and tasks use aligned columns with intermediate feature maps.',
    'Three illustrated panels separate soundscape input, interface control and output. Repeated source icons show which sounds persist.',
    'Two labeled waveforms enter and leave a vertical pipeline. Insets contrast the frequency and time axes of the repeated block.',
    'Seven photographic environments have equal-height crops and narrow separators; there is no quantitative axis.',
    'The channel diagram links a sequence of measured-like features to reconstruction stages. Dashed borders group related optimization steps.',
    'Forward and backward physical paths have separate colors and opposite arrows. The metasurface provides a shared geometric reference.',
    'Red forward and blue gradient paths share the physical blocks; thumbnail outputs and ground truth meet at the loss.',
]
GRAPHS = [
    'Utility and waiting time use separate units and aligned category groups. Direct values supplement hatch-coded bars.',
    'Workload rows and metric columns form a grid. Axis scales differ by metric and are hard to read at single-column width.',
    'Two line styles use circles and crosses; the shared batch-size axis makes early changes and the high-batch plateau visible.',
    'Three policy groups each contain normal and urgent bars. Hatching differentiates priorities within the same orange hue.',
    'Latency in milliseconds is plotted against bits per weight. Point labels, dashed frontiers and directional arrows identify specific comparisons.',
    'Two large grids compare hardware and thread modes; model legends repeat at block level. Small labels need full-page width.',
    'Two hardware columns align three model rows, with hatch and fill distinguishing implementations. A shared legend is placed below.',
    'Each ablation stage has a value above its bar. A dashed baseline spans each thread-mode panel in the same throughput units.',
    'Categorical success and a time-series latency trace occupy distinct panels. A deadline and thermal event are annotated in the trace.',
    'Two accuracy measures display direction arrows next to their unit labels and repeat the method colors for each device.',
    'Four vertically aligned traces share time but retain their own axes. The thermal event links frequency, resolution and latency.',
    'Horizontal stacked bars break down milliseconds by operation; a two-row legend sits above them.',
    'Four distribution panels share model colors. Row and column captions distinguish domain and margin definitions.',
    'Hatching differentiates five methods; dashed local baselines cross the two domain groups.',
    'Solid and dashed curves distinguish filtered and unfiltered conditions without changing the train and test colors.',
    'Two line panels share synthetic-to-real ratio values. The vertical limits differ and need to be read per domain.',
    'Device-specific panels show per-app latency and labelled horizontal averages; angled app names fit dense categories.',
    'Parameter-size groups compare two methods on two outcomes. Vertical arrows quantify paired bar changes.',
    'A dense grid shares a top legend across sensing scenarios; the component units change across rows.',
    'Sensor families split the category axis with dashed vertical lines. Redundant hatches distinguish method bars.',
    'Two empirical CDFs use separate error axes in metres with the same method colors, enabling shape and tail comparisons.',
    'Ground truth and two predictions share a breathing-rate time trace. Dashed lines and point symbols distinguish overlapping traces.',
    'A logarithmic cost axis spans four orders of magnitude. Marker shape and color group sensors in the accuracy–cost plane.',
    'Shared operation colors and a common latency limit make GPU and NPU stacked bars comparable across input shapes.',
    'Adjacent accuracy, precision and recall panels repeat source-count groups and method colors, each with its own vertical scale.',
    'Device-specific runtime CDFs share seconds and the full probability range. Distinct line colors identify the devices.',
    'Three listening outcomes use the same opinion scale; printed values identify the small clarity difference.',
    'Horizontal 100-percent stacked bars align all questionnaire items; the rating-scale legend sits above the rows.',
    'Four RMSE CDFs use both line pattern and color. A shared legend above the plot leaves distribution tails visible.',
    'Four large bars use direct method labels on a rotated axis. The raw RMSE scale starts at zero.',
]


def main():
    audit=Path('results/reference_review')
    rows=json.loads((audit/'figure_audit.json').read_text())
    notes={f'{prefix}{i:02}':note for prefix,group in [('F',SCHEMATICS),('G',GRAPHS)] for i,note in enumerate(group,1)}
    if {r['id'] for r in rows}!=set(notes) or len(notes)!=60:
        raise ValueError('Reference figure inventory changed')
    result=[]
    for r in rows:
        if digest(r['png'])!=r['png_sha256'] or digest(r['pdf'])!=r['pdf_sha256']:
            raise ValueError('Reference source changed')
        with fitz.open(r['pdf']) as pdf:
            spans=[s for page in pdf for b in page.get_text('dict',clip=page.rect)['blocks']
                   for line in b.get('lines',[]) for s in line['spans'] if s['text'].strip()]
        fonts=sorted({re.sub(r'^[A-Z]{6}\+','',s['font']) for s in spans})
        sizes=[s['size'] for s in spans]
        result.append(dict(id=r['id'],paper=r['paper'],png_sha256=r['png_sha256'],pdf_sha256=r['pdf_sha256'],
            visible_pdf_fonts=' | '.join(fonts),smallest_extractable_pt=min(sizes) if sizes else None,
            largest_extractable_pt=max(sizes) if sizes else None,individual_visual_observation=notes[r['id']]))
    with (audit/'individual_design_review.csv').open('w',newline='') as out:
        writer=csv.DictWriter(out,fieldnames=list(result[0]));writer.writeheader();writer.writerows(result)


if __name__=='__main__':
    main()
