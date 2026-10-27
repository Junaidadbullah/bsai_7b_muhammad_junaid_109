"""Part E | Produce a single-page, reproducible design justification PDF."""
from pathlib import Path
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, KeepTogether
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_LEFT
from reportlab.lib import colors
from reportlab.lib.units import inch

ROOT=Path(__file__).resolve().parent

def main():
    outfile=ROOT/'partE_justification.pdf'
    doc=SimpleDocTemplate(str(outfile),pagesize=(595.28,841.89),rightMargin=43,leftMargin=43,topMargin=35,bottomMargin=32)
    styles=getSampleStyleSheet()
    styles.add(ParagraphStyle(name='MyTitle',fontName='Helvetica-Bold',fontSize=16.5,leading=20,textColor=colors.HexColor('#17324e'),spaceAfter=7))
    styles.add(ParagraphStyle(name='Sub',fontName='Helvetica-Bold',fontSize=10.1,leading=13,textColor=colors.HexColor('#214e70'),spaceBefore=11,spaceAfter=4))
    styles.add(ParagraphStyle(name='BodyCustom',fontName='Helvetica',fontSize=9.2,leading=13.6,alignment=TA_LEFT,spaceAfter=4))
    styles.add(ParagraphStyle(name='Note',fontName='Helvetica',fontSize=8,leading=11,textColor=colors.HexColor('#4c5c68')))
    section=lambda heading,body:[Paragraph(heading,styles['Sub']),Paragraph(body,styles['BodyCustom'])]
    story=[Paragraph('Week 5 | Design Justification',styles['MyTitle']),
           Paragraph('<b>Muhammad Junaid</b>  |  Roll 109  |  BSAI 7B  |  CDB601220',styles['Note']),Spacer(1,8)]
    story+=section('1. Four variables, four channels (D1)',
       'The more precise comparisons use <b>position</b>: GDP per capita uses the horizontal log axis (USD/person) '
       'and healthcare access uses vertical position on its honest 0–100 scale. Population (millions) uses less-precise '
       '<b>marker area</b>, not radius; the 24–900 pt² range keeps small marks visible without overwhelming neighbours. '
       'The three-reference legend uses real population values. <b>Hue</b> identifies the six regions rather than suggesting '
       'a numerical ranking. Four countries are directly labelled. The $120,219 GDP outlier Aldonia remains visible '
       'on the log axis rather than being silently excluded.')
    story+=section('2. Parallel coordinates choices (D2)',
       'I chose <b>percentile-rank scaling</b> for the five numeric indicators because the GDP extreme compresses 58/60 '
       'observations below 0.10 under min–max scaling; rank scaling loses gap sizes, which is stated on the figure. '
       'Axis order was computed from the original data by <b>greedy absolute Pearson correlation</b>, before interpreting '
       'the final figure: healthcare_access → cases_per_100k → urban_pct → median_age → gdp_pc. Lines from the '
       'Andara region are red; other observations remain grey. The access-to-incidence crossing (r = -0.799) and '
       'the adjoining urban-to-median-age co-movement (r = +0.644) can both be followed as a continuous five-variable '
       'profile for the same country. A pairwise scatter matrix gives separate two-variable projections but does '
       'not trace each entire observation across adjacent variables in a single connected path.')
    story+=section('3. Mapping decisions (D3)',
       'The denominator is <b>resident population</b>, yielding <b>cases per 100,000 residents</b> and avoiding '
       'population-driven counts. I use five <b>Jenks natural-break</b> classes, with every boundary printed, '
       'to separate the observed clusters rather than use a misleading rainbow. A single sequential blue ramp means darker '
       'equals a higher rate. The supplied 2026 fictional district boundaries are transformed from longitude/latitude '
       'to a <b>Lambert cylindrical equal-area projection</b>; no geographic areas are calculated in degrees. '
       'All 24 codes join, with zero missing rows, and zero units suppressed or merged. Raw counts appear as '
       'a separate zero-baseline bar chart, never as the map shading. The source is the CDB601220 course-generated '
       'synthetic dataset, not real public-health surveillance.')
    story+=section('4. Counterfactual, reader evidence and responsibility',
       'If I shaded <b>raw case counts</b>, the darkest districts would be D17, D13 and D09; the highest rates '
       'are instead D19, D20 and D21 (no top-three overlap). Cases correlate with population at +0.986, so '
       'a count map could unfairly suggest that residents of populous places face the highest individual risk. '
       'In Part C, five user-reported reader sets had mean overlap 1.60 of three choices between a crime-count map '
       'and a crime-rate map, showing that the denominator changes apparent priorities. These readings were '
       'about high-looking counties rather than an actual policing decision; no participants gave recorded reasons. '
       'No units were suppressed in the supplied aggregate outbreak map. For smaller units I use the Part B '
       '95% Poisson funnel (1 of 40 outside); small-area rates should not be published as stable hotspots '
       'without a stated reliability or suppression policy.')
    story.append(Spacer(1,6))
    story.append(Paragraph('Source: CDB601220 Week 5 TASKS.md and DATA_DICTIONARY.md (course-provided fictional data). '
        'Charts: partD_bubble.png, partD_pcp.png, partD_choropleth.png. Reader audit: partC_experiment_analysis.md.',styles['Note']))
    doc.build(story)
    print('Part E: one-page PDF written to',outfile)

if __name__=='__main__':main()
