from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.dml.color import RGBColor
from pathlib import Path

OUT = Path(r"D:\PGTM\PGTM_cloud_backup_20260909_light\paper_latest\paper\figures")
OUT.mkdir(parents=True, exist_ok=True)

navy = RGBColor(28, 49, 69); slate = RGBColor(82, 105, 122)
blue = RGBColor(47, 124, 190); orange = RGBColor(224, 137, 55)
teal = RGBColor(28, 157, 144); green = RGBColor(103, 174, 98)
bg = RGBColor(248, 250, 252); pale_blue = RGBColor(232, 243, 251)
pale_orange = RGBColor(255, 244, 229); pale_green = RGBColor(235, 247, 240)

prs = Presentation(); prs.slide_width = Inches(13.333); prs.slide_height = Inches(7.5)
slide = prs.slides.add_slide(prs.slide_layouts[6]); slide.background.fill.solid(); slide.background.fill.fore_color.rgb = RGBColor(255,255,255)

def box(x,y,w,h,fill,line,text,fs=16,bold=False,color=navy,radius=True):
    sh = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.fill.solid(); sh.fill.fore_color.rgb = fill; sh.line.color.rgb = line; sh.line.width = Pt(1.5)
    tf=sh.text_frame; tf.clear(); tf.word_wrap=True; tf.margin_left=Inches(.08); tf.margin_right=Inches(.08)
    tf.vertical_anchor=MSO_ANCHOR.MIDDLE; p=tf.paragraphs[0]; p.alignment=PP_ALIGN.CENTER
    r=p.add_run(); r.text=text; r.font.name='Aptos'; r.font.size=Pt(fs); r.font.bold=bold; r.font.color.rgb=color
    return sh
def txt(x,y,w,h,text,fs=14,color=navy,bold=False,align=PP_ALIGN.CENTER):
    sh=slide.shapes.add_textbox(Inches(x),Inches(y),Inches(w),Inches(h)); tf=sh.text_frame; tf.clear(); tf.word_wrap=True
    tf.vertical_anchor=MSO_ANCHOR.MIDDLE; p=tf.paragraphs[0]; p.alignment=align; r=p.add_run(); r.text=text; r.font.name='Aptos'; r.font.size=Pt(fs); r.font.bold=bold; r.font.color.rgb=color
    return sh
def arrow(x1,y1,x2,y2,color=slate,dash=False):
    c=slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2)); c.line.color.rgb=color; c.line.width=Pt(2.2)
    c.line.end_arrowhead=True
    if dash: c.line.dash_style = 1
    return c

# title and three bands
txt(.35,.18,12.6,.42,'PGTM: Privileged-Gap Token Weighting',22,navy,True)
txt(.35,.60,12.6,.28,'Same on-policy completion → paired teacher views → context-sensitive token-level supervision.',10,slate)
for x,w,c in [(0.35,3.25,bg),(3.85,4.05,pale_orange),(8.15,4.83,pale_green)]:
    sh=slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(1.05), Inches(w), Inches(5.35)); sh.fill.solid(); sh.fill.fore_color.rgb=c; sh.line.fill.background()
txt(.52,1.18,2.9,.30,'A  ON-POLICY ROLLOUT',12,navy,True)
txt(4.02,1.18,3.7,.30,'B  PAIRED TEACHER GAP',12,navy,True)
txt(8.32,1.18,4.4,.30,'C  SELECTIVE DISTILLATION',12,navy,True)

box(.72,1.75,2.48,.72,RGBColor(255,255,255),RGBColor(190,202,211),'Problem  x',18,True)
box(.72,3.12,2.48,1.06,pale_blue,RGBColor(120,181,227),'Student rollout\nŷ₁:T',17,True)
arrow(1.96,2.48,1.96,3.10,blue)

box(4.33,1.72,3.1,.95,pale_orange,RGBColor(240,158,87),'Privileged teacher  qᶜₜ\n(question + reference)',15,True)
box(4.33,3.23,3.1,.95,RGBColor(255,255,255),RGBColor(190,202,211),'Blind teacher  q⁰ₜ\n(question only)',15,True)
box(4.40,4.94,2.96,1.02,RGBColor(255,248,235),RGBColor(224,154,35),'PRIVILEGED GAP\ngₜ = | log qᶜₜ(ŷₜ) − log q⁰ₜ(ŷₜ) |',12,True)
arrow(3.20,3.58,4.30,2.18,slate)
arrow(3.20,3.58,4.30,3.70,slate)
arrow(5.88,2.69,5.88,4.91,orange)
arrow(5.88,4.20,5.88,4.91,orange)
txt(3.32,2.42,.85,.35,'same\ntokens',10,slate,False)

box(8.65,1.82,3.82,1.02,pale_green,green,'Token weight   wₜ = 1 − e^(−gₜ/τ)',16,True)
box(8.65,3.42,3.82,1.05,RGBColor(255,255,255),RGBColor(112,191,182),'Weighted JSD\nΣₜ wₜ · JSDₜ(student, privileged teacher)',14,True)
box(8.65,5.12,3.82,.76,RGBColor(244,250,233),RGBColor(150,196,91),'Stability control\nDense anchor + smooth decay',13,True)
arrow(7.45,5.44,8.62,2.33,teal); arrow(10.56,2.86,10.56,3.40,teal); arrow(10.56,4.48,10.56,5.10,teal)
txt(7.42,3.65,1.05,.42,'gap →\nweight',10,teal,True)

# Bottom explanatory ribbon
sh=slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(.72), Inches(6.63), Inches(11.74), Inches(.45)); sh.fill.solid(); sh.fill.fore_color.rgb=RGBColor(241,246,249); sh.line.color.rgb=RGBColor(210,222,229)
txt(.90,6.67,11.4,.28,'Student never sees privileged context at train/test time. PGTM changes supervision strength, not the privileged teacher direction.',11,slate)

prs.save(OUT/'pgtm_method_overview_editable.pptx')
print(OUT/'pgtm_method_overview_editable.pptx')
