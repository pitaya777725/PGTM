from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.dml.color import RGBColor
from pathlib import Path

OUT = Path(r'D:\PGTM\PGTM_cloud_backup_20260909_light\paper_latest\paper\figures\pgtm_method_framework_editable.pptx')
prs = Presentation()
prs.slide_width = Inches(13.33)
prs.slide_height = Inches(6.25)
slide = prs.slides.add_slide(prs.slide_layouts[6])

C = {
    'ink': RGBColor(38,50,56), 'muted': RGBColor(96,125,139), 'blue': RGBColor(0,114,178),
    'gold': RGBColor(230,159,0), 'green': RGBColor(0,158,115), 'orange': RGBColor(244,162,97),
    'panel': RGBColor(247,248,250), 'panel2': RGBColor(255,247,237), 'panel3': RGBColor(238,247,242),
    'white': RGBColor(255,255,255), 'student': RGBColor(227,242,253), 'mint': RGBColor(232,245,233),
    'teal': RGBColor(128,203,196), 'lime': RGBColor(156,204,101), 'formula': RGBColor(255,243,224),
}

def rect(x,y,w,h,fill,line=None,radius=True):
    shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shape.fill.solid(); shape.fill.fore_color.rgb = fill
    shape.line.color.rgb = line or fill
    shape.line.width = Pt(1.5)
    return shape

def text(x,y,w,h,s,size=18,bold=False,color=None,align=PP_ALIGN.CENTER,italic=False):
    tb=slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf=tb.text_frame; tf.clear(); tf.word_wrap=True; tf.vertical_anchor=MSO_ANCHOR.MIDDLE
    p=tf.paragraphs[0]; p.alignment=align
    r=p.add_run(); r.text=s; r.font.name='Times New Roman'; r.font.size=Pt(size); r.font.bold=bold; r.font.italic=italic; r.font.color.rgb=color or C['ink']
    return tb

def arrow(x1,y1,x2,y2,color,width=2.2,dash=None):
    ln=slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    ln.line.color.rgb=color; ln.line.width=Pt(width)
    if dash: ln.line.dash_style=dash
    return ln

# panels
rect(0.45,0.95,3.55,4.85,C['panel'],C['panel'],False)
rect(4.80,0.95,3.45,4.85,C['panel2'],C['panel2'],False)
rect(9.15,0.95,3.75,4.85,C['panel3'],C['panel3'],False)
text(0.55,0.30,3.35,0.42,'(A) On-policy trajectory',20,True)
text(4.90,0.30,3.25,0.42,'(B) Privileged gap',20,True)
text(9.25,0.30,3.55,0.42,'(C) Selective distillation',20,True)

# boxes
rect(0.67,1.55,3.08,0.95,C['white'],RGBColor(207,216,220)); text(0.72,1.70,2.98,0.55,'Problem x',20)
rect(0.67,3.02,3.08,0.95,C['student'],RGBColor(144,202,249)); text(0.72,3.12,2.98,0.73,'Student rollout\nŷ₁:T',18)
rect(5.12,1.48,3.00,0.95,RGBColor(255,232,204),C['orange']); text(5.18,1.58,2.88,0.73,'Privileged teacher\nqᶜₜ',17)
rect(5.12,2.98,3.00,0.95,C['white'],RGBColor(207,216,220)); text(5.18,3.08,2.88,0.73,'Blind teacher\nq⁰ₜ',17)
rect(5.18,4.45,2.88,0.82,C['formula'],C['gold']); text(5.23,4.52,2.78,0.65,'gₜ = | log qᶜₜ(yₜ)\n− log q⁰ₜ(yₜ) |',14)
rect(9.52,1.98,3.02,0.95,C['mint'],RGBColor(102,187,106)); text(9.58,2.08,2.90,0.73,'Gap-to-weight\nwₜ = 1 − e⁻ᵍᵗ⧸ᵗᵃᵘ',15)
rect(9.52,3.45,3.02,1.02,C['white'],C['teal']); text(9.58,3.56,2.90,0.80,'Weighted JSD\nΣₜ wₜ JSDₜ',16)
rect(9.52,4.92,3.02,0.67,RGBColor(241,248,233),C['lime']); text(9.58,4.99,2.90,0.50,'Dense anchor / schedule',14)

# arrows
arrow(2.21,2.52,2.21,3.00,C['blue'])
arrow(3.75,3.30,5.10,1.98,C['muted'])
arrow(3.75,3.43,5.10,3.40,C['muted'])
arrow(6.62,2.45,6.62,4.42,C['gold'])
arrow(6.62,3.95,6.62,4.42,C['gold'])
arrow(8.10,4.84,9.50,2.37,C['green'])
# dashed long path
ln=arrow(3.75,3.43,9.50,3.95,C['muted'],2.0)
ln.line.dash_style=2
arrow(11.03,2.95,11.03,3.42,C['green'])
arrow(11.03,4.49,11.03,4.90,C['green'])

# connector labels on white callouts
text(3.74,1.95,1.22,0.30,'same tokens',10,color=C['muted'],italic=True)
text(8.12,2.82,1.50,0.34,'soft token weights',10,color=C['green'],italic=True)
text(2.55,5.88,8.20,0.28,'PGTM reweights OPSD within each generated solution; no sample-bucket switching.',11,color=C['muted'])

prs.save(OUT)
print(OUT)
