"""Tile the five new and one original 300 dpi previews. Do not resample the plots."""
from canvas_v9 import *
from PIL import ImageFont, ImageDraw
SHEET='Theme_Comparison_Contact_Sheet.png'
def sheet(previews,legends):
    names=['Nordic steel & imperial indigo','Platinum grey, indigo & steel',
           'Indigo slate & burnished amber','Oxford steel & mulberry plum',
           'Slate teal & terracotta rose','Original slate & Prussian navy']
    numbers=['01','02','03','04','05','v9.0']
    assert len(previews)==len(legends)==6
    with Image.open(io.BytesIO(previews[0])) as pic:w,h=pic.size
    space,head,side,top,vg=60,135,60,58,95
    size=(3*w+2*space+2*side,2*(h+head)+vg+2*top)
    im=Image.new('RGB',size,WHITE)
    draw=ImageDraw.Draw(im)
    title=ImageFont.truetype('C:/Windows/Fonts/timesbd.ttf',76)
    num=ImageFont.truetype('C:/Windows/Fonts/timesbd.ttf',68)
    need(all(x.getname()[0]=='Times New Roman' for x in [title,num]),'Overview typeface')
    cells=[];boxes=[]
    for idx,b in enumerate(previews):
        i,j=divmod(idx,3)
        xx=side+j*(space+w); yy=top+i*(h+head+vg)
        x=xx+34; y=yy+53
        rail,blue,highlight=legends[idx]
        parts=[]
        for start,txt,font,ink in ((x,numbers[idx],num,highlight),(x+177,names[idx],title,INK)):
            bounds=draw.textbbox((start,y),txt,font=font,anchor='lm')
            parts.append(bounds)
            draw.text((start,y),txt,font=font,anchor='lm',fill=ink)
        for q,col in enumerate([rail,blue,highlight]):
            x0=xx+w-358+q*112
            box=(x0,y-24,x0+97,y+24)
            parts.append(box)
            draw.rectangle(box,fill=col)
        panel=(xx,yy+head,xx+w,yy+head+h)
        with Image.open(io.BytesIO(b)) as frame:
            need(frame.size==(w,h) and max(abs(np.asarray(frame.info['dpi'])-300))<.1,'Preview dimensions')
            rgbframe=frame.convert('RGB')
            im.paste(rgbframe,panel[:2])
            pix=sha(rgbframe.tobytes())
        for bb in parts+[panel]:
            need(xx<=bb[0]<bb[2]<=xx+w and yy<=bb[1]<bb[3]<=panel[3],'Header or chart outside tile')
            boxes.append(Bbox.from_extents(*bb))
        cells.append(dict(row=i+1,column=j+1,tag=numbers[idx],title=names[idx],source_sha256=sha(b),
            plot_bbox_px=panel,plot_pixel_sha256=pix,swatches=legends[idx]))
    need(not any(a.overlaps(b) for a,b in itertools.combinations(boxes,2)),'Contact sheet overlap')
    buf=io.BytesIO()
    im.save(buf,format='PNG',dpi=(300,300))
    im.close()
    raw=buf.getvalue()
    with Image.open(io.BytesIO(raw)) as check:
        need(check.size==size and max(abs(np.asarray(check.info['dpi'])-300))<.1,'Overview geometry')
        for cell in cells:
            need(sha(check.crop(cell['plot_bbox_px']).tobytes())==cell['plot_pixel_sha256'],'Pixel-perfect preview transfer')
    return raw,dict(file=SHEET,rows=2,columns=3,dpi=300,pixels=size,font='Times New Roman',
           no_resampling=True,exact_preview_matches=6,overlap_pairs=0,outside=0,cells=cells)
