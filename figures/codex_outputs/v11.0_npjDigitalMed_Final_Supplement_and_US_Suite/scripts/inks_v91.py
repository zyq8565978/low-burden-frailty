"""Read semantic slots from the signed local brief. Change only visible paints."""
from canvas_v9 import *
from collections import Counter

ORDER=WB/'Codex_工程书_v9.1_Figure1五套全篇协调顶刊配色画廊版.md'
ORDER_SHA91='4450ed3ba61b6da9b1ad1cd96664323b5afbfdd7850d65c0c4cb93b6bd4c72fb'
def themes():
    need(digest(ORDER)==ORDER_SHA91,'v9.1 design brief')
    brief=ORDER.read_text('utf-8-sig')
    names=re.findall(r'Theme_\d_[A-Za-z_]+',next(x for x in brief.splitlines() if x.startswith('| 语义槽位')))
    need(len(names)==5 and all(s.startswith(f'Theme_{i}_') for i,s in enumerate(names,1)),'Theme list')
    tables={n:{} for n in names}
    for line in brief.splitlines():
        if not line.startswith('| ' + chr(96)):continue
        head,*columns=line.strip('|').split('|')
        key=head.split(chr(96))[1]
        for name,column in zip(names,columns,strict=True):
            codes=re.findall(r'#[A-F0-9]{6}',column)
            t=tables[name]
            if key=='TEXT_INK / MUTED_INK':
                t['TEXT_INK'],t['MUTED_INK']=codes
            elif key=='PRIMARY_TINT':
                need(len(codes)==3,'Three matrix tones')
                t[key]=codes
            else:t[key]=codes[0]
    for i,(name,p) in enumerate(tables.items(),1):
        need(len(p)==12 and p['PRIMARY_TINT'][-1]==p['PRIMARY_INK'],'Semantic slots')
        struct,accent=p['PRIMARY_INK'],p['ACCENT_INK']
        if i==2:
            # The specific two-ink clause below the table governs Theme 2.
            struct,accent=accent,struct
            need((struct,accent)==('#336B9B','#5E3C88'),'Steel and indigo')
        yield name,p,struct,accent

def paint(c,name,p,base,accent):
    fills={WHITE:WHITE,INK:p['TEXT_INK'],SLATE:p['MUTED_INK'],LINE:p['RAIL_EDGE'],
        BORDER:p['BAND_EDGE'],NAVY:base,RUST:accent,FAINT:p['PRIMARY_TINT'][0],MED:p['PRIMARY_TINT'][1],
        BAND:p['BAND_FILL'],NAV:p['RAIL_FILL'],NAVEDGE:p['RAIL_EDGE'],CARD:p['HEADER_EDGE'],HEAD:p['HEADER_FILL']}
    need(set(fills)==ALLOWED and base!=accent,'All original inks mapped')
    twocolour=name.startswith('Theme_2_')
    totals={'label_184','label_187','additive_total'}
    counts=Counter()
    def replace(tag,src):
        orig=rgb(src)
        colour=fills[orig]
        if orig==NAVY:
            if tag=='crown_2_2':colour=p['CROWN_BAR']
            elif tag.startswith('prompt_'):colour=p['PRIMARY_TINT'][2]
            elif twocolour and tag in totals:colour=accent
        counts[colour]+=1
        return colour
    def modify(a,tag,key):
        get=getattr(a,'get_'+key)
        src=get()
        if key!='color' and src[3]==0:return
        new=replace(tag,src)
        getattr(a,'set_'+key)(new)
        need(rgb(get())==new,tag+' paint')
    for tag,obj in c.roles.items():
        if isinstance(obj,Line2D):modify(obj,tag,'color')
        else:
            modify(obj,tag,'facecolor')
            modify(obj,tag,'edgecolor')
    labels={obj.get_gid():obj for obj in c.labels}
    for tag,obj in labels.items():
        modify(obj,tag,'color')
        need(obj.get_fontproperties().get_name()=='Times New Roman','TNR')
    allowed={WHITE}
    for value in p.values():
        allowed.update(value if isinstance(value,list) else [value])
    need(set(counts)==allowed,'Ink set '+str(allowed^set(counts)))
    def face(k):return rgb(c.roles[k].get_facecolor())
    def edge(k):return rgb(c.roles[k].get_edgecolor())
    def line(k):return rgb(c.roles[k].get_color())
    def text(k):return rgb(labels[k].get_color())
    def group(prefix,n,get,expected):
        run=[get(k) for k in c.roles if k.startswith(prefix)]
        need(len(run)==n and set(run)=={expected},prefix+' colour mismatch')
    for pref,n,get,expected in [
        ('header_',8,face,p['HEADER_FILL']),('outline_',8,edge,p['HEADER_EDGE']),
        ('head_rule_',8,line,p['HEADER_EDGE']),('paper_',8,face,WHITE),('band_',3,edge,p['BAND_EDGE']),
        ('band_',3,face,p['BAND_FILL']),('navigation_',3,face,p['RAIL_FILL']),('navigation_',3,edge,p['RAIL_EDGE']),
        ('crown_',1,face,p['CROWN_BAR']),('shap_share_',7,face,base),('member_',5,edge,base),
        ('wave_',3,edge,base),('prompt_',29,edge,p['PRIMARY_TINT'][1])]:
        group(pref,n,get,expected)
    tones=Counter(face(tag) for tag in c.roles if tag.startswith('prompt_'))
    need([tones[a] for a in [WHITE,*p['PRIMARY_TINT']]]==[8,9,7,5],'Prompt fills')
    need(face('count_line_0')==text('label_25')==base and face('count_line_1')==accent,'Counters')
    need(all(text(key)==accent for key in ('label_20','label_21','label_27','label_118','label_119','unknown','label_210')),'External evaluation and endpoint')
    need(all(text(key)==(accent if twocolour else base) for key in totals),'Totals')
    need(all(edge(key)==accent for key in ['profile_2_3','profile_2_8','profile_3_3','profile_3_9','target_cell']),'Highlight frames')
    need(face('frail_state')==accent and face('target_cell')==WHITE,'Triage and query cell')
    need(line('budget_random')==line('art_213')==base and line('budget_guided')==line('art_212')==accent,'Curves')
    need(c.roles['budget_random'].is_dashed() and not c.roles['budget_guided'].is_dashed(),'Curve styles')
    return dict(brief_slots=p,structure=base,highlight=accent,rule='explicit Theme 2 division of roles' if twocolour else 'table',
        header_count=8,header_fill=p['HEADER_FILL'],rail_count=3,rail_fill=p['RAIL_FILL'],crown_count=1,crown=p['CROWN_BAR'],
        shap_bars=7,random_dashed=base,pilot_guided_solid=accent,query=accent,primary_target=accent,
        gain_labels=text('label_184'),prompt_fills=dict(tones),paints=dict(counts),unapproved_colours=0)
