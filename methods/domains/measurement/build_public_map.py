"""Crosswalk stored metadata with the measurement implementation. No participant reads."""
import csv,hashlib,json,sys
from collections import defaultdict
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent.parent
OLD=ROOT/"lqr_fi_v3"
MAP=OLD/"outputs"
sys.path.insert(0,str(OLD/"src"))
from bindings import itemmap
GROUP={
 "ADL":("dress bath eat bed toilet",4),"IADL":("money medicine groceries cooking",4),
 "Mobility":("walk stairs stoop lift coin reach",5),"Emotional symptoms/sleep":("depressed lonely sleep",3),
 "Memory/orientation":("immediate delayed date",3)}
W={"HRS":"W13/2016","ELSA":"W6/2012–13","MHAS":"W3/2012","SHARE":"W6/2015","CHARLS":"W3/2015"}
HRS_COG_URL="https://hrsdata.isr.umich.edu/sites/default/files/documentation/data-descriptions/COGIMP9216_dd_0.pdf"
HRS_COG={"immediate":"PD182M1–PD182M10","delayed":"PD183M1–PD183M10","date":"PD151–PD154"}
def get(name):return list(csv.DictReader((MAP/name).read_text(encoding="utf-8-sig").splitlines()))
def one(rows,**kw):
    hits=[r for r in rows if all(r[k]==v for k,v in kw.items())]
    if len(hits)!=1:raise ValueError(kw)
    return hits[0]

def scoring(db,item,domain):
    if domain in ("ADL","IADL","Mobility"):
        return ("0→0; 1 or 2→1; all other codes including 7 not scored" if db=="HRS" else
                "0→0; 1→1; other/unknown codes not scored")
    if item in ("immediate","delayed"):
        return "1−observed recall/"+("8" if db=="MHAS" else "10")+"; score must be in the valid range; apply available direct-observation flag(s)"
    if item=="date":
        n=3 if db=="MHAS" else 4
        return f"1−sum(all {n} observed correct binary responses)/{n}; any missing component→missing date item; apply available direct-observation flags"
    if db=="CHARLS":return "frequency categories 1,2→0; 3,4→1; otherwise missing"
    if db=="SHARE" and item=="lonely":return "original mh037_: 1→1; 2 and 3→0; otherwise missing"
    return "retain harmonized score in [0,1]; otherwise missing"

def limitations(db,item,domain):
    text="No target imputation. Invalid/unknown is not zero."
    if domain=="Mobility":text+=" Walking/stair distance or task wording is source-specific; same direction does not imply identical performance tests."
    if domain=="IADL":text+=" Score observed health-related difficulty. A missing/inapplicable item precludes the 4/4 domain score."
    if domain=="Emotional symptoms/sleep":text+=" Emotional-response constructs may be related to retained input items; remove direct item and derivative dependencies."
    if db=="HRS" and item=="date":text+=" HRS 1998+ date orientation: administered to self-respondents aged 65+ or respondents without a prior interview. Nonadministration in younger reinterviews is structural; scorer imposes no blanket age cut and never substitutes two recall tests."
    if db=="MHAS" and domain=="Memory/orientation":text+=" 8-word recall and 3-component orientation differ from the 10-word/4-component implementations. Harmonisation is deficit scaling, not identical measurement."
    if db!="MHAS" and item=="date":text+=" Requires day, month, year and weekday at this wave."
    if domain=="Memory/orientation":text+=" Frozen code applies available r<w>f<item> and r<w>f<item>_l provenance flags when native product supplies them; only flag 0 retained."
    return text

dep=get("endpoint_dependency_graph.csv");pub=get("publisher_raw_lineage.csv");cross=get("published_FI30_crosswalk.csv")
psych={(r["source"],r["FI_component"]):r for r in get("psychological_item_agreement.csv")}
by=defaultdict(list)
for r in pub:by[r["source"],r["deficit"]].append(r)
rows=[]
for db,w in W.items():
    frozen=itemmap(db)
    for dom,(it,n) in GROUP.items():
        items=it.split()
        for item in items:
            a=one(dep,cohort=db,item=item);lineage=by[db,item];paper=one(cross,source=db,deficit=item)
            if set(a["source_fields"].split(";"))!={r["derived_field"] for r in lineage}:raise ValueError((db,item,"source mismatch"))
            if set(a["source_fields"].split(";"))!={f"{f}:{c}" for f,c in frozen[item]}:raise ValueError((db,item,"frozen binding mismatch"))
            candidates=sorted({k for r in lineage for k in r["verified_candidates"].split(";") if k})
            p=psych.get((db,item),{})
            rows.append(dict(source=db,current_wave=w,domain=dom,domain_min_known=f"{n}/{len(items)}",
                FI_component=item,scorer_fields=a["source_fields"],native_metadata_description=a["native_description"],
                published_code_labels=a["native_codes"],observed_deficit_scoring=scoring(db,item,dom),limitations=limitations(db,item,dom),
                possible_native_dependencies=";".join(candidates),
                cross_checked_native_item=(p["provider_file"]+":"+p["native_item"] if p else ""),
                cross_checked_native_response_to_deficit=p.get("code_to_deficit",""),
                additional_publisher_native_task=(HRS_COG[item] if db=="HRS" and item in HRS_COG else ""),
                additional_publisher_reference=(HRS_COG_URL+"#page=6" if db=="HRS" and item in HRS_COG else ""),
                native_dependency_evidence="; ".join(sorted({r["scope"] for r in lineage})) if candidates else "Not independently established from this published source-block table; use the verified scorer field, not a guessed raw item.",
                publisher_doc_and_pages="; ".join(sorted({f"{r['publisher_document']} description={r['description_page']} source={r['source_section_page']}" for r in lineage})),
                Seligman_S3_reference_wave=paper["S3_survey"],S3_row=paper["S3_row"],S3_rule=paper["scoring"],
                final_role_coverage="Not measured by this metadata-only file; see subsequent local domain_coverage.csv",
                scorer="lqr_fi_v3/src/bindings.py:itemmap; cohort_data.py:build; measurement.py:score; runtime must reproduce frozen FI for every role"))
assert len(rows)==105
with (HERE/"five_domain_item_map.csv").open("w",newline="",encoding="utf-8-sig") as f:
    o=csv.DictWriter(f,fieldnames=rows[0]);o.writeheader();o.writerows(rows)
files=[MAP/f for f in ["endpoint_dependency_graph.csv","publisher_raw_lineage.csv","published_FI30_crosswalk.csv","psychological_item_agreement.csv"]]+[OLD/"src"/f for f in ["bindings.py","cohort_data.py","measurement.py","overlap_check.py"]]
hashes={f.relative_to(ROOT).as_posix():hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
(HERE/"metadata_hashes.json").write_text(json.dumps(hashes,indent=2),encoding="utf-8")
print("Verified 105 source × item bindings ("+str(sum(not r["possible_native_dependencies"] for r in rows))+" without independently listed native candidate). No participant-level coverage computed.")
