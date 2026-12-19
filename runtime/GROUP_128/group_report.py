"""Aggregate-only review for the independent local B-128 recovery. No I/O on import."""
import csv,io,json,math,zipfile
import aggregate as agg
import engine_full as eng
from vault import need,encode
import group_point as pw
from full_flow import SOURCES,FEATURE,SEVEN,QC,band

FIXED=dict(version=pw.PROTOCOL,status="LOCAL_B128_RECOVERED_COMPLETE",local_checks="PASS_ACCEPTED_RESULTS",
           cross_machine_equivalence_claimed=False,definition="A4_BDR_B_uncalibrated_P_frail",
           scope="FIVE_FULL_REPRESENTATIVE_FORMS_ALL58",width=128,device="RTX5070_DEFAULT",
           model="TabPFN-2.0.9",torch="2.7.1+cu128",backgrounds=2,paths_per_person=4,
           packed_failures="DISCARDED_AND_RECOMPUTED",rejected_packed_used=False,
           input_screen="X_TRAIN_PROJECTION_END_AND_PROBE_MODAL_STABLE_V1",
           solver="CHECKED_KV_OR_ORIGINAL",precision_policy="PRESCREEN_OR_FAILED_SUBJECT_ALL_PATHS_FIXED128",pointwise_rechecks="PASS",
           packed_tolerance=1.e-4,additivity_strictly_below=1.e-8)
NOTE="""G18　新机独立全量结果　固定 128 行逐人复核
从 SUMMARY.json 中 first_screened_block 所示块开始，仅对尚未开始的块增加输入预检。
在固定的终点与中间探针批次中，逐成员比较进入特征线性投影的全部训练输入。仅当两次所在类型一致且为稳定类型中出现最多的一类时，才进入原合批检查。
稳定类型同数时按冻结名单的首次出现顺序选择。其余人直接逐人精算。若没有稳定类型，则该块全部逐人精算。
预检只用输入，不用预测、贡献或结局。它不能保证所有混合状态的编码都相同，仍执行原合批和逐人复核。分组改变可能引起微小数值差异。
prescreen_fixed_band 是预检直接进入精算的人数区间，fixed_people_band 还包括后续合批超差的全部人员。
在部分计算中，只有训练编码逐字节相同才复用训练注意力的键和值。加速器与原模型做逐项抽查，保留所有原生及短批检查。
调用按原方案的逻辑批次统计，额外对照耗时计入短批推理秒数。加密断点记录加速引擎，统计包不含输入标记。
计算范围为五库留出测试集和中国外部集的冻结代表问卷，分库汇总。
解释 A4/BDR 的 B 口径，即固定在第一个位置、其余位置用训练背景填充的 128 行上下文下未经校准的衰弱类别概率。
每人 58 列、两个训练背景、四条置换路径。全量在新机独立计算，不与旧机混合，不计入先前测速结果。
本次计算中出现合批近似检查未通过，保留此前已通过检查的完整块。发生超差的合批结果整批丢弃。
超差者的全部路径用同一个固定 128 行、每次单个目标的点函数重算。其余人在新组合中重新核验。
不按结局、方向或贡献大小选择计算方法，不剔除超差者。固定法仍执行独立中间状态复测和四次端点复测。
通过仅指最终纳入结果。已拒绝的合批计算不标作通过。重复与中间状态阈值为 0.0001，加和误差严格小于 1e-8。
G18_FULL_58.csv 按库报告 58 项贡献，G18_CURRENT_7.csv 提取同一解释中的当次七项。均值以百分点计，份额为比例。
排名按披露的四位小数平均绝对贡献降序，并列同名次。原始观测和模型输入可用性分列。
G18_QC.csv 的误差仅针对最终采纳的计算，按概率计。背景稳定性基于两套七项绝对贡献排名。
SUMMARY.json 单列固定法复核人数区间、原合批预算和实际调用量。推理秒数与调用量包括因核验不通过而舍弃的计算，
不含输入核验、原生预测、停机与等待。跨机字段仅描述原 32 人分箱，INCONCLUSIVE 表示一致性未确认。
没有重新训练权重或进行结局评估。逐人记录与断点仅保存在本机加密工作区。未经另行授权不得外发。
"""

BANDS=frozenset(band(n) for n in range(0,81800,100))|{"1-9","10-99"}
def numeric(v,lo,hi):
    return type(v) in (float,int) and math.isfinite(v) and lo<=v<=hi

def validate(d):
    need(type(d) is dict and set(d)=={"summary","features","seven","qc"},"EXPORT_KEYS")
    h=d["summary"]
    need(set(h)==set(FIXED)|{"native_32_vs_old","people_band","block_count","calls","short_inference_seconds",
                                   "fixed_people_band","original_packed_calls","first_screened_block","prescreen_fixed_band"}
         and encode({k:h[k] for k in FIXED})==encode(FIXED)
         and h["prescreen_fixed_band"] in BANDS and type(h["first_screened_block"]) is int
         and type(h["block_count"]) is int and 21<=h["first_screened_block"]<=h["block_count"]
         and h["native_32_vs_old"] in ("MATCH","INCONCLUSIVE") and h["people_band"] in BANDS
         and type(h["block_count"]) is int and 10<=h["block_count"]<5200 and type(h["calls"]) is int
         and h["fixed_people_band"] in BANDS-{"0"} and type(h["original_packed_calls"]) is int
         and h["block_count"]<h["original_packed_calls"]<h["calls"]<=h["block_count"]*pw.LIMIT
         and numeric(h["short_inference_seconds"],0,1.e9),"SUMMARY_SCHEMA")
    for name,n,fields in (("features",290,FEATURE),("seven",35,SEVEN),("qc",5,QC)):
        need(type(d[name]) is list and len(d[name])==n and
             all(type(r) is dict and set(r)==set(fields) for r in d[name]),"TABLE_FIELDS")
    for i,s in enumerate(SOURCES):
        rows=d["features"][58*i:58*(i+1)]
        seven=d["seven"][7*i:7*(i+1)]
        c=d["qc"][i]
        n=c["people_band"]
        need(n in BANDS-{"0","1-9"} and c["source"]==s and c["local_checks"]=="PASS" and
             numeric(c["max_abs_gap"],0,.02) and numeric(c["mean_abs_gap"],0,min(.005,c["max_abs_gap"])) and
             (c["pearson_r"] is None and c["max_abs_gap"]==0 or numeric(c["pearson_r"],.95,1)) and
             all(numeric(c[k],0,eng.m.TOL) for k in ("max_repeat","max_pack_error")) and
             numeric(c["max_additivity"],0,eng.m.ADD) and c["max_additivity"]<eng.m.ADD,"QC_SCHEMA")
        need((c["donor_rank"]=="undefined_ties" and c["spearman_seven"] is c["top_rank_set_agrees"] is None)
             or (c["donor_rank"]=="estimated" and numeric(c["spearman_seven"],-1,1) and
                 type(c["top_rank_set_agrees"]) is int and c["top_rank_set_agrees"] in (0,1)),"RANK_SCHEMA")
        for f,r in zip(agg.NAMES,rows):
            need((r["source"],r["feature"],r["feature_group"],r["questionnaire"],r["mode"],r["stratum"],
                  r["level"],r["people_band"],r["feature_scope"])==
                 (s,f,agg._group(f),agg.FORMS[s],"full","all","all",n,"ALL58"),"FEATURE_SCHEMA")
            status=r["observation_status"]
            ob=r["observed_band"]
            need(r["input_available_band"] in BANDS and
                 ((status=="not_observed_on_full_form" and ob=="0") or
                  (status=="original_observation_unknown" and ob=="") or
                  (status=="observed_input" and ob in BANDS-{"0"})),"COVERAGE_SCHEMA")
            for k,lo,hi in (("mean_absolute_SHAP_pp",0,100),("mean_signed_SHAP_pp",-100,100),("share_all",0,1),
                            ("share_current_seven",0,1)):
                if k=="share_current_seven" and f not in agg.SEVEN:
                    need(r[k]=="","SEVEN_ONLY")
                else:need(numeric(r[k],lo,hi) and r[k]==round(r[k],4),"NUMERIC_SCHEMA")
            need(abs(r["mean_signed_SHAP_pp"])<=r["mean_absolute_SHAP_pp"],"SHAP_UNITS")
        copy=[dict(r) for r in rows]
        agg._rank(copy,"share_all","rank_all")
        subset=[dict(r) for r in copy if r["feature"] in agg.SEVEN]
        agg._rank(subset,"share_current_seven","rank_seven")
        need(encode(copy)==encode(rows) and encode(subset)==encode(seven),"RANK_MISMATCH")
    encode(d)

def contents(d):
    validate(d)
    files={"SUMMARY.json":json.dumps(d["summary"],sort_keys=True,indent=2,allow_nan=False).encode(),
           "README_CN.txt":NOTE.encode("utf-8-sig")}
    for name,field,columns in (("G18_FULL_58.csv","features",FEATURE),
                               ("G18_CURRENT_7.csv","seven",SEVEN),("G18_QC.csv","qc",QC)):
        buf=io.StringIO(newline="")
        w=csv.DictWriter(buf,fieldnames=columns)
        w.writeheader()
        w.writerows(d[field])
        files[name]=buf.getvalue().encode("utf-8-sig")
    return files

def export_bytes(d):
    buf=io.BytesIO()
    files=contents(d)
    with zipfile.ZipFile(buf,"w") as z:
        for name,content in files.items():
            z.writestr(zipfile.ZipInfo(name),content,compress_type=zipfile.ZIP_DEFLATED)
    data=buf.getvalue()
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        need(z.testzip() is None and len(z.namelist())==5 and
             {k:z.read(k) for k in z.namelist()}==files,"ARCHIVE_CONTENTS")
    return data
