import numpy as np, pandas as pd, json
from scipy import stats
import statsmodels.formula.api as smf
import statsmodels.api as sm
from statsmodels.stats.anova import anova_lm
from statsmodels.stats.outliers_influence import variance_inflation_factor
from sklearn.metrics import roc_auc_score

df = pd.read_csv("data/NutriGen_Teaching_Dataset_n1200.csv")
R = {}
def p(x): return float(x)

# ---------- Descriptives
num = ["Age_years","BMI","Waist_cm","Energy_kcal","Fat_Energy_pct","Fibre_g","Fasting_Glucose_mgdl","HbA1c_pct","Fasting_Insulin_uIUml","HOMA_IR","Triglycerides_mgdl","HDL_mgdl","LDL_mgdl","SBP_mmHg"]
desc = {}
for c in num:
    x = df[c].dropna()
    sw = stats.shapiro(x)
    desc[c] = dict(n=int(x.size), missing=int(df[c].isna().sum()), mean=x.mean(), sd=x.std(), median=x.median(),
                   q1=x.quantile(.25), q3=x.quantile(.75), min=x.min(), max=x.max(), skew=stats.skew(x, bias=False),
                   kurt=stats.kurtosis(x, bias=False), sw_W=sw.statistic, sw_p=sw.pvalue)
R["desc"] = desc
cats = ["Sex","Region","Physical_Activity","Smoking","Family_History_T2D","FTO_rs9939609","Fat_Intake_Group","BMI_Category_Asian","T2D","Obese_Asian"]
R["freq"] = {c: df[c].value_counts().to_dict() for c in cats}
# BMI histogram bins
h, e = np.histogram(df.BMI, bins=np.arange(16, 43, 1))
R["bmi_hist"] = [dict(lo=float(e[i]), n=int(h[i])) for i in range(len(h))]
h, e = np.histogram(df.Triglycerides_mgdl, bins=np.arange(40, 660, 20))
R["tg_hist"] = [dict(lo=float(e[i]), n=int(h[i])) for i in range(len(h))]

# ---------- HWE
n0, n1, n2 = [(df.Risk_Allele_Count==k).sum() for k in (0,1,2)]
N = n0+n1+n2; qA = (n1+2*n2)/(2*N); pT = 1-qA
exp = np.array([pT**2, 2*pT*qA, qA**2])*N
chi = ((np.array([n0,n1,n2])-exp)**2/exp).sum()
R["hwe"] = dict(TT=int(n0), TA=int(n1), AA=int(n2), qA=qA, exp=exp.tolist(), chi=chi, p=1-stats.chi2.cdf(chi,1))

# ---------- Chi-square genotype x T2D (3x2)
ct = pd.crosstab(df.FTO_rs9939609, df.T2D).loc[["TT","TA","AA"]]
c2, pv, dof, ex = stats.chi2_contingency(ct, correction=False)
R["chi3"] = dict(table=ct.to_dict(), chi=c2, p=pv, dof=dof, expected=ex.tolist(),
                 cramer=np.sqrt(c2/(ct.values.sum()*(min(ct.shape)-1))),
                 pct_yes=(ct["Yes"]/ct.sum(1)*100).to_dict())
# 2x2 carrier
ct2 = pd.crosstab(df.Dominant_Model, df.T2D).loc[["A carrier (TA+AA)","Non-carrier (TT)"],["Yes","No"]]
c2b, pb, _, exb = stats.chi2_contingency(ct2, correction=False)
a,b = ct2.iloc[0]; c,d = ct2.iloc[1]
OR = (a*d)/(b*c); seOR = np.sqrt(1/a+1/b+1/c+1/d)
r1, r0 = a/(a+b), c/(c+d); RR = r1/r0; seRR = np.sqrt(1/a-1/(a+b)+1/c-1/(c+d))
RD = r1-r0; seRD = np.sqrt(r1*(1-r1)/(a+b)+r0*(1-r0)/(c+d))
R["chi2x2"] = dict(a=int(a),b=int(b),c=int(c),d=int(d),chi=c2b,p=pb,expected=exb.tolist(),
    phi=np.sqrt(c2b/ct2.values.sum()),
    OR=OR, OR_lo=np.exp(np.log(OR)-1.96*seOR), OR_hi=np.exp(np.log(OR)+1.96*seOR),
    RR=RR, RR_lo=np.exp(np.log(RR)-1.96*seRR), RR_hi=np.exp(np.log(RR)+1.96*seRR),
    risk1=r1, risk0=r0, RD=RD, RD_lo=RD-1.96*seRD, RD_hi=RD+1.96*seRD, NNH=1/RD,
    fisher_p=stats.fisher_exact(ct2.values)[1])
# activity x T2D as second example
ct3 = pd.crosstab(df.Physical_Activity, df.T2D).loc[["Active","Moderately active","Sedentary"]]
c3, p3, d3, _ = stats.chi2_contingency(ct3, correction=False)
R["chi_pal"] = dict(table=ct3.to_dict(), chi=c3, p=p3, dof=d3, pct_yes=(ct3["Yes"]/ct3.sum(1)*100).to_dict())

# ---------- t-test BMI by carrier status
g1 = df.loc[df.Dominant_Model=="A carrier (TA+AA)","BMI"]; g0 = df.loc[df.Dominant_Model=="Non-carrier (TT)","BMI"]
st = stats.ttest_ind(g1, g0, equal_var=True); wt = stats.ttest_ind(g1, g0, equal_var=False)
mw = stats.mannwhitneyu(g1, g0, alternative="two-sided")
sp = np.sqrt(((g1.size-1)*g1.var()+(g0.size-1)*g0.var())/(g1.size+g0.size-2))
md = g1.mean()-g0.mean(); se = sp*np.sqrt(1/g1.size+1/g0.size)
dfree = g1.size+g0.size-2; tc = stats.t.ppf(.975, dfree)
lev = stats.levene(g1, g0, center="mean")
R["ttest"] = dict(n1=int(g1.size), n0=int(g0.size), m1=g1.mean(), m0=g0.mean(), sd1=g1.std(), sd0=g0.std(),
    med1=g1.median(), med0=g0.median(), se1=g1.std()/np.sqrt(g1.size), se0=g0.std()/np.sqrt(g0.size),
    t=st.statistic, df=dfree, p=st.pvalue, welch_t=wt.statistic, welch_p=wt.pvalue,
    welch_df=(g1.var()/g1.size+g0.var()/g0.size)**2/((g1.var()/g1.size)**2/(g1.size-1)+(g0.var()/g0.size)**2/(g0.size-1)),
    U=mw.statistic, U_p=mw.pvalue, rbc=1-2*mw.statistic/(g1.size*g0.size),
    md=md, se=se, ci_lo=md-tc*se, ci_hi=md+tc*se, d=md/sp,
    lev_F=lev.statistic, lev_p=lev.pvalue,
    sw1=stats.shapiro(g1).pvalue, sw0=stats.shapiro(g0).pvalue)
# Jamovi Shapiro on residuals pooled
res = np.concatenate([g1-g1.mean(), g0-g0.mean()]); R["ttest"]["sw_res_W"], R["ttest"]["sw_res_p"] = stats.shapiro(res)

# ---------- One-way ANOVA BMI by genotype
grp = [df.loc[df.FTO_rs9939609==g,"BMI"] for g in ["TT","TA","AA"]]
F = stats.f_oneway(*grp)
m = smf.ols("BMI ~ C(FTO_rs9939609)", df).fit(); a1 = anova_lm(m, typ=2)
ssb, ssw = a1.sum_sq.iloc[0], a1.sum_sq.iloc[1]; sst = ssb+ssw; msw = a1.sum_sq.iloc[1]/a1.df.iloc[1]
lev3 = stats.levene(*grp, center="mean")
# Welch ANOVA
k=3; ns=np.array([x.size for x in grp]); ms=np.array([x.mean() for x in grp]); vs=np.array([x.var() for x in grp])
w=ns/vs; mw_=(w*ms).sum()/w.sum(); A=(w*(ms-mw_)**2).sum()/(k-1); tmp=((1-w/w.sum())**2/(ns-1)).sum()
Bw=1+2*(k-2)/(k**2-1)*tmp; Fw=A/Bw; df2w=(k**2-1)/(3*tmp)
from statsmodels.stats.multicomp import pairwise_tukeyhsd
tk = pairwise_tukeyhsd(df.BMI, df.FTO_rs9939609)
tkt = pd.DataFrame(tk.summary().data[1:], columns=tk.summary().data[0])
R["anova1"] = dict(n=ns.tolist(), means=ms.tolist(), sds=[x.std() for x in grp], F=F.statistic, p=F.pvalue,
    df1=int(a1.df.iloc[0]), df2=int(a1.df.iloc[1]), ssb=ssb, ssw=ssw, msb=ssb/2, msw=msw,
    eta2=ssb/sst, omega2=(ssb-2*msw)/(sst+msw), lev_F=lev3.statistic, lev_p=lev3.pvalue,
    welch_F=Fw, welch_df2=df2w, welch_p=1-stats.f.cdf(Fw,2,df2w),
    kw=stats.kruskal(*grp).statistic, kw_p=stats.kruskal(*grp).pvalue,
    tukey=tkt.astype(str).values.tolist(),
    ci=[(x.mean()-1.96*x.std()/np.sqrt(x.size), x.mean()+1.96*x.std()/np.sqrt(x.size)) for x in grp])
# Tukey p values precise
from statsmodels.stats.libqsturng import psturng
tuk=[]
for i,j in [(0,1),(0,2),(1,2)]:
    dif=ms[j]-ms[i]; se_=np.sqrt(msw/2*(1/ns[i]+1/ns[j])); q_=abs(dif)/se_
    tuk.append(dict(a=["TT","TA","AA"][i], b=["TT","TA","AA"][j], diff=dif, se=se_*np.sqrt(2), t=dif/(se_*np.sqrt(2)), p=float(stats.studentized_range.sf(q_,3,a1.df.iloc[1])), d=dif/np.sqrt(msw)))
R["anova1"]["tukey2"]=tuk

# ---------- Two-way ANOVA BMI ~ genotype * fat group
df["FatG"] = pd.Categorical(df.Fat_Intake_Group, ["Low fat (<25%)","Moderate fat (25-32%)","High fat (>32%)"])
df["Geno"] = pd.Categorical(df.FTO_rs9939609, ["TT","TA","AA"])
m2 = smf.ols("BMI ~ C(Geno, Sum) * C(FatG, Sum)", df).fit()
a2 = anova_lm(m2, typ=3)
sse = a2.loc["Residual","sum_sq"]
rows=[]
for nm,lab in [("C(Geno, Sum)","Genotype"),("C(FatG, Sum)","Fat intake group"),("C(Geno, Sum):C(FatG, Sum)","Genotype × Fat intake"),("Residual","Residuals")]:
    r_=a2.loc[nm]; rows.append(dict(term=lab, ss=r_.sum_sq, df=int(r_.df), ms=r_.sum_sq/r_.df, F=None if lab=="Residuals" else r_.F, p=None if lab=="Residuals" else r_["PR(>F)"],
        peta2=None if lab=="Residuals" else r_.sum_sq/(r_.sum_sq+sse)))
sst2 = ((df.BMI-df.BMI.mean())**2).sum()
for r_ in rows:
    if r_["F"] is not None: r_["eta2"]=r_["ss"]/sst2; r_["omega2"]=(r_["ss"]-r_["df"]*sse/a2.loc["Residual","df"])/(sst2+sse/a2.loc["Residual","df"])
cell = df.groupby(["FatG","Geno"], observed=True).BMI.agg(["mean","std","count"]).reset_index()
cell["se"]=cell["std"]/np.sqrt(cell["count"])
R["anova2"] = dict(rows=rows, cells=cell.astype({"FatG":str,"Geno":str}).to_dict("records"),
                   lev=stats.levene(*[g.BMI for _,g in df.groupby(["FatG","Geno"],observed=True)], center="mean"))
R["anova2"]["lev"] = dict(F=R["anova2"]["lev"].statistic, p=R["anova2"]["lev"].pvalue, df1=8, df2=len(df)-9)
# simple effects: genotype within each fat group
se_ = []
for g, sub in df.groupby("FatG", observed=True):
    f = stats.f_oneway(*[sub.loc[sub.Geno==x,"BMI"] for x in ["TT","TA","AA"]])
    sl = smf.ols("BMI ~ Risk_Allele_Count", sub).fit()
    se_.append(dict(group=str(g), F=f.statistic, p=f.pvalue, slope=sl.params.iloc[1], slope_lo=sl.conf_int().iloc[1,0], slope_hi=sl.conf_int().iloc[1,1], n=len(sub)))
R["simple"] = se_

# ---------- Multiple linear regression
d = df.dropna(subset=["Fibre_g"]).copy()
d["Male"]=(d.Sex=="Male").astype(int); d["Urban"]=(d.Region=="Urban").astype(int)
d["PAL"]=pd.Categorical(d.Physical_Activity,["Active","Moderately active","Sedentary"])
def fitinfo(mod, name):
    X = mod.model.exog; names = mod.model.exog_names
    vif = {names[i]: variance_inflation_factor(X, i) for i in range(1, X.shape[1])}
    z = d.copy()
    std = {}
    ysd = d.BMI.std()
    out = dict(name=name, n=int(mod.nobs), R=np.sqrt(mod.rsquared), R2=mod.rsquared, aR2=mod.rsquared_adj, F=mod.fvalue, Fp=mod.f_pvalue,
               df1=int(mod.df_model), df2=int(mod.df_resid), AIC=mod.aic, BIC=mod.bic, RMSE=np.sqrt(mod.ssr/mod.nobs),
               coefs=[dict(term=n, b=mod.params[n], se=mod.bse[n], lo=mod.conf_int().loc[n,0], hi=mod.conf_int().loc[n,1], t=mod.tvalues[n], p=mod.pvalues[n], vif=vif.get(n)) for n in names],
               dw=sm.stats.durbin_watson(mod.resid), sw_p=stats.shapiro(mod.resid).pvalue, cooks_max=float(mod.get_influence().cooks_distance[0].max()))
    return out
m_a = smf.ols("BMI ~ Risk_Allele_Count", d).fit()
m_b = smf.ols("BMI ~ Risk_Allele_Count + Age_years + Male + C(PAL) + Urban + Energy_kcal + Fat_Energy_pct + Fibre_g", d).fit()
m_c = smf.ols("BMI ~ Risk_Allele_Count * Fat_Energy_pct + Age_years + Male + C(PAL) + Urban + Energy_kcal + Fibre_g", d).fit()
d["Fat_c"] = d.Fat_Energy_pct - d.Fat_Energy_pct.mean()
m_d = smf.ols("BMI ~ Risk_Allele_Count * Fat_c + Age_years + Male + C(PAL) + Urban + Energy_kcal + Fibre_g", d).fit()
m_vif = smf.ols("BMI ~ Risk_Allele_Count + Age_years + Male + C(PAL) + Urban + Energy_kcal + Carbohydrate_g + Fat_g + Protein_g + Fibre_g", d).fit()
R["mlr"] = [fitinfo(x,n) for x,n in [(m_a,"Model 1: crude"),(m_b,"Model 2: adjusted"),(m_c,"Model 3: interaction (raw)"),(m_d,"Model 3c: interaction (centred)"),(m_vif,"VIF demo")]]
cmp = anova_lm(m_b, m_c); R["mlr_cmp"] = dict(dR2=m_c.rsquared-m_b.rsquared, F=cmp.F.iloc[1], p=cmp["Pr(>F)"].iloc[1])
cmp1 = anova_lm(m_a, m_b); R["mlr_cmp1"] = dict(dR2=m_b.rsquared-m_a.rsquared, F=cmp1.F.iloc[1], p=cmp1["Pr(>F)"].iloc[1])
# standardised betas for model 2 (continuous)
sds = d[["BMI","Risk_Allele_Count","Age_years","Energy_kcal","Fat_Energy_pct","Fibre_g","Male","Urban"]].std()
R["std_b"] = {k: m_b.params[k]*sds[k]/sds["BMI"] for k in ["Risk_Allele_Count","Age_years","Energy_kcal","Fat_Energy_pct","Fibre_g","Male","Urban"]}
# predicted BMI by allele at fat 20,28,36 (model 3c others at mean / reference mix)
mean_fat = d.Fat_Energy_pct.mean()
R["pred_lines"] = [dict(fat=f, allele=a_, bmi=float(m_d.params["Intercept"] + m_d.params["Risk_Allele_Count"]*a_ + m_d.params["Fat_c"]*(f-mean_fat) + m_d.params["Risk_Allele_Count:Fat_c"]*a_*(f-mean_fat)
                    + m_d.params["Age_years"]*d.Age_years.mean() + m_d.params["Male"]*d.Male.mean() + m_d.params["Urban"]*d.Urban.mean()
                    + m_d.params["Energy_kcal"]*d.Energy_kcal.mean() + m_d.params["Fibre_g"]*d.Fibre_g.mean()
                    + m_d.params["C(PAL)[T.Moderately active]"]*(d.PAL=="Moderately active").mean() + m_d.params["C(PAL)[T.Sedentary]"]*(d.PAL=="Sedentary").mean()))
                    for f in (20,28,36) for a_ in (0,1,2)]
R["fat_mean"]=mean_fat
R["corr_energy_carb"] = d[["Energy_kcal","Carbohydrate_g"]].corr().iloc[0,1]

# ---------- Logistic regression T2D
L = df.copy(); L["y"]=(L["T2D"]=="Yes").astype(int); L["Male"]=(L.Sex=="Male").astype(int); L["FH"]=(L.Family_History_T2D=="Yes").astype(int)
L["Sed"]=(L.Physical_Activity=="Sedentary").astype(int)
L["PAL"]=pd.Categorical(L.Physical_Activity,["Active","Moderately active","Sedentary"])
def logi(formula, name):
    mod = smf.logit(formula, L).fit(disp=0)
    null = smf.logit("y ~ 1", L.loc[mod.model.data.row_labels]).fit(disp=0)
    n = mod.nobs; ll1, ll0 = mod.llf, null.llf
    mcf = 1-ll1/ll0; cs = 1-np.exp(2*(ll0-ll1)/n); nag = cs/(1-np.exp(2*ll0/n))
    pr = mod.predict(); y = mod.model.endog
    tjur = pr[y==1].mean()-pr[y==0].mean()
    pred = (pr>=.5).astype(int)
    tp=int(((pred==1)&(y==1)).sum()); tn=int(((pred==0)&(y==0)).sum()); fp=int(((pred==1)&(y==0)).sum()); fn=int(((pred==0)&(y==1)).sum())
    ci = mod.conf_int()
    X = mod.model.exog; names = mod.model.exog_names
    vif = {names[i]: variance_inflation_factor(X, i) for i in range(1, X.shape[1])}
    chi = 2*(ll1-ll0)
    return dict(name=name, n=int(n), dev=-2*ll1, AIC=mod.aic, BIC=mod.bic, chi=chi, chi_df=int(mod.df_model), chi_p=1-stats.chi2.cdf(chi, mod.df_model),
        mcf=mcf, cs=cs, nag=nag, tjur=tjur, auc=roc_auc_score(y, pr), tp=tp, tn=tn, fp=fp, fn=fn,
        acc=(tp+tn)/n, sens=tp/(tp+fn), spec=tn/(tn+fp),
        coefs=[dict(term=k, b=mod.params[k], se=mod.bse[k], z=mod.tvalues[k], p=mod.pvalues[k], OR=np.exp(mod.params[k]), lo=np.exp(ci.loc[k,0]), hi=np.exp(ci.loc[k,1]), vif=vif.get(k)) for k in names])
R["logit"] = [logi("y ~ Risk_Allele_Count", "Model 1: crude"),
              logi("y ~ Risk_Allele_Count + Age_years + Male + BMI + FH + C(PAL)", "Model 2: adjusted"),
              logi("y ~ Risk_Allele_Count + Age_years + Male + FH + C(PAL)", "Model 2b: no BMI")]
# ROC points for adjusted model
mod = smf.logit("y ~ Risk_Allele_Count + Age_years + Male + BMI + FH + C(PAL)", L).fit(disp=0)
from sklearn.metrics import roc_curve
fpr, tpr, thr = roc_curve(L.y, mod.predict())
idx = np.linspace(0, len(fpr)-1, 40).astype(int)
R["roc"] = [dict(fpr=float(fpr[i]), tpr=float(tpr[i])) for i in idx]
R["t2d_prev"] = L.y.mean()

json.dump(R, open("data/results.json","w"), indent=1, default=lambda o: o.item() if hasattr(o,"item") else str(o))
print(json.dumps({k:R[k] for k in ["hwe","chi3","chi2x2","chi_pal"]}, indent=1, default=lambda o: o.item() if hasattr(o,"item") else str(o)))
