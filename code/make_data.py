import numpy as np, pandas as pd

rng = np.random.default_rng(20261219)
N = 1200

def clip(x, lo, hi):
    return np.clip(x, lo, hi)

sex = rng.choice(["Male", "Female"], N, p=[0.52, 0.48])
male = (sex == "Male").astype(int)
age = np.round(clip(rng.normal(46, 11, N), 25, 70)).astype(int)
region = rng.choice(["Urban", "Rural"], N, p=[0.58, 0.42])
urban = (region == "Urban").astype(int)
pal = rng.choice(["Sedentary", "Moderately active", "Active"], N, p=[0.36, 0.38, 0.26])
sed = (pal == "Sedentary").astype(int)
mod = (pal == "Moderately active").astype(int)
smoking = rng.choice(["Never", "Former", "Current"], N, p=[0.68, 0.12, 0.20])
famhx = rng.choice(["No", "Yes"], N, p=[0.68, 0.32])
fh = (famhx == "Yes").astype(int)

# FTO rs9939609: T (non-risk) / A (risk); A allele frequency 0.35, in HWE
q = 0.35
geno_n = rng.choice([0, 1, 2], N, p=[(1-q)**2, 2*q*(1-q), q**2])
geno = np.array(["TT", "TA", "AA"])[geno_n]

# Diet (24h recall / FFQ style)
energy = clip(rng.normal(2150 + 250*male + 80*urban, 420, N), 1100, 4200)
fat_pct = clip(rng.normal(27 + 2.5*urban, 6.5, N), 12, 48)          # % energy from fat
prot_pct = clip(rng.normal(12.5, 2.2, N), 7, 22)
carb_pct = 100 - fat_pct - prot_pct
fat_g = energy*fat_pct/100/9
prot_g = energy*prot_pct/100/4
carb_g = energy*carb_pct/100/4
fibre_g = clip(rng.normal(24 - 3*urban, 6, N) + (energy-2150)/300, 8, 50)
fat_group = pd.cut(fat_pct, [0, 25, 32, 100], labels=["Low fat (<25%)", "Moderate fat (25-32%)", "High fat (>32%)"]).astype(str)

# BMI with gene x diet interaction: A allele effect grows with fat intake
fat_c = (fat_pct - 28) / 6.5
allele_eff = 0.75 + 0.70*fat_c            # kg/m2 per A allele
bmi = (23.4 + 0.045*(age-46) - 0.35*male + 1.30*sed + 0.45*mod + 0.35*urban
       + 0.25*fat_c + 0.0009*(energy-2150) - 0.04*(fibre_g-22)
       + allele_eff*geno_n + rng.normal(0, 2.9, N))
bmi = clip(bmi, 16.5, 42)

height = np.where(male==1, rng.normal(167, 6.5, N), rng.normal(154, 6, N))
height = clip(height, 140, 190)
weight = bmi*(height/100)**2
bmi = weight/(height/100)**2

waist = clip(30 + 2.35*bmi + 6*male + 0.12*(age-46) + rng.normal(0, 4.5, N), 62, 135)
hip = clip(waist/(0.86 + 0.06*male + 0.002*(age-46) + rng.normal(0, 0.035, N)), 75, 145)
whr = waist/hip

# T2D
lp = (-1.75 + 0.20*(bmi-24) + 0.055*(age-46) + 0.95*fh + 0.30*sed
      + 0.22*geno_n + 0.25*male + 0.15*urban)
t2d_n = rng.binomial(1, 1/(1+np.exp(-lp)))
t2d = np.where(t2d_n==1, "Yes", "No")

fbg = np.where(t2d_n==1, rng.normal(148, 32, N), rng.normal(92, 9, N)) + 0.6*(bmi-24)
fbg = clip(fbg, 68, 320)
hba1c = clip(np.where(t2d_n==1, 7.6 + (fbg-148)/45, 5.3 + (fbg-92)/40) + rng.normal(0, 0.35, N), 4.2, 13.5)
insulin = clip(np.exp(rng.normal(np.log(8.5) + 0.05*(bmi-24) + 0.25*t2d_n, 0.45, N)), 1.5, 60)
homa = fbg*insulin/405

tg = clip(np.exp(rng.normal(np.log(135) + 0.025*(bmi-24) + 0.18*t2d_n + 0.10*male, 0.38, N)), 45, 650)
hdl = clip(rng.normal(47 - 5*male - 0.5*(bmi-24) - 2*t2d_n, 9, N), 22, 95)
ldl = clip(rng.normal(108 + 0.6*(age-46) + 1.2*(bmi-24) + 0.4*(fat_pct-28), 30, N), 35, 240)
tc = ldl + hdl + tg/5
sbp = clip(rng.normal(122 + 0.45*(age-46) + 0.9*(bmi-24) + 4*male + 3*t2d_n, 13, N), 90, 200)
dbp = clip(rng.normal(79 + 0.15*(age-46) + 0.5*(bmi-24) + 2*male, 8.5, N), 55, 120)

def asian_cat(b):
    return np.select([b < 18.5, b < 23, b < 25], ["Underweight", "Normal", "Overweight"], "Obese")

df = pd.DataFrame({
    "ParticipantID": [f"NG{str(i+1).zfill(4)}" for i in range(N)],
    "Sex": sex, "Age_years": age, "Region": region,
    "Physical_Activity": pal, "Smoking": smoking, "Family_History_T2D": famhx,
    "FTO_rs9939609": geno,
    "Risk_Allele_Count": geno_n,
    "Dominant_Model": np.where(geno_n >= 1, "A carrier (TA+AA)", "Non-carrier (TT)"),
    "Recessive_Model": np.where(geno_n == 2, "AA", "TT+TA"),
    "Energy_kcal": energy.round(0), "Carbohydrate_g": carb_g.round(1), "Protein_g": prot_g.round(1),
    "Fat_g": fat_g.round(1), "Fibre_g": fibre_g.round(1),
    "Fat_Energy_pct": fat_pct.round(1), "Fat_Intake_Group": fat_group,
    "Height_cm": height.round(1), "Weight_kg": weight.round(1), "BMI": bmi.round(2),
    "BMI_Category_Asian": asian_cat(bmi.round(2)),
    "Waist_cm": waist.round(1), "Hip_cm": hip.round(1), "Waist_Hip_Ratio": whr.round(3),
    "SBP_mmHg": sbp.round(0), "DBP_mmHg": dbp.round(0),
    "Fasting_Glucose_mgdl": fbg.round(0), "HbA1c_pct": hba1c.round(1),
    "Fasting_Insulin_uIUml": insulin.round(1), "HOMA_IR": homa.round(2),
    "Total_Cholesterol_mgdl": tc.round(0), "Triglycerides_mgdl": tg.round(0),
    "HDL_mgdl": hdl.round(0), "LDL_mgdl": ldl.round(0),
    "T2D": t2d,
})
df["Obese_Asian"] = np.where(df.BMI >= 25, "Yes", "No")

# realistic missingness (MCAR-ish, small)
for col, p in [("Fasting_Insulin_uIUml", .07), ("Hip_cm", .04), ("Waist_cm", .03),
               ("HbA1c_pct", .05), ("LDL_mgdl", .02), ("Fibre_g", .02)]:
    m = rng.random(N) < p
    df.loc[m, col] = np.nan
df.loc[df.Fasting_Insulin_uIUml.isna(), "HOMA_IR"] = np.nan
df.loc[df.Hip_cm.isna() | df.Waist_cm.isna(), "Waist_Hip_Ratio"] = np.nan

df.to_csv("data/NutriGen_Teaching_Dataset_n1200.csv", index=False)
print(df.shape); print(df.describe(include="all").T.iloc[:, :6])
