import pandas as pd
df = pd.read_csv("data/NutriGen_Teaching_Dataset_n1200.csv")
cb = [
("ParticipantID","ID","Unique participant code (NG0001-NG1200)","-"),
("Sex","Nominal","Biological sex","Male / Female"),
("Age_years","Continuous","Age at enrolment","years (25-70)"),
("Region","Nominal","Place of residence","Urban / Rural"),
("Physical_Activity","Ordinal","Self-reported physical activity level","Sedentary / Moderately active / Active"),
("Smoking","Nominal","Smoking status","Never / Former / Current"),
("Family_History_T2D","Nominal","Parent or sibling with type 2 diabetes","No / Yes"),
("FTO_rs9939609","Nominal","Genotype at FTO rs9939609 (A = risk allele, T = other allele)","TT / TA / AA"),
("Risk_Allele_Count","Continuous (0/1/2)","Number of A alleles - additive genetic model","0 = TT, 1 = TA, 2 = AA"),
("Dominant_Model","Nominal","Dominant model: any A allele vs none","A carrier (TA+AA) / Non-carrier (TT)"),
("Recessive_Model","Nominal","Recessive model: two A alleles vs fewer","AA / TT+TA"),
("Energy_kcal","Continuous","Total daily energy intake","kcal/day"),
("Carbohydrate_g","Continuous","Daily carbohydrate intake","g/day"),
("Protein_g","Continuous","Daily protein intake","g/day"),
("Fat_g","Continuous","Daily fat intake","g/day"),
("Fibre_g","Continuous","Daily dietary fibre intake","g/day"),
("Fat_Energy_pct","Continuous","Share of daily energy from fat","% of energy"),
("Fat_Intake_Group","Ordinal","Fat intake grouped by % energy from fat","Low fat (<25%) / Moderate fat (25-32%) / High fat (>32%)"),
("Height_cm","Continuous","Standing height","cm"),
("Weight_kg","Continuous","Body weight","kg"),
("BMI","Continuous","Body mass index = weight / height squared","kg/m2"),
("BMI_Category_Asian","Ordinal","BMI category using Asian-Indian cut-offs","Underweight <18.5 / Normal 18.5-22.9 / Overweight 23-24.9 / Obese >=25"),
("Obese_Asian","Nominal","Obese by Asian-Indian cut-off (BMI >= 25)","No / Yes"),
("Waist_cm","Continuous","Waist circumference","cm"),
("Hip_cm","Continuous","Hip circumference","cm"),
("Waist_Hip_Ratio","Continuous","Waist divided by hip","ratio"),
("SBP_mmHg","Continuous","Systolic blood pressure","mmHg"),
("DBP_mmHg","Continuous","Diastolic blood pressure","mmHg"),
("Fasting_Glucose_mgdl","Continuous","Fasting plasma glucose","mg/dL"),
("HbA1c_pct","Continuous","Glycated haemoglobin","%"),
("Fasting_Insulin_uIUml","Continuous","Fasting serum insulin","uIU/mL"),
("HOMA_IR","Continuous","Insulin resistance index = glucose (mg/dL) x insulin / 405","index"),
("Total_Cholesterol_mgdl","Continuous","Total cholesterol","mg/dL"),
("Triglycerides_mgdl","Continuous","Serum triglycerides","mg/dL"),
("HDL_mgdl","Continuous","HDL cholesterol","mg/dL"),
("LDL_mgdl","Continuous","LDL cholesterol","mg/dL"),
("T2D","Nominal","Type 2 diabetes status","No / Yes"),
]
cbd = pd.DataFrame(cb, columns=["Variable","Jamovi data type","Description","Units / levels"])
cbd["Missing (n)"] = [int(df[v].isna().sum()) for v in cbd.Variable]
cols = list(cbd.Variable)
df = df[cols]
df.to_csv("data/NutriGen_Teaching_Dataset_n1200.csv", index=False)
with pd.ExcelWriter("data/NutriGen_Teaching_Dataset_n1200.xlsx") as w:
    df.to_excel(w, sheet_name="Data", index=False)
    cbd.to_excel(w, sheet_name="Codebook", index=False)
    pd.DataFrame({"Note":[
      "SYNTHETIC TEACHING DATASET - every value was computer-generated. It does not describe real people.",
      "Built for the handbook 'Gene-Diet Interaction Analysis in Jamovi'. Relationships were built in on purpose so each test has something to show.",
      "Jamovi opens the first sheet (Data). Set data types as listed in the Codebook sheet before analysing.",
      "Blank cells are missing values (insulin, HOMA-IR, waist, hip, WHR, HbA1c, LDL, fibre)."]}).to_excel(w, sheet_name="README", index=False)
cbd.to_csv("data/codebook.csv", index=False)
print(cbd.to_string())
