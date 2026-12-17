# Scam families (KMeans on TF-IDF of fake train posts)

599 fake train posts. LSA (TruncatedSVD 100 + normalise), KMeans k=8, seed 42, 20 restarts.

Silhouette by k (cosine): k=3: 0.105, k=4: 0.127, k=5: 0.134, k=6: 0.158, k=7: 0.175, k=8: 0.188, k=9: 0.205, k=10: 0.217
It rises slowly with no clear peak, so k=8 was chosen for readability.

| family | posts | top terms | example titles | main industry |
|---|---|---|---|---|
| 7 | 226 | service, work, experience, customer, management, skill, sales, must, include, business | Customer Service Representative / Payroll Clerk / Call Center Representative | Unknown |
| 1 | 126 | assistant, administrative, data entry, administrative assistant, entry, office, skill, data, receptionist, clerical | Administrative Assistant / Data Entry Admin/Clerical Positions - Work From Home / Cruise Staff Wanted *URGENT* | Accounting |
| 4 | 51 | no experience, cash, earn, no, free time, moneytok, money, fee, per day, part time | Network Marketing / Customer Service Rep / Immediate Staff Needed For Cash Positions. | Unknown |
| 5 | 50 | data entry, typing, entry, home, internet access, work home, get start, computer internet, internet, earn | Home Based Payroll Typist/Data Entry Clerks Positions Available / Payroll Data Coordinator Positions - Earn $100-$200 Daily / Home Based Payroll Data Entry Clerk Position - Earn $100-$200 Daily | Unknown |
| 6 | 44 | signing bonus, signing, referral, perk, bonus, compensation package, recruiting, represent candidate, access perk, participate referral | Optical Sales / Optical / Sales / Senior Engineering Product Manager | Oil & Energy |
| 0 | 43 | aker, aker solution, oil gas, gas industry, oil, gas, global provider, industry engineering, recovery petroleum, field employ | HSE Manager / Assembly & Test Engineer / Project Subcontracting Manager | Oil & Energy |
| 3 | 43 | fiit, fiit leverage, professional fiit, professional venture, partner effort, exciting professional, recruitng model, recruitng, geographical cultural, cultural professional | Lawn and Maintenance Contractors / Property Preservation Field Crews / Technician Instrument & Controls | Oil & Energy |
| 2 | 16 | size business, financing, medium size, financing product, no credit, small medium, business owner, size, average, income | Account Sales Managers $80-$130,000/yr / Agency Sales Managers $150-$175,000/yr / Account Manager $80-$130,000/yr | Financial Services |

Figure: reports\figures\04_scam_families.png
