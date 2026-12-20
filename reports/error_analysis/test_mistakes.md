# Error analysis: Voting-soft on TEST (threshold 0.2856, chosen on val)

10 false alarms + 10 misses (most confident first). Total test errors: 10 FP, 19 FN.

Feature pushes (words, metadata, flags, embedding dims) come from the LinearSVC member only; the ensemble also uses trees, GBRT and embeddings.

---

### 1. FALSE ALARM (real → flagged fake) · job 12458 · p(fraud) = 0.677 (threshold 0.286)

- **Title:** Surveyors / Order Takers  
- **Where / what:** Phoenix, AZ, US · Consumer Services · Customer Service · Part-time
- **Logo:** 0 · **Salary listed:** 1 · **Company profile empty:** 1 · **Words:** 201
- **Red flags fired:** earn_money
- **Closest TRAIN scam:** 0.24 · **closest TRAIN real post:** 0.173 (cosine, TF-IDF)
- **Features pushing toward FAKE (LinearSVC):** miss_company_profile (+0.25), rf_earn_money (+0.16), meta_has_salary (+0.14), phonetok (+0.13), call phonetok (+0.11), apply (+0.11)
- **Features pushing toward REAL (LinearSVC):** emb_59 (-0.13), service skill (-0.10), emb_57 (-0.07), reliable transportation (-0.07), emb_88 (-0.06), emb_13 (-0.06)
- **Suggested tags:** no company profile; no logo; salary listed; short post; red flags fired

> **Company profile:** (empty)
>
> **Description:** Get paid $12 per hour to walk 3 miles per day. Customer service skills are required. We train.Part-Time, 9AM to 1PM, perfect for semi-retired people or adults with school kids.Prior to employment, a full background check will be conducted. You must have reliable transportation to and from work.Positions available in Phoenix, Glendale, and Mesa.-To apply for the Phoenix location please call #PHONE_9ba4b0f5516f70a807cf47478d237afdcafad8c91a4f2a0b02…

**Final reason (fill in):** 

---

### 2. FALSE ALARM (real → flagged fake) · job 1670 · p(fraud) = 0.552 (threshold 0.286)

- **Title:** Office PA/Receptionist  
- **Where / what:** BRENTWOOD, TN, US · Health, Wellness and Fitness · Administrative · Full-time
- **Logo:** 0 · **Salary listed:** 1 · **Company profile empty:** 1 · **Words:** 103
- **Red flags fired:** none
- **Closest TRAIN scam:** 0.185 · **closest TRAIN real post:** 0.2 (cosine, TF-IDF)
- **Features pushing toward FAKE (LinearSVC):** miss_company_profile (+0.25), cat_function_Administrative (+0.17), meta_has_salary (+0.14), word (+0.10), answer (+0.09), ner_no_gpe (+0.09)
- **Features pushing toward REAL (LinearSVC):** cat_required_experience_Associate (-0.16), emb_59 (-0.13), reliable (-0.12), emb_57 (-0.09), client (-0.09), emb_48 (-0.08)
- **Suggested tags:** no company profile; no logo; salary listed; short post

> **Company profile:** (empty)
>
> **Description:** Job Duties Include: • Deliveries and pick ups as needed (must have reliable transportation) • Scanning Documents • Answering multi line phone system • Placing orders for office supplies • Greeting clients • Light data entry • General daily support for our Clients We are looking for someone who: • Is reliable • Is punctual, • Is eager to learn, • Can quickly prioritize job responsibilities • Can work independently but also in a team environment • …

**Final reason (fill in):** 

---

### 3. FALSE ALARM (real → flagged fake) · job 12242 · p(fraud) = 0.505 (threshold 0.286)

- **Title:** Teaching Assistant  
- **Where / what:** Jacksonville, FL, US · Unknown · Unknown · Unknown
- **Logo:** 0 · **Salary listed:** 0 · **Company profile empty:** 1 · **Words:** 29
- **Red flags fired:** none
- **Closest TRAIN scam:** 0.173 · **closest TRAIN real post:** 0.167 (cosine, TF-IDF)
- **Features pushing toward FAKE (LinearSVC):** miss_company_profile (+0.25), daily (+0.15), school diploma (+0.15), high school (+0.14), diploma equivalent (+0.13), assist (+0.13)
- **Features pushing toward REAL (LinearSVC):** emb_59 (-0.22), emb_48 (-0.10), sty_avg_word_len (-0.08), emb_39 (-0.07), cat_industry_Unknown (-0.07), full benefit (-0.07)
- **Suggested tags:** no company profile; no logo; short post

> **Company profile:** (empty)
>
> **Description:** Requirements: High school diploma or equivalent Description Assist the assigned teacher as requested in all areas of the daily classroom routine. Competitive salary with full benefits package.

**Final reason (fill in):** 

---

### 4. FALSE ALARM (real → flagged fake) · job 16784 · p(fraud) = 0.388 (threshold 0.286)

- **Title:** Urgent Requirement :iOS Developer for Qatar  
- **Where / what:** DA, QA · Unknown · Unknown · Unknown
- **Logo:** 1 · **Salary listed:** 0 · **Company profile empty:** 0 · **Words:** 256
- **Red flags fired:** urgent
- **Closest TRAIN scam:** 0.883 · **closest TRAIN real post:** 0.936 (cosine, TF-IDF)
- **Features pushing toward FAKE (LinearSVC):** emailtok call (+0.15), cat_required_experience_Unknown (+0.09), ms word (+0.09), emb_17 (+0.08), vam (+0.08), vam system (+0.07)
- **Features pushing toward REAL (LinearSVC):** meta_has_company_logo (-0.29), emb_43 (-0.12), emb_48 (-0.12), cat_industry_Unknown (-0.07), cat_function_Unknown (-0.07), emb_42 (-0.06)
- **Suggested tags:** near-copy of a train scam; red flags fired

> **Company profile:** VAM SYSTEMS is a Business Consulting, IT Solutions and Services company with operations in UAE, Qatar, Bahrain, USA, Australia, Singapore &amp; India. . We offers a comprehensive list of services in t…
>
> **Description:** Greetings from VAM SYSTEMS…..VAM SYSTEMS is a Business Consulting, IT Solutions and Services company with operations in UAE, Qatar, Bahrain, USA, Australia, Singapore &amp; India. We offers a comprehensive list of services in the field of IT infrastructure management, Cloud services, IT Consulting Services, Banking, Management Resources, Information Technology Development, Telecom, Aviation, Retail Management &amp; Government offerings.VAM SYSTEM…

**Final reason (fill in):** 

---

### 5. FALSE ALARM (real → flagged fake) · job 16823 · p(fraud) = 0.385 (threshold 0.286)

- **Title:** Administrative Assistant  
- **Where / what:** Washington, DC, US · Unknown · Unknown · Unknown
- **Logo:** 0 · **Salary listed:** 0 · **Company profile empty:** 0 · **Words:** 246
- **Red flags fired:** none
- **Closest TRAIN scam:** 0.187 · **closest TRAIN real post:** 0.542 (cosine, TF-IDF)
- **Features pushing toward FAKE (LinearSVC):** emailtok call (+0.25), lead organization (+0.13), administrative assistant (+0.10), administrative (+0.10), cat_required_experience_Unknown (+0.09), emb_17 (+0.07)
- **Features pushing toward REAL (LinearSVC):** emb_59 (-0.08), cat_industry_Unknown (-0.07), cat_function_Unknown (-0.07), emb_57 (-0.07), sty_avg_word_len (-0.06), emb_95 (-0.06)
- **Suggested tags:** no logo; short post

> **Company profile:** Rose is a recruiter with TRAK Services in Washington, DC, an agency with 30 years of experience recruiting and placing candidates in the DC area. TRAK primarily recruits for professional administrativ…
>
> **Description:** AA in Executive OfficeLeading Organization!Outstanding opportunity with a leading organization is looking to fill a crucial role in their executive office!&nbsp; &nbsp;In this position, you will manage all of the front office functions of the executive office.&nbsp; You will provide administrative support, including phone coverage, &nbsp;travel reimbursements for the CEO, maintain databases, &nbsp;work with board members, and be the first point o…

**Final reason (fill in):** 

---

### 6. FALSE ALARM (real → flagged fake) · job 779 · p(fraud) = 0.375 (threshold 0.286)

- **Title:** GREAT Bookkeeper Position Available  
- **Where / what:** Encino, CA, US · Food & Beverages · Accounting/Auditing · Full-time
- **Logo:** 1 · **Salary listed:** 1 · **Company profile empty:** 1 · **Words:** 158
- **Red flags fired:** urgent
- **Closest TRAIN scam:** 0.168 · **closest TRAIN real post:** 0.234 (cosine, TF-IDF)
- **Features pushing toward FAKE (LinearSVC):** miss_company_profile (+0.25), cat_function_Accounting/Auditing (+0.17), meta_has_salary (+0.14), efficient (+0.11), full-time (+0.09), word (+0.08)
- **Features pushing toward REAL (LinearSVC):** meta_has_company_logo (-0.29), knowledge microsoft (-0.07), client (-0.07), sty_avg_word_len (-0.07), emb_51 (-0.06), emb_42 (-0.06)
- **Suggested tags:** no company profile; salary listed; short post; red flags fired

> **Company profile:** (empty)
>
> **Description:** ARE YOU:• A person of integrity with great people skills?• A person with a positive outlook on life?• Able to multi-task and work under pressure?• Looking for full-time work with benefits?If so, look no further for your NEW CAREER!Our client, located in the beautiful San Fernando Valley, is looking to add a Bookkeeper to their Accounting Department ASAP!YOU WILL BE RESPONSIBLE FOR:• Filing• Invoicing using QuickBooks Pro• Collections• Financial s…

**Final reason (fill in):** 

---

### 7. FALSE ALARM (real → flagged fake) · job 10444 · p(fraud) = 0.366 (threshold 0.286)

- **Title:** Medical Receptionist/Scheduler  
- **Where / what:** Arlington, TX, US · Hospital & Health Care · Administrative · Part-time
- **Logo:** 1 · **Salary listed:** 1 · **Company profile empty:** 1 · **Words:** 189
- **Red flags fired:** none
- **Closest TRAIN scam:** 0.163 · **closest TRAIN real post:** 0.233 (cosine, TF-IDF)
- **Features pushing toward FAKE (LinearSVC):** miss_company_profile (+0.25), cat_function_Administrative (+0.17), meta_has_salary (+0.14), cat_required_education_High School or equivalent (+0.10), ner_no_gpe (+0.09), cat_employment_type_Part-time (+0.07)
- **Features pushing toward REAL (LinearSVC):** meta_has_company_logo (-0.29), cat_required_experience_Associate (-0.16), emb_59 (-0.13), emb_48 (-0.10), emb_57 (-0.09), sty_avg_word_len (-0.08)
- **Suggested tags:** no company profile; salary listed; short post

> **Company profile:** (empty)
>
> **Description:** ReGenesis Counseling &amp; Assessment Center-Arlington has an immediate openings for Medical Assistant/Receptionist. We are looking for energetic, compassionate, organized and experienced candidates to join our fast-growing team. Bilingual preferred. Medical office experience required. Job DescriptionUnder general supervision, schedules appointments for patients, assist with medical/lab procedures, front end collections, and accurately complete v…

**Final reason (fill in):** 

---

### 8. FALSE ALARM (real → flagged fake) · job 14064 · p(fraud) = 0.320 (threshold 0.286)

- **Title:** Staff Accountant  
- **Where / what:** Memphis, TN, US · Pharmaceuticals · Accounting/Auditing · Contract
- **Logo:** 0 · **Salary listed:** 1 · **Company profile empty:** 1 · **Words:** 69
- **Red flags fired:** none
- **Closest TRAIN scam:** 0.168 · **closest TRAIN real post:** 0.202 (cosine, TF-IDF)
- **Features pushing toward FAKE (LinearSVC):** miss_company_profile (+0.25), cat_function_Accounting/Auditing (+0.17), phonetok (+0.15), meta_has_salary (+0.14), reconcile (+0.09), ner_no_gpe (+0.09)
- **Features pushing toward REAL (LinearSVC):** cat_required_experience_Mid-Senior level (-0.09), emb_48 (-0.08), emb_59 (-0.08), emb_39 (-0.07), sty_avg_word_len (-0.07), independently team (-0.07)
- **Suggested tags:** no company profile; no logo; salary listed; short post

> **Company profile:** (empty)
>
> **Description:** Description:Research &amp; resolve intercompany reconciling items, Cash application, review and preparation of outsourcer metricsExcellent Excel skills, SAP Experience , work independently, team player, strong communication skills, Accounting background preferred. MUST HAVE AT LEAST 4 YEARS RELATED EXPERIENCERegards,Sagar Patchala| Sunrise Systems Inc.16 Pearl Street, Metuchen, NJ 08840#EMAIL_c75a77ad86243d0fcfabb72cb9d31711e6d048cca371d212693118…

**Final reason (fill in):** 

---

### 9. FALSE ALARM (real → flagged fake) · job 11123 · p(fraud) = 0.302 (threshold 0.286)

- **Title:** Hiring for all FOH and BOH Positions!  
- **Where / what:** Austin, TX, US · Restaurants · Unknown · Unknown
- **Logo:** 0 · **Salary listed:** 0 · **Company profile empty:** 1 · **Words:** 78
- **Red flags fired:** none
- **Closest TRAIN scam:** 0.117 · **closest TRAIN real post:** 0.145 (cosine, TF-IDF)
- **Features pushing toward FAKE (LinearSVC):** miss_company_profile (+0.25), daily (+0.11), ner_no_gpe (+0.09), cat_required_experience_Unknown (+0.09), good benefit (+0.07), emb_78 (+0.07)
- **Features pushing toward REAL (LinearSVC):** cat_industry_Restaurants (-0.18), emb_59 (-0.13), want (-0.10), emb_13 (-0.09), emb_95 (-0.08), emb_48 (-0.07)
- **Suggested tags:** no company profile; no logo; short post

> **Company profile:** (empty)
>
> **Description:** Trudy’s is always looking for the best!The benefits of working for Trudy’s include free meals, employee discounts, paid vacations, daily contests and bonuses. There is great advancement potential to bar and management positions. We want you to succeed!We want you to refer your friends too! If they stick with us for 6 months we’ll give you a $500 referral bonus and then we will give them 100 bucks too!

**Final reason (fill in):** 

---

### 10. FALSE ALARM (real → flagged fake) · job 6279 · p(fraud) = 0.295 (threshold 0.286)

- **Title:** Payroll Assistant   
- **Where / what:** Redwood City, CA, US · Unknown · Human Resources · Temporary
- **Logo:** 0 · **Salary listed:** 1 · **Company profile empty:** 1 · **Words:** 91
- **Red flags fired:** none
- **Closest TRAIN scam:** 0.227 · **closest TRAIN real post:** 0.23 (cosine, TF-IDF)
- **Features pushing toward FAKE (LinearSVC):** miss_company_profile (+0.25), meta_has_salary (+0.14), position require (+0.09), data (+0.09), ner_no_gpe (+0.09), cat_required_experience_Unknown (+0.09)
- **Features pushing toward REAL (LinearSVC):** cat_employment_type_Temporary (-0.12), along (-0.08), payroll (-0.08), client (-0.08), strong (-0.07), excel skill (-0.07)
- **Suggested tags:** no company profile; no logo; salary listed; short post

> **Company profile:** (empty)
>
> **Description:** Our client is currently in the middle of a migration to Kronos for their timekeeping and looking for assistance with data entry.This position will require someone witha strong data entry backgroundintermediate to strong excel skillsIt will be an added bonus if you have experience with Kronos and/or working in a payroll environment.We have a number of positions open for this assignment, please pass this along to anyone in your network that may be …

**Final reason (fill in):** 

---

### 11. MISS (fake → passed as real) · job 16803 · p(fraud) = 0.008 (threshold 0.286)

- **Title:** QA Compliance Specialist   
- **Where / what:** Raleigh, NC, US · Biotechnology · Accounting/Auditing · Contract
- **Logo:** 1 · **Salary listed:** 0 · **Company profile empty:** 0 · **Words:** 300
- **Red flags fired:** none
- **Closest TRAIN scam:** 0.27 · **closest TRAIN real post:** 0.213 (cosine, TF-IDF)
- **Features pushing toward FAKE (LinearSVC):** cat_function_Accounting/Auditing (+0.17), ner_no_gpe (+0.09), meet exceed (+0.09), engineering field (+0.08), assist (+0.07), year project (+0.07)
- **Features pushing toward REAL (LinearSVC):** meta_has_company_logo (-0.29), cat_required_education_Bachelor's Degree (-0.24), cat_required_experience_Associate (-0.16), emb_48 (-0.12), emb_59 (-0.11), experience (-0.08)
- **Suggested tags:** looks legit: profile + logo; new scam (no similar train scam); no red flags fired

> **Company profile:** Maynard Consulting Company has more than 20 years experience in the biotechnology, pharmaceutical, medical device, chemical, and validation engineering fields. In addition, we have over 10 years in pr…
>
> **Description:** Description: Coordinate and facilitate assessments and follow-up activities of third parties such as suppliers of raw materials, drug products, container-closure systems, and packaging/labeling materials; external contract laboratories; GMP service providers; and contract manufacturing organizations. Write follow-up letters and other communications to suppliers. Issue, track and report follow-up status for supplier questionnaires, supplier qualit…

**Final reason (fill in):** 

---

### 12. MISS (fake → passed as real) · job 2893 · p(fraud) = 0.009 (threshold 0.286)

- **Title:** Marketing Database Decision Strategy Consultant   
- **Where / what:** San Francisco, CA, US · Marketing and Advertising · Strategy/Planning · Full-time
- **Logo:** 0 · **Salary listed:** 1 · **Company profile empty:** 1 · **Words:** 529
- **Red flags fired:** chat_app
- **Closest TRAIN scam:** 0.138 · **closest TRAIN real post:** 0.215 (cosine, TF-IDF)
- **Features pushing toward FAKE (LinearSVC):** miss_company_profile (+0.25), meta_has_salary (+0.14), cat_required_experience_Unknown (+0.09), emb_17 (+0.06), emb_63 (+0.06), emb_78 (+0.05)
- **Features pushing toward REAL (LinearSVC):** emb_59 (-0.09), emb_48 (-0.09), emb_25 (-0.08), emb_43 (-0.08), sty_avg_word_len (-0.07), experience (-0.07)
- **Suggested tags:** new scam (no similar train scam)

> **Company profile:** (empty)
>
> **Description:** Looking for a modeling manager who is self-starting and proactive, wants to have an impact and own end to end results of their work. This modeling manager will be responsible for managing a team that develops predictive marketing models for Small Business credit product campaigns across multiple channels. Routine tasks will involve staff management and hands-on model development, technical documentation, oversight of model reviews and model imple…

**Final reason (fill in):** 

---

### 13. MISS (fake → passed as real) · job 4812 · p(fraud) = 0.016 (threshold 0.286)

- **Title:** Sir Awesome  
- **Where / what:** Tallinn, 37, EE · Broadcast Media · Education · Part-time
- **Logo:** 0 · **Salary listed:** 1 · **Company profile empty:** 1 · **Words:** 368
- **Red flags fired:** none
- **Closest TRAIN scam:** 0.043 · **closest TRAIN real post:** 0.375 (cosine, TF-IDF)
- **Features pushing toward FAKE (LinearSVC):** miss_company_profile (+0.25), meta_has_salary (+0.14), emb_25 (+0.08), emb_63 (+0.08), cat_employment_type_Part-time (+0.07), emb_68 (+0.06)
- **Features pushing toward REAL (LinearSVC):** emb_43 (-0.16), emb_9 (-0.12), cat_required_experience_Mid-Senior level (-0.09), emb_1 (-0.08), emb_90 (-0.08), emb_88 (-0.08)
- **Suggested tags:** new scam (no similar train scam); no red flags fired

> **Company profile:** (empty)
>
> **Description:** Lorem ipsum dolor sit amet, consectetur adipiscing elit. Etiam laoreet ultricies tellus tincidunt semper. Nulla facilisi. Aliquam mollis quam ipsum, sit amet tempus nibh imperdiet et. Donec sodales lobortis ante, a tempus enim lobortis a. Nunc sed consequat lacus, at aliquam lacus. Nunc vel felis sed ligula ultricies consequat. Pellentesque placerat eu enim nec mattis. Etiam vitae elementum purus, sit amet pharetra massa. Suspendisse eu tortor po…

**Final reason (fill in):** 

---

### 14. MISS (fake → passed as real) · job 6375 · p(fraud) = 0.024 (threshold 0.286)

- **Title:** Urgent position for SQL BI Tester  
- **Where / what:** Redmond, WA, US · Information Technology and Services · Information Technology · Contract
- **Logo:** 1 · **Salary listed:** 1 · **Company profile empty:** 1 · **Words:** 88
- **Red flags fired:** urgent
- **Closest TRAIN scam:** 0.224 · **closest TRAIN real post:** 0.203 (cosine, TF-IDF)
- **Features pushing toward FAKE (LinearSVC):** miss_company_profile (+0.25), meta_has_salary (+0.14), cat_function_Information Technology (+0.07), emb_63 (+0.06), emb_17 (+0.06), sql (+0.06)
- **Features pushing toward REAL (LinearSVC):** meta_has_company_logo (-0.29), cat_required_education_Bachelor's Degree (-0.24), emb_43 (-0.14), emb_48 (-0.11), experience (-0.10), emb_57 (-0.09)
- **Suggested tags:** new scam (no similar train scam)

> **Company profile:** (empty)
>
> **Description:** SQL BI Tester Location: Redmond, WADuration: 6+ Months This is a typical SQL database &amp; ETL tester role that we have fulfilled in the past,

**Final reason (fill in):** 

---

### 15. MISS (fake → passed as real) · job 11716 · p(fraud) = 0.029 (threshold 0.286)

- **Title:** Hiring for Software Web Applications Engineer  
- **Where / what:** Middletown, RI, US · Information Technology and Services · Information Technology · Full-time
- **Logo:** 0 · **Salary listed:** 1 · **Company profile empty:** 1 · **Words:** 145
- **Red flags fired:** none
- **Closest TRAIN scam:** 0.175 · **closest TRAIN real post:** 0.205 (cosine, TF-IDF)
- **Features pushing toward FAKE (LinearSVC):** miss_company_profile (+0.25), meta_has_salary (+0.14), job type (+0.08), emb_17 (+0.07), cat_function_Information Technology (+0.07), emb_63 (+0.06)
- **Features pushing toward REAL (LinearSVC):** emb_48 (-0.13), emb_59 (-0.11), emb_43 (-0.09), cat_required_experience_Mid-Senior level (-0.09), emb_57 (-0.09), experience (-0.08)
- **Suggested tags:** new scam (no similar train scam); no red flags fired

> **Company profile:** (empty)
>
> **Description:** Position :Software Web Applications EngineerJob Type : Full TimeJob Location : United States-Rhode Island-MiddletownUs work status required : EAD ,Green Card,US Citizens Job Requirements:• Minimum of five years recent experience in object oriented programming of desktop, mobile and web applications is required• Minimum of three years recent experience programming web applications using PHP, Javascript, HTML5, JQuery, JSON, XML is required. • Mini…

**Final reason (fill in):** 

---

### 16. MISS (fake → passed as real) · job 4968 · p(fraud) = 0.036 (threshold 0.286)

- **Title:** Military Benefits Advocate  
- **Where / what:** IL, US · Military · Project Management · Contract
- **Logo:** 1 · **Salary listed:** 1 · **Company profile empty:** 0 · **Words:** 373
- **Red flags fired:** work_from_home
- **Closest TRAIN scam:** 0.477 · **closest TRAIN real post:** 0.682 (cosine, TF-IDF)
- **Features pushing toward FAKE (LinearSVC):** meta_has_salary (+0.14), profit (+0.07), emb_63 (+0.06), emb_17 (+0.06), salesman (+0.06), dozen (+0.06)
- **Features pushing toward REAL (LinearSVC):** meta_has_company_logo (-0.29), cat_industry_infrequent_sklearn (-0.16), cat_required_experience_Associate (-0.16), rf_work_from_home (-0.12), emb_59 (-0.10), interest (-0.08)
- **Suggested tags:** looks legit: profile + logo

> **Company profile:** Anthony Warren is a Marketing and Advertising consultant. After completing one enlistment as a U.S. Marine at Quantico, VA, where he provided administrative support to the Lawyer for the Commandant of…
>
> **Description:** AWC WANTS YOU:We are looking for a talented and competitive Inside Telecommute Benefits Representative that thrives in a fact paced "not for profit" cycle environment. The successful candidate will play a fundamental role in achieving our ambitious customer and client acquisition and revenue growth objectives. You must be comfortable managing people or making dozens of calls per day, working with channel and military partners, generating interest…

**Final reason (fill in):** 

---

### 17. MISS (fake → passed as real) · job 6376 · p(fraud) = 0.057 (threshold 0.286)

- **Title:** HES Manager  
- **Where / what:** Houston, TX, US · Oil & Energy · Engineering · Full-time
- **Logo:** 0 · **Salary listed:** 0 · **Company profile empty:** 1 · **Words:** 621
- **Red flags fired:** none
- **Closest TRAIN scam:** 0.177 · **closest TRAIN real post:** 0.213 (cosine, TF-IDF)
- **Features pushing toward FAKE (LinearSVC):** miss_company_profile (+0.25), cat_industry_Oil & Energy (+0.24), ner_no_gpe (+0.09), cat_function_Engineering (+0.08), emb_78 (+0.06), balance (+0.05)
- **Features pushing toward REAL (LinearSVC):** cat_required_education_Bachelor's Degree (-0.24), emb_48 (-0.12), emb_43 (-0.12), emb_59 (-0.09), sty_avg_word_len (-0.08), emb_51 (-0.06)
- **Suggested tags:** new scam (no similar train scam); no red flags fired; long, detailed post

> **Company profile:** (empty)
>
> **Description:** Job Description WorleyParsons is committed to providing exceptional professional services to our customers in the energy, resource and complex process industries. Our services cover the full spectrum both in size and life cycle from the creation of new assets to services that sustain and enhance operating assets.Job Description: (i.e. duties, responsibilities, tasks, etc)HES activities including the calculation and control of HES budgets, staffin…

**Final reason (fill in):** 

---

### 18. MISS (fake → passed as real) · job 5354 · p(fraud) = 0.058 (threshold 0.286)

- **Title:** Sales Rep Needed $$$$$$$$$$$  
- **Where / what:** Montebello, CA, US · Unknown · Unknown · Unknown
- **Logo:** 0 · **Salary listed:** 0 · **Company profile empty:** 1 · **Words:** 253
- **Red flags fired:** none
- **Closest TRAIN scam:** 0.125 · **closest TRAIN real post:** 0.148 (cosine, TF-IDF)
- **Features pushing toward FAKE (LinearSVC):** miss_company_profile (+0.25), cat_required_experience_Unknown (+0.09), alliance (+0.07), emb_63 (+0.07), emb_78 (+0.07), yearly (+0.07)
- **Features pushing toward REAL (LinearSVC):** emb_48 (-0.09), emb_59 (-0.09), cat_industry_Unknown (-0.07), emb_57 (-0.07), sty_avg_word_len (-0.07), emb_25 (-0.07)
- **Suggested tags:** new scam (no similar train scam); no red flags fired

> **Company profile:** (empty)
>
> **Description:** Alliance is looking for people who are passionate about both the work they do and the life they live.​ We are a high energy, goal oriented organization who is seeking out like minded professionals to assist our organization in continued growth.​ Alliance is an industry leader in providing innovative point-of-sale (POS) payment acceptance capabilities -- and backing them up with service, financial strength and stability.We offer flexibility, uncap…

**Final reason (fill in):** 

---

### 19. MISS (fake → passed as real) · job 5074 · p(fraud) = 0.063 (threshold 0.286)

- **Title:** Junior Engineer/Engineering Technician  
- **Where / what:** San Jose, CA, US · Utilities · Engineering · Full-time
- **Logo:** 0 · **Salary listed:** 1 · **Company profile empty:** 1 · **Words:** 364
- **Red flags fired:** id_bank_request
- **Closest TRAIN scam:** 0.151 · **closest TRAIN real post:** 0.219 (cosine, TF-IDF)
- **Features pushing toward FAKE (LinearSVC):** miss_company_profile (+0.25), meta_has_salary (+0.14), cat_required_experience_Entry level (+0.08), cat_function_Engineering (+0.08), emb_17 (+0.07), emb_63 (+0.05)
- **Features pushing toward REAL (LinearSVC):** emb_48 (-0.12), emb_59 (-0.11), sty_avg_word_len (-0.08), cat_required_education_Associate Degree (-0.07), emb_42 (-0.07), emb_51 (-0.06)
- **Suggested tags:** new scam (no similar train scam)

> **Company profile:** (empty)
>
> **Description:** Founded in 1866, San Jose Water Company is an investor owned water company headquartered in Silicon Valley and is one of the largest and most technically sophisticated urban water system in the United States. We serve over 1 million people with high quality, life sustaining water, with an emphasis on exceptional customer service. We are actively seeking a talented, motivated and highly-productive Junior Engineer / Engineering Technician to join o…

**Final reason (fill in):** 

---

### 20. MISS (fake → passed as real) · job 2928 · p(fraud) = 0.063 (threshold 0.286)

- **Title:** LEAN Program Manager, Carol Stream, IL  
- **Where / what:** Carol Stream, IL, US · Unknown · Unknown · Unknown
- **Logo:** 0 · **Salary listed:** 0 · **Company profile empty:** 1 · **Words:** 487
- **Red flags fired:** none
- **Closest TRAIN scam:** 0.223 · **closest TRAIN real post:** 0.225 (cosine, TF-IDF)
- **Features pushing toward FAKE (LinearSVC):** miss_company_profile (+0.25), cat_required_experience_Unknown (+0.09), emb_63 (+0.08), emb_78 (+0.06), emb_17 (+0.06), skill write (+0.05)
- **Features pushing toward REAL (LinearSVC):** emb_59 (-0.09), emb_48 (-0.09), sty_avg_word_len (-0.08), cat_industry_Unknown (-0.07), cat_function_Unknown (-0.07), experience (-0.06)
- **Suggested tags:** new scam (no similar train scam); no red flags fired

> **Company profile:** (empty)
>
> **Description:** The LEAN Programs Manager will lead strategic, enterprise-level initiatives to deliver short term results as well as long term sustainability. This will include facilitating tactical and strategic kaizens with senior business leaders, promoting and guiding LEAN cultural transformation and coaching LEAN principles at various levels of the organization. LEAN Programs Manager will also be required to conduct training, and coach and mentor LEAN Facil…

**Final reason (fill in):** 

---
