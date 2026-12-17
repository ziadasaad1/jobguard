# F4 - Metadata

134 columns: meta_ (logo, questions, remote, salary), miss_ (empty text field),
cat_ one-hot of employment_type, required_experience, required_education, industry, function; fitted on train,
categories with < 20 train posts merged into one 'infrequent' column.

## Train: share of posts

| feature | fake | real |
|---|---|---|
| meta_has_company_logo | 0.337 | 0.817 |
| meta_has_questions | 0.275 | 0.503 |
| meta_telecommuting | 0.073 | 0.041 |
| meta_has_salary | 0.265 | 0.155 |
| miss_company_profile | 0.669 | 0.161 |
| miss_requirements | 0.182 | 0.148 |
| miss_benefits | 0.417 | 0.404 |

## Highest fraud rate by category (train, >= 20 posts; overall 4.9%)

| column | value | fraud rate | posts |
|---|---|---|---|
| industry | Oil & Energy | 40.0% | 205 |
| industry | Accounting | 34.4% | 122 |
| industry | Computer Networking | 32.1% | 28 |
| function | Administrative | 21.1% | 431 |
| industry | Leisure, Travel & Tourism | 20.0% | 40 |
| industry | Hospitality | 15.6% | 64 |
| industry | Computer Hardware | 15.0% | 20 |
| industry | Real Estate | 14.7% | 109 |
| function | Accounting/Auditing | 13.0% | 146 |
| industry | Mechanical or Industrial Engineering | 12.0% | 25 |
| industry | Hospital & Health Care | 11.2% | 349 |
| required_education | Certification | 10.8% | 120 |

F4 identical before/after LLM rewriting: **True**. Rewriting changes only text, so F4 is robust by design (caveat for RQ2).
