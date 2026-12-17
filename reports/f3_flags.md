# F3 - Red flags, named entities, style

Computed on full_text (case, '!' and '$' kept). Prefixes: rf_ red flags (regex from
public scam advice, not tuned on EMSCAD), cnt_ contact/money counts, ner_ spaCy entities,
sty_ writing style. rf_ and ner_no_ columns are 0/1, so their mean = share of posts.

## Train: fake vs real

| feature | fake | real |
|---|---|---|
| rf_personal_email | 0.000 | 0.000 |
| rf_chat_app | 0.000 | 0.020 |
| rf_no_experience | 0.052 | 0.009 |
| rf_work_from_home | 0.130 | 0.063 |
| rf_earn_money | 0.242 | 0.035 |
| rf_urgent | 0.073 | 0.131 |
| rf_upfront_fee | 0.002 | 0.000 |
| rf_id_bank_request | 0.040 | 0.085 |
| rf_total | 0.539 | 0.342 |
| cnt_url | 0.559 | 0.624 |
| cnt_email | 0.252 | 0.071 |
| cnt_phone | 0.114 | 0.046 |
| cnt_money | 0.756 | 0.343 |
| ner_org | 7.831 | 8.981 |
| ner_gpe | 1.277 | 2.952 |
| ner_money | 0.492 | 0.265 |
| ner_person | 1.683 | 2.849 |
| ner_no_org | 0.052 | 0.061 |
| ner_no_gpe | 0.536 | 0.184 |
| sty_n_chars | 2123.873 | 2695.799 |
| sty_n_words | 313.262 | 409.625 |
| sty_caps_share | 0.062 | 0.047 |
| sty_allcaps_words | 8.414 | 7.329 |
| sty_exclamations | 0.524 | 0.661 |
| sty_avg_word_len | 5.378 | 5.317 |

## Same posts before -> after LLM rewriting

| feature | fake original | fake rewritten | real original | real rewritten |
|---|---|---|---|---|
| rf_personal_email | 0.000 | 0.000 | 0.000 | 0.000 |
| rf_chat_app | 0.016 | 0.016 | 0.023 | 0.020 |
| rf_no_experience | 0.078 | 0.099 | 0.016 | 0.008 |
| rf_work_from_home | 0.172 | 0.214 | 0.094 | 0.102 |
| rf_earn_money | 0.273 | 0.258 | 0.055 | 0.051 |
| rf_urgent | 0.094 | 0.103 | 0.125 | 0.106 |
| rf_upfront_fee | 0.000 | 0.000 | 0.008 | 0.008 |
| rf_id_bank_request | 0.047 | 0.052 | 0.055 | 0.059 |
| rf_total | 0.680 | 0.742 | 0.375 | 0.354 |
| cnt_url | 0.414 | 0.365 | 0.445 | 0.465 |
| cnt_email | 0.273 | 0.274 | 0.094 | 0.094 |
| cnt_phone | 0.062 | 0.060 | 0.055 | 0.047 |
| cnt_money | 0.859 | 1.095 | 0.414 | 0.406 |
| ner_org | 7.578 | 5.952 | 8.398 | 7.409 |
| ner_gpe | 1.156 | 1.079 | 2.797 | 2.827 |
| ner_money | 0.508 | 0.690 | 0.305 | 0.339 |
| ner_person | 2.164 | 1.198 | 2.461 | 1.862 |
| ner_no_org | 0.047 | 0.123 | 0.039 | 0.055 |
| ner_no_gpe | 0.617 | 0.595 | 0.219 | 0.240 |
| sty_n_chars | 2145.539 | 2048.575 | 2663.438 | 2600.902 |
| sty_n_words | 314.289 | 288.099 | 408.891 | 373.772 |
| sty_caps_share | 0.063 | 0.040 | 0.044 | 0.036 |
| sty_allcaps_words | 7.539 | 5.909 | 7.367 | 6.921 |
| sty_exclamations | 0.547 | 0.222 | 0.711 | 0.287 |
| sty_avg_word_len | 5.459 | 5.725 | 5.329 | 5.705 |
