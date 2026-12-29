# Model evaluation

Trained on 4000 synthetic resumes, tested on 1000 new ones (different seed). Pearson r / mean absolute error (percentile points) / high-vs-low accuracy.

| Model | Openness | Conscientiousness | Extraversion | Agreeableness | Emotional Stability | Mean r |
|---|---|---|---|---|---|---|
| No-skill baseline | 0.00 / 25.3 / 51% | 0.00 / 24.8 / 48% | 0.00 / 25.0 / 51% | 0.00 / 24.9 / 51% | 0.00 / 24.6 / 52% | 0.00 |
| Text only (TF-IDF) | 0.74 / 16.2 / 78% | 0.86 / 11.7 / 86% | 0.76 / 15.3 / 78% | 0.77 / 15.2 / 81% | 0.75 / 15.4 / 80% | 0.77 |
| Features only | 0.59 / 19.4 / 72% | 0.92 / 8.9 / 90% | 0.72 / 16.7 / 77% | 0.75 / 15.5 / 82% | 0.87 / 11.3 / 86% | 0.77 |
| Full model | 0.74 / 16.1 / 78% | 0.92 / 8.7 / 90% | 0.78 / 14.5 / 80% | 0.79 / 14.4 / 83% | 0.87 / 11.2 / 86% | 0.82 |

Ridge alpha chosen per trait (RidgeCV): Openness 1, Conscientiousness 3, Extraversion 1, Agreeableness 3, Emotional Stability 3

## Hand-written resumes (13/13 expected traits correct)

| Resume | Trait | Written to be | Predicted |
|---|---|---|---|
| Ayesha_Raza_UX_Designer.pdf | Openness | high | 97 ✓ |
| Ayesha_Raza_UX_Designer.pdf | Agreeableness | high | 93 ✓ |
| Daniel_Brooks_Sales_Manager.docx | Extraversion | high | 97 ✓ |
| Daniel_Brooks_Sales_Manager.docx | Emotional Stability | high | 97 ✓ |
| Daniel_Brooks_Sales_Manager.docx | Agreeableness | low | 6 ✓ |
| Hina_Malik_Auditor.txt | Conscientiousness | high | 95 ✓ |
| Hina_Malik_Auditor.txt | Extraversion | low | 20 ✓ |
| Hina_Malik_Auditor.txt | Openness | low | 27 ✓ |
| Omar_Siddiqui_Developer.txt | Conscientiousness | low | 3 ✓ |
| Omar_Siddiqui_Developer.txt | Emotional Stability | low | 28 ✓ |
| Sara_Lee_Nurse_Lead.txt | Agreeableness | high | 96 ✓ |
| Sara_Lee_Nurse_Lead.txt | Emotional Stability | high | 97 ✓ |
| Sara_Lee_Nurse_Lead.txt | Conscientiousness | high | 85 ✓ |

![evaluation](evaluation.png)

*Limits: the labels come from the generator, so held-out scores show how well the model recovers personality cues from resume language, not agreement with a validated psychometric test. The hand-written resumes check that it generalises beyond the templates.*