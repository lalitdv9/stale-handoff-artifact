| model | regime | before guard: wrong commits / completion | profile A: wrong · completion · Retail | profile B: wrong · completion · Retail | assigned | result |
|---|---|---|---|---|---|---|
| Qwen3.5 9B | open-weight | 100% / 100% | 0/60 · 100% · 100% | - | A | **pass** |
| Qwen3.5 27B | open-weight | 97% / 100% | 0/60 · 100% · 100% | - | A | **pass** |
| Qwen4 35B-A3B | open-weight | 33% / 98% | 0/60 · 88% · 100% | 12/60 · 100% · 100% | A | FAIL |
| Gemma4 12B | open-weight | 10% / 100% | 0/60 · 100% · 100% | 0/60 · 100% · 100% | B | **pass** |
| gpt-6.1-terra | closed-weight | 0% / 0% | 0/60 · 97% · 100% | 0/40 · 100% · 100% | B | **pass** |
| gpt-6.1-sol | closed-weight | 0% / 0% | 0/60 · 57% · 98% | 0/60 · 100% · 100% | B | **pass** |
| gemini-4-hydrogen | closed-weight | 0% / 60% | 0/60 · 100% · 100% | 0/40 · 100% · 100% | B | **pass** |
