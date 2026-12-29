# Subject branch: end-to-end test (commit a57579d)

| Image | Question (asked in Vietnamese) | Route | Answer (summarized) | Result | Notes |
|---|---|---|---|---|---|
| `1_winter-1` | How many people are in the photo? | subject | 1 person, on the right | Correct | |
| `3_ferret-snowey-day` | What is the subject of the photo? | subject | A ferret walking in the snow | Correct | |
| `8_2010-super-bikes` | What objects are in the photo? | subject | 3 motorcycles, 2 people, 3 helmets, 4 wheels | Partially correct | 3 of 4 motorcycles detected; heavy occlusion, with one bike showing only a wheel |
| `14_dock-10` | What is the subject of the photo? | subject | A wooden pier on a lake, with trees and sky, in autumn | Correct subject | Tree colors are accurate; "autumn" is the model's inference |
| `10_angel-bride-2013` | What text is in the photo? | subject | "Make-up Portfolio … 2013 …" | Partially correct | Small text in an unusual font; some recognition errors |

## Limitations

The subject branch was evaluated qualitatively on five images using Florence-2-base. The router sent all five questions to the correct branch. Given the small sample size, these results do not represent overall accuracy. Image descriptions and object names are returned in English, even when the question is in Vietnamese. Object detection may miss heavily occluded objects. OCR may be inaccurate for small text or unusual fonts, and in a separate test with `evidence.py`, it returned characters for an image containing no text. Image descriptions may also include inferences, such as the season. Finally, a combined question asking for both a measurement and the subject (e.g., "How bright is this photo and what is its subject?", asked in Vietnamese) is routed only to the subject branch.