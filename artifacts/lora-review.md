# Held-out Q&A review

These are manual fact checks of the eight recorded validation generations in [lora-samples.json](lora-samples.json). A full match must state the reference fact without adding a conflicting or unsupported claim. The model outputs are greedy generations from the base model and saved adapter.

| Question | Reference | LoRA assessment |
| --- | --- | --- |
| Annual leave | 24 days per year | Incorrect. It describes a monthly date. |
| Study rooms | Six | Incorrect. It refers to one study session. |
| New courses | First Monday of each month | Incorrect. It says the first day of the school year. |
| Personal days | Three per year | Incorrect. It gives office hours. |
| Course notes | Learning portal | Incorrect. It says Student Library. |
| Maximum grant | 1,000 dollars | Correct. The generated amount matches. |
| Attendance minimum | 80 percent | Incorrect. It gives four students. |
| Newsletter frequency | Monthly | Partial. Monthly matches, but the first-Monday detail is unsupported. |

The adapter fully matched 1/8 references under this rule. The base generations did not fully match any reference. These small, synthetic validation examples cannot establish general performance. Lower validation loss does not guarantee factual answers.
