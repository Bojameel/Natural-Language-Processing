# Hotel and restaurant assistant: intents and slots

IT9002 Natural Language Processing, individual project. Mohamed Jameel, 202608935, Bahrain Polytechnic.

When a customer only writes "yes, please", does it help to read what the assistant said just before? I tested this on
hotel and restaurant conversations from MultiWOZ 2.2. The project has two tasks: predicting what the customer wants
(search or book, hotel or restaurant), and finding the details in the message (hotel name, restaurant name, food type,
booking time). There is also a comparison with a prompted language model, and a small demo app.

## Results

Task 1, intent classification (2,473 test turns):

| Model | Macro-F1 | Accuracy |
|---|---|---|
| Majority class | 12.95 | 34.94 |
| Logistic regression, customer message only | 82.30 | 84.27 |
| Logistic regression, with the assistant's previous message | 89.66 | 91.59 |
| Linear SVM, with the previous message | 90.17 | 91.91 |
| DistilBERT, with the previous message | **92.26** | **93.65** |
| Qwen2.5-1.5B-Instruct, few-shot prompt | 53.59 | 69.19 |

Task 2, slot extraction (783 test spans, exact match):

| System | Micro-F1 |
|---|---|
| Dictionary of training values | 91.75 |
| DistilBERT, customer message only (chosen on development data) | 92.82 |
| DistilBERT, with the previous message | 93.78 |

The chosen model is not clearly better than the dictionary or clearly worse than the third one: the 95% intervals for
both differences include zero.

## Files

| File | What it does |
|---|---|
| `202608935_Task1.ipynb` | Loads the data, trains the intent models, compares them on the test set |
| `202608935_LLM.ipynb` | Runs Qwen on the same test turns and compares it with the Task 1 models |
| `202608935_Task2.ipynb` | Slot extraction: dictionary baseline, two DistilBERT models, error analysis |
| `202608935_Demo_App.ipynb` | Checks and starts the demo app |
| `202608935_Video_Demo.ipynb` | The notebook shown in the demo video |
| `202608935_Project_Report.docx` | The report |
| `task1_support.py`, `task1_analysis.py`, `task2_support.py`, `demo_app.py` | Code the notebooks use |
| `task1_shards.json` | Checksums of the dataset files |
| `scripts/` | Recompute the reported scores from the saved predictions |
| `annotations/` | Causes given to the sampled errors |
| `outputs/` | Saved predictions, tables and figures |

## Running it

1. Install PyTorch for your GPU, then `pip install -r requirements.txt`. The results came from Python 3.13.
2. Run the notebooks in this order: Task1, LLM, Task2, Demo_App, Video_Demo.

DistilBERT and Qwen need a GPU. The trained weights are too large for GitHub, so Task1 and Task2 have to run before
the app and the video notebook. To check the scores without training anything:

```
python scripts/verify_task1_outputs.py
python scripts/verify_task2_outputs.py
```

## Data

[MultiWOZ 2.2](https://github.com/budzianowski/multiwoz/tree/master/data/MultiWOZ_2.2) (MIT licence), commit
`fe0c8e65cfcd8462bd33c86e35f21addc84ca82b`. The notebooks download it and check every file.
