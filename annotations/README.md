# Error annotations

`task1_error_notes.csv` gives a cause and a short explanation for each of the 30 DistilBERT test errors in the
random review sample (`outputs/task1/errors_review_sample.csv`, drawn with seed 42). The Task 1 notebook merges these
notes into the error tables.

| Cause code | Meaning |
|---|---|
| `domain_not_named` | Neither turn says hotel or restaurant, so the service has to be guessed. |
| `gold_search_despite_booking_cue` | The customer asks to book, but the label is still a search intent. |
| `gold_booking_without_booking_cue` | The label is a booking intent, but the turn searches, declines or says nothing about booking. |
| `closing_turn_no_task_cue` | A thanks or goodbye turn; the label is carried over from earlier in the dialogue. |
| `mixed_search_and_booking_cues` | The turn both searches and books, so either label is defensible. |
| `model_missed_explicit_cue` | Clear wording that the model still got wrong. |

## Task 2

`task2_error_notes.csv` gives a cause for each of the 30 errors in the random review sample of the selected slot
model (`outputs/task2/errors_review_sample.csv`, seed 42).

| Cause code | Meaning |
|---|---|
| `missing_gold_span` | The prediction is a real mention of a slot value, but the turn has no annotation for it. |
| `partial_span` | The model tagged only part of a name or time. |
| `name_boundary` | The model's name is shorter or longer than the annotated one (an article or a location word). |
| `word_form_boundary` | The model tagged part of a word ("steak" in "steakhouses"). |
| `food_word_inside_name` | A food word inside a restaurant name was tagged as a food type. |
| `mention_not_request` | The value is mentioned but not requested (rejected, questioned or complained about). |
| `repeated_mention` | The value appears twice; only one occurrence is annotated. |
| `model_missed` | A clear slot value that the model did not tag. |
