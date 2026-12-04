# Final summary: Prompt2Data

This file explains the whole project in plain English: what it does, how it works, what I tried, and what the results are. The facts come from the notebook and the script in this repo.

## 1. Summary

- **What it does:** Describe a dataset in plain words. An open language model creates realistic sample data (synthetic data) in CSV or JSON.
- **Model:** Meta Llama 3.1 8B Instruct, loaded in 4-bit.
- **Where it runs:** Google Colab with a GPU. The file is saved to Google Drive.
- **App:** A Gradio page: model, description, format (CSV or JSON).

## Words used in this file

| Word | Meaning |
|---|---|
| **Synthetic data** | Made-up data that looks real. It is useful for tests and demos when real data is private or missing. |
| **CSV / JSON** | 2 common text formats for tables and records. |
| **Token** | A small piece of text (about 3/4 of a word) that a model reads or writes. |
| **4-bit loading (NF4)** | The model stores each weight with 4 bits, so an 8B model fits on a small GPU. |
| **Decode** | Turn the model's token numbers back into text. |

## 2. Final algorithm and model

- **Model:** `meta-llama/Meta-Llama-3.1-8B-Instruct`.
- **4-bit loading:** bitsandbytes NF4 with double quantization and bfloat16 compute.
- **Prompting:** A long system prompt sets the rules. The model must infer column names and types and use realistic values. Every row must have the same shape, with no empty values and no repeats. The output must be only the data. The default size is 50 to 100 rows.

## 3. Inputs and outputs

| | What it is |
|---|---|
| **Input** | A dataset description and a format (CSV or JSON). |
| **Output** | A file `synthetic_dataset_<time>.csv` or `.json` in Google Drive, and a preview (first 2,500 characters) on the page. |

**1 example (made-up output).** Input: "student marks for 3 subjects", format CSV. The model should return only rows such as:

```
student_id,name,math,science,english
1,Aarav Shah,78,85,90
2,Meera Iyer,92,74,81
```

Because of the decode problem in section 8, the saved file today also starts with the prompt text before these rows.

## 4. Libraries and frameworks

- Python, PyTorch, Hugging Face Transformers, bitsandbytes, Hugging Face Hub
- Gradio (web page)
- Google Colab and Google Drive

## 5. Pipeline

1. Log in to Hugging Face (Llama needs access approval).
2. Build the chat messages: the system prompt plus the user description.
3. Load the tokenizer and the 4-bit model.
4. Generate up to 5,000 new tokens.
5. Decode the text. Free the model and clear the GPU memory.
6. Save the text as a CSV or JSON file in Google Drive.

## 6. How I checked the output

- **Manual reading:** The page shows a preview of the first 2,500 characters.
- **Not done:** The code does not parse the output as CSV or JSON. It does not check the row count, the empty values, or the repeats that the prompt asks for.
- **Error found:** The code decodes the full model output, so the saved file also holds the prompt text before the data.

## 7. What I tried

| What I tried | What it is | Result | What I learned |
|---|---|---|---|
| Llama 3.1 8B in 4-bit on Colab | An 8B open model in a small memory size | The model loads and runs | 4-bit loading makes an 8B model practical on a small GPU. |
| Strict output rules in the prompt | "Only the data, same shape, no empty values" | The model gives data with few extra words | Clear rules control the format. |

## 8. Problems and fixes

| Problem | Fix |
|---|---|
| The GPU ran out of memory after a few runs. | Delete the model and clear the GPU cache after each run. |
| Llama has no padding token. | Use the end-of-text token as the padding token. |
| The code decodes the full output, so the saved file also holds the prompt text. | Not fixed. Decode only the new tokens. |
| The output is not checked as valid CSV or JSON. | Not fixed. Parse the output before saving. |

## 9. How to repeat the result

| Item | What the repo has |
|---|---|
| Model | Fixed: Llama 3.1 8B Instruct, 4-bit NF4, up to 5,000 new tokens. |
| Randomness | The code sets no sampling settings and no seed, so the model uses its default settings. 2 runs can give different data. |
| Library versions | Not fixed. There is no `requirements.txt` file. |
| How to run | Open [Prompt2Data.ipynb](Prompt2Data.ipynb) in Google Colab with a GPU, log in to Hugging Face, and connect Google Drive. [prompt2data.py](prompt2data.py) holds the same code as a script. |

## 10. Impact and results

No measured results. This is a learning project. There is no data-quality score.

## 11. Lessons learned

- Decode only the newly generated tokens.
- Check generated data with a parser before you save it.
- 4-bit loading makes mid-size open models usable on small GPUs.
- Set a seed when you need the same data again.
