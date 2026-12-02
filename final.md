# Final summary: Prompt2Data

This file explains the whole project in plain English: what it does, how it works, what I tried, and what the results are. The facts come from the notebook and the script in this repo.

## 1. Summary

- **What it does:** Describe a dataset in plain words. An open language model creates realistic sample data (synthetic data) in CSV or JSON.
- **Model:** Meta Llama 3.1 8B Instruct, loaded in 4-bit.
- **Where it runs:** Google Colab with a GPU. The file is saved to Google Drive.
- **App:** A Gradio page: model, description, format (CSV or JSON).

## 2. Final algorithm and model

- **Model:** `meta-llama/Meta-Llama-3.1-8B-Instruct`.
- **4-bit loading:** bitsandbytes NF4 with double quantization and bfloat16 compute. The 8B model then fits on a Colab GPU.
- **Prompting:** A long system prompt sets the rules. The model must infer column names and types and use realistic values. Every row must have the same shape, with no empty values and no repeats. The output must be only the data. The default size is 50 to 100 rows.

## 3. Inputs and outputs

| | What it is |
|---|---|
| **Input** | A dataset description (for example "student marks for 3 subjects") and a format (CSV or JSON). |
| **Output** | A file `synthetic_dataset_<time>.csv` or `.json` in Google Drive, and a preview (first 2,500 characters) on the page. |

## 4. Libraries and frameworks

- Python, PyTorch, Hugging Face Transformers, bitsandbytes, Hugging Face Hub
- Gradio (web page)
- Google Colab and Google Drive

## 5. Pipeline

1. Log in to Hugging Face (Llama needs access approval).
2. Build the chat messages: system prompt plus the user description.
3. Load the tokenizer and the 4-bit model.
4. Generate up to 5,000 new tokens.
5. Decode the text. Free the model and clear the GPU memory.
6. Save the text as a CSV or JSON file in Google Drive.

## 6. What I tried

| What I tried | Result | What it taught me |
|---|---|---|
| Llama 3.1 8B in 4-bit on Colab | The model loads and runs | 4-bit makes an 8B model practical on a free or small GPU. |
| Strict output rules in the prompt | The model gives data with few extra words | Clear rules control the format. |
| Other models | Not tried (only Llama is in the menu) | - |

## 7. Problems and fixes

| Problem | Fix |
|---|---|
| The GPU ran out of memory after a few runs. | Delete the model and clear the GPU cache after each run. |
| Llama has no padding token. | Use the end-of-text token as the padding token. |
| The code decodes the full output, so the saved file also holds the prompt text before the data. | Not fixed. Decode only the new tokens. |
| The output is not checked as valid CSV or JSON. | Not fixed. Parse the output before saving. |

## 8. My own contribution

All commits in this repo are mine.

## 9. Impact and results

| Result | Value | Source |
|---|---|---|
| Data quality score | Not measured | - |
| Users | Not recorded in the repo | - |

## 10. Lessons learned

- Decode only the newly generated tokens.
- Validate generated data with a parser before you save it.
- 4-bit quantization makes mid-size open models usable on small GPUs.
