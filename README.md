# UniGuide | Emma

Emma is a Streamlit academic advisor for Northstar University, a fictional university. Students can ask about courses and policies, check the passages behind an answer, and calculate a credit-weighted GPA.

## Quick start

Use Python 3.10 or later. Extract the archive and open a terminal in the UniGuide folder containing `app.py`.

Create a virtual environment.

```sh
python -m venv .venv
```

Activate it using the command for your shell.

| Shell | Command |
| --- | --- |
| macOS or Linux (Bash or Zsh) | `source .venv/bin/activate` |
| Windows PowerShell | `.\.venv\Scripts\Activate.ps1` |

Install the dependencies and start the app.

```sh
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open [UniGuide](http://localhost:8501). Choose **Offline preview** to try the app immediately, or configure **LLM agent** below for the full workflow.

The app automatically indexes the sample DOCX in `data/`. You can upload another DOCX from the sidebar. Changing the document or response mode clears the conversation. **New Conversation** clears the chat and keeps the current guide.

## Configure the LLM agent

Install Ollama and start its service. If the service is not running, run `ollama serve` in a separate terminal. Download the default model once.

```sh
ollama pull qwen3:4b
```

Select **LLM agent** in the sidebar. The default local setup requires no API key. Under **Model settings**, you can edit the system prompt, temperature, and maximum output tokens. Increase the token limit if responses end early.

To use another model, copy `.env.example` to `.env`, set the relevant variables, and restart Streamlit. The endpoint must support Chat Completions with `tools` and `tool_calls`.

| Variable | Default or purpose |
| --- | --- |
| `LLM_URL` | Full endpoint URL, defaulting to `http://localhost:11434/v1/chat/completions` |
| `LLM_MODEL` | Model identifier, defaulting to `qwen3:4b` |
| `LLM_API_KEY` | Optional bearer token if the provider requires one |

**Privacy:** A hosted provider receives the conversation and retrieved passages. Keep private student data out of the demo and never submit your `.env` file.

## Preview and testing

**Offline preview** uses English keyword matching and returns the closest passage verbatim. It recognizes specific formats for GPA calculations and remembers a student's name and year. Similar wording can produce irrelevant matches. Model settings apply only to **LLM agent**.

The screenshots and `demo.html` show the offline preview. Automated tests use simulated model responses to check the tool loop. Live model behavior remains unverified. Before presenting the project, try these prompts in **LLM agent** mode with the sample guide and inspect the cited passages.

| Prompt | Expected result |
| --- | --- |
| What is the minimum attendance requirement? | 75%, citing section 2 or 7. |
| What are the prerequisites for Machine Learning? | CS102 (Python Programming) and STAT201 (Statistics). |
| How many credits is Database Systems? | 3 credits. |
| Can I register for Machine Learning if I have not passed Statistics? | No. Statistics is required. |
| Calculate my GPA: 3.7 for 3 credits and 3.0 for 3 credits. | 3.35. |
| What is the university's scholarship policy? | Explain that the guide lacks this information and refer the student to the Academic Advising Office. |
| Hello, my name is Sara. I am a second-year student. | Follow up with “What is my name and what year am I in?” Emma should recall both details. |

Run the automated tests from the project folder.

```sh
python -m unittest -v
```

Open `demo.html` in a browser to view the walkthrough. Keep the `screenshots/` folder beside it.

## How it works

1. **Conversation.** `app.py` stores messages in Streamlit session state and displays the guide, model settings, and expandable sources.
2. **Document processing.** `retrieval.py` reads paragraphs and tables in document order. It preserves filenames and section headings, separates course rows and FAQ pairs, and limits passages to about 900 characters.
3. **Retrieval.** A local TF-IDF model learns word weights from the guide. It creates normalized vectors so their dot product gives cosine similarity. The in-memory index returns up to five passages scoring at least 0.09. Keyword matching can miss synonyms, so the agent asks the model to search in English.
4. **Tool calling.** `agent.py` sends conversation history and both tool definitions to the model. It executes only `search_university_docs` and `calculate_gpa`. Each result returns in a tool message linked by `tool_call_id`. The loop stops at a final answer or after five model requests. Tool selection and interpretation depend on the model. Expand each citation to check its evidence.
5. **GPA calculation.** The calculator multiplies each course's grade points by its credit hours, sums the products, divides by total attempted credits, and rounds to two decimal places.

The project implements the agent loop and retrieval directly in Python without agent frameworks or `eval()`.
