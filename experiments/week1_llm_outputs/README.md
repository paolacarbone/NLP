# Week 1 LLM comparison — output folder

Protocol: same prompt (pipeline/extraction_prompt_v0.md, part below the line),
fresh chat per run, attach one PDF from corpus/test_pdfs/, save the JSON reply here.

Naming: chatbot-version-paper.json
Examples:
  claude-sonnet4.5-Gall2021.json
  chatgpt-gpt4o-Gall2021.json
  gemini-2.5pro-Patel2024.json
  deepseek-v3-Freudenthaler2023.json
  lechat-mistral-large-Gall2021.json

15 runs total (5 chatbots x 3 papers). Record the model version shown in the
chatbot UI at the time of the run. Note any refusals, truncation, or
"can't read PDF" failures - those are results too.
