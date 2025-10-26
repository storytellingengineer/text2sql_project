# Text2SQL Project

This repository explores **Natural Language to SQL Query Generation** using **Large Language Models (LLMs)** and **RAG-based approaches**.  
The goal is to build a system that accurately converts human-like questions into executable SQL queries for structured databases.

---

## Project Overview
This project demonstrates how fine-tuned transformer models can understand database schemas and generate context-aware SQL queries.  
It is inspired by research in **Text-to-SQL parsing** and integrates techniques like:
- Schema linking and encoding
- LoRA-based fine-tuning
- Evaluation using execution accuracy and exact match metrics
- Integration with **PICARD** for constrained decoding

---

## Key Features
- Fine-tuning T5 and CodeT5 models for text-to-SQL
- Dataset support for Spider and custom NL-SQL pairs
- Evaluation pipeline for accuracy and execution correctness
- RAG-based fallback retrieval for unseen queries
- Modular code for dataset preprocessing and schema embedding

---

## Tech Stack
- Python, PyTorch, Hugging Face Transformers  
- LoRA (PEFT) for efficient fine-tuning  
- SQLite / PostgreSQL for database simulation  
- Streamlit (for demo interface)  
- Evaluation: Exact Match & Execution Accuracy

---

## Current Work
- Implementing hybrid retrieval with embedding-based schema selection  
- Improving model generalization on complex queries  
- Adding support for zero-shot evaluation on unseen DB schemas  

---

## Example Output
**Input:**  
> "Show the names of employees who joined after 2020 and work in the Sales department."

**Generated SQL:**  
```sql
SELECT name FROM employees WHERE join_year > 2020 AND department = 'Sales';
```

---

## Research Context

This project is part of an ongoing exploration in Applied LLMs for Structured Data Understanding — focused on building interpretable and efficient systems for natural language interfaces to databases.
