#!/usr/bin/env python3
# text2sql.py
"""
Final Text2SQL single-file pipeline + FastAPI (async endpoints + background training)
Features:
 - Load q/sql pairs from CSV/XLSX or accept JSON payload
 - Optional SBERT retrieval for RAG-style prompts
 - LoRA training on T5 (Seq2Seq)
 - Constrained generation fallback
 - FastAPI endpoints: /health, /train (async background), /predict (async), /evaluate, /job/{job_id}
"""
import os
import re
import argparse
import json
import uuid
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from collections import Counter
import asyncio
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, DataCollatorForSeq2Seq
from transformers import Seq2SeqTrainer, Seq2SeqTrainingArguments, TrainingArguments
from datasets import Dataset
from peft import LoraConfig, get_peft_model, PeftModel

# Optional: sentence_transformers for retrieval
try:
    from sentence_transformers import SentenceTransformer
    _HAS_SBERT = True
except Exception:
    _HAS_SBERT = False

import sqlglot, sqlparse
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import uvicorn

# ----------------- Utilities -----------------
CLEAN_SQL_PAT = re.compile(r"```sql|```|<sql>|</sql>", flags=re.IGNORECASE)

def normalize_sql(sql_str: str) -> str:
    s = (sql_str or "").strip()
    if not s:
        return ""
    s = CLEAN_SQL_PAT.sub("", s).strip()
    try:
        node = sqlglot.parse_one(s, error_level='ignore')
    except Exception:
        node = None
    if node is None:
        try:
            return sqlparse.format(s, reindent=False, keyword_case='upper').strip()
        except Exception:
            return s
    for dialect in ("sqlite","postgres","mysql", None):
        try:
            out = node.sql(dialect=dialect) if dialect else node.sql()
            try:
                return sqlparse.format(out, reindent=False, keyword_case='upper').strip()
            except Exception:
                return out
        except Exception:
            continue
    try:
        return sqlparse.format(s, reindent=False, keyword_case='upper').strip()
    except Exception:
        return s

def is_parseable(s: str) -> bool:
    if not s or str(s).strip() == "":
        return False
    try:
        node = sqlglot.parse_one(s, error_level='ignore')
        return node is not None
    except Exception:
        return False

def comp_f1(pred_list: List[str], gold_list: List[str]) -> float:
    pred = [p.lower().strip() for p in pred_list if p]
    gold = [g.lower().strip() for g in gold_list if g]
    if not pred and not gold:
        return 1.0
    if not pred or not gold:
        return 0.0
    common = Counter(pred) & Counter(gold)
    num_same = sum(common.values())
    prec = num_same / len(pred) if pred else 0.0
    rec = num_same / len(gold) if gold else 0.0
    if prec + rec == 0:
        return 0.0
    return 2 * prec * rec / (prec + rec)

def extract_components(sql_str: str) -> Dict[str, List[str]]:
    comps = {"select": [], "where": []}
    if not sql_str or str(sql_str).strip() == "":
        return comps
    try:
        node = sqlglot.parse_one(sql_str, error_level='ignore')
        if node is None:
            return comps
        exprs = node.args.get('expressions') or []
        comps['select'] = [e.sql() for e in exprs]
        where = node.args.get('where')
        if where:
            comps['where'] = [where.sql()]
    except Exception:
        pass
    return comps

def semantic_equal(pred_sql: str, gold_sql: str) -> bool:
    try:
        npred = normalize_sql(pred_sql).strip() if pred_sql else ""
        ngold = normalize_sql(gold_sql).strip() if gold_sql else ""
        if not npred or not ngold:
            return False
        pred_parse = is_parseable(npred)
        gold_parse = is_parseable(ngold)
        if not pred_parse and not gold_parse:
            return False
        pred_comp = extract_components(npred)
        gold_comp = extract_components(ngold)
        sel_pred = set([s.lower().strip() for s in pred_comp.get('select', [])])
        sel_gold = set([s.lower().strip() for s in gold_comp.get('select', [])])
        where_pred = set([s.lower().strip() for s in pred_comp.get('where', [])])
        where_gold = set([s.lower().strip() for s in gold_comp.get('where', [])])
        return sel_pred == sel_gold and where_pred == where_gold
    except Exception:
        return False

# ----------------- Data loading -----------------
def load_input(path: str, question_col='question', sql_col='gold_sql') -> pd.DataFrame:
    if path.endswith('.csv'):
        df = pd.read_csv(path)
    else:
        df = pd.read_excel(path)
    if question_col not in df.columns or sql_col not in df.columns:
        raise SystemExit(f"Input must contain columns: {question_col}, {sql_col}")
    if 'db_path' not in df.columns:
        df['db_path'] = None
    df = df[[question_col, sql_col, 'db_path']].rename(columns={question_col: 'question', sql_col: 'gold_sql', 'db_path': 'db_path'})
    df['question'] = df['question'].astype(str)
    df['gold_sql'] = df['gold_sql'].astype(str)
    return df

# ----------------- RAG / Retrieval helpers -----------------
def build_sbert_index(questions: List[str], model_name="all-MiniLM-L6-v2"):
    if not _HAS_SBERT:
        raise RuntimeError("sentence-transformers not installed; retrieval not available")
    sbert = SentenceTransformer(model_name)
    emb = sbert.encode(questions, convert_to_numpy=True, show_progress_bar=False)
    return sbert, emb

def retrieve_topk(sbert, emb_matrix, questions_list, query, k=6, exclude_index=None):
    q_emb = sbert.encode(query, convert_to_numpy=True)
    sims = (emb_matrix @ q_emb) / (np.linalg.norm(emb_matrix, axis=1) * (np.linalg.norm(q_emb) + 1e-8))
    idxs = np.argsort(-sims)
    out = []
    for idx in idxs:
        if exclude_index is not None and idx == exclude_index:
            continue
        out.append((questions_list[idx], int(idx)))
        if len(out) >= k:
            break
    return out

def make_prompt(question: str, retrieved_pairs: List[Tuple[str,int]], df_for_retrieval: pd.DataFrame, schema_snip: str = ""):
    parts = []
    if schema_snip:
        parts.append("Schema:\n" + schema_snip)
    if retrieved_pairs:
        ex = []
        for q_text, idx in retrieved_pairs:
            gold_sql = df_for_retrieval.iloc[idx]['gold_sql'] if (idx is not None and idx < len(df_for_retrieval)) else ""
            ex.append(f"Q: {q_text}\nSQL: {gold_sql}")
        parts.append("Retrieved examples:\n" + "\n\n".join(ex))
    parts.append(f"Question: {question}\n\nReturn only the SQL query (SQLite-compatible).")
    return "\n\n".join(parts)

# ----------------- Tokenize / Dataset -----------------
def prepare_tokenized_dataset(df_split, tokenizer, sbert=None, emb=None, questions_list=None, top_k=6, max_input_len=512, max_target_len=256, df_for_retrieval=None):
    prompts = []
    targets = []
    for i, r in df_split.reset_index(drop=True).iterrows():
        retrieved = []
        if sbert is not None and emb is not None and questions_list is not None:
            retrieved = retrieve_topk(sbert, emb, questions_list, r['question'], k=top_k, exclude_index=None)
        prompt = make_prompt(r['question'], retrieved, df_for_retrieval if df_for_retrieval is not None else df_split)
        prompts.append(prompt)
        targets.append(r['gold_sql'])
    ds = Dataset.from_dict({"input_text": prompts, "target_text": targets})
    def preprocess(batch):
        model_inputs = tokenizer(batch['input_text'], max_length=max_input_len, truncation=True, padding='max_length')
        with tokenizer.as_target_tokenizer():
            labels = tokenizer(batch['target_text'], max_length=max_target_len, truncation=True, padding='max_length')
        model_inputs['labels'] = labels['input_ids']
        return model_inputs
    tokenized = ds.map(preprocess, batched=True, remove_columns=ds.column_names)
    return tokenized

# ----------------- LoRA training -----------------
def train_lora(tokenized_train, tokenized_val, model_name, output_dir, epochs=3, batch_size=2, lr=2e-4, fp16=False):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    base_model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    lora_config = LoraConfig(r=8, lora_alpha=32, target_modules=["q","v"], lora_dropout=0.05, bias="none", task_type="SEQ_2_SEQ_LM")
    model = get_peft_model(base_model, lora_config)
    data_collator = DataCollatorForSeq2Seq(tokenizer, model=model)
    desired_args = {
        "output_dir": output_dir,
        "num_train_epochs": epochs,
        "per_device_train_batch_size": batch_size,
        "per_device_eval_batch_size": batch_size,
        "evaluation_strategy": "epoch",
        "save_strategy": "epoch",
        "learning_rate": lr,
        "logging_strategy": "steps",
        "logging_steps": 50,
        "save_total_limit": 2,
        "fp16": fp16,
        "predict_with_generate": True,
        "remove_unused_columns": False
    }
    try:
        from inspect import signature
        sig = signature(Seq2SeqTrainingArguments)
        supported = set(sig.parameters.keys())
        filtered = {k:v for k,v in desired_args.items() if k in supported}
        training_args = Seq2SeqTrainingArguments(**filtered)
    except Exception:
        try:
            sig2 = signature(TrainingArguments)
            supported2 = set(sig2.parameters.keys())
            filtered2 = {k:v for k,v in desired_args.items() if k in supported2}
            training_args = TrainingArguments(**filtered2)
        except Exception:
            training_args = TrainingArguments(output_dir=output_dir, num_train_epochs=epochs, per_device_train_batch_size=batch_size)
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_val,
        data_collator=data_collator,
        tokenizer=tokenizer
    )
    trainer.train()
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    return output_dir

# ----------------- Constrained generation (fallback) -----------------
SQL_KEYWORDS = {
    "select","from","where","and","or","group","by","order","limit","asc","desc",
    "as","sum","count","avg","min","max","join","left","right","inner","on","in",
    "distinct","having","between","like","is","null","not","case","when","then","else",
    "date_trunc","interval","cast","count(distinct)","coalesce"
}

def build_allowed_token_ids(tokenizer, table_col_names: List[str]):
    vocab = tokenizer.get_vocab()
    allowed = set()
    targets = [t.lower() for t in table_col_names if t and len(t)>1]
    punct = set([",","(",")",".","'","\"", "=", ">", "<", "-", "_", "*", "%", "/", "+"])
    for tok, tid in vocab.items():
        t = tok.lower().replace("▁","").replace("##","")
        # allow keywords substrings
        if any(kw in t for kw in SQL_KEYWORDS):
            allowed.add(tid); continue
        # allow punctuation tokens
        if t in punct:
            allowed.add(tid); continue
        # allow if contains any column/table substring
        for tgt in targets:
            if tgt in t:
                allowed.add(tid); break
        # allow numeric tokens
        if any(ch.isdigit() for ch in t):
            allowed.add(tid)
    for sp in [tokenizer.eos_token_id, tokenizer.pad_token_id, getattr(tokenizer, "bos_token_id", None)]:
        if sp is not None:
            allowed.add(sp)
    return allowed

def prefix_allowed_tokens_fn_factory(allowed_ids):
    def fn(batch_id, input_ids):
        return list(allowed_ids)
    return fn

def clean_output(txt: str) -> str:
    if not txt:
        return ""
    t = str(txt)
    t = CLEAN_SQL_PAT.sub("", t)
    if ';' in t:
        t = t[:t.rfind(';')+1]
    return t.strip()

def generate_predictions_constrained(model, tokenizer, device, prompts: List[str], table_col_names: List[str]=None, max_len=256, num_beams=4):
    model.eval()
    preds = []
    batch_size = 2
    allowed_ids = build_allowed_token_ids(tokenizer, table_col_names or [])
    prefix_fn = prefix_allowed_tokens_fn_factory(allowed_ids)
    for i in range(0, len(prompts), batch_size):
        batch = prompts[i:i+batch_size]
        inputs = tokenizer(batch, return_tensors='pt', padding=True, truncation=True).to(device)
        with torch.no_grad():
            try:
                outs = model.generate(**inputs, max_length=max_len, num_beams=num_beams, early_stopping=True, prefix_allowed_tokens_fn=prefix_fn)
            except Exception:
                outs = model.generate(**inputs, max_length=max_len, num_beams=num_beams, early_stopping=True)
        for o in outs:
            txt = tokenizer.decode(o, skip_special_tokens=True)
            preds.append(clean_output(txt))
    return preds

# ----------------- Evaluation / Save -----------------
def evaluate_split(df_split: pd.DataFrame, preds: List[str], out_csv: str):
    rows = []
    for q, g, p in zip(df_split['question'], df_split['gold_sql'], preds):
        n_pred = normalize_sql(p) if p else ""
        n_gold = normalize_sql(g) if g else ""
        pred_parse = is_parseable(n_pred)
        gold_parse = is_parseable(n_gold)
        pred_comp = extract_components(n_pred)
        gold_comp = extract_components(n_gold)
        if not pred_parse and not gold_parse:
            sel_f1 = 0.0; where_f1 = 0.0
        else:
            sel_f1 = comp_f1(pred_comp.get('select', []), gold_comp.get('select', [])) * 100
            where_f1 = comp_f1(pred_comp.get('where', []), gold_comp.get('where', [])) * 100
        exact = 1 if (n_pred.strip().lower() == n_gold.strip().lower()) else 0
        sem_eq = semantic_equal(p, g)
        rows.append({
            "question": q,
            "gold_sql": g,
            "pred_sql": p,
            "norm_gold": n_gold,
            "norm_pred": n_pred,
            "exact": int(exact),
            "semantic_exact": int(sem_eq),
            "pred_parseable": int(pred_parse),
            "gold_parseable": int(gold_parse),
            "select_f1": round(sel_f1, 2),
            "where_f1": round(where_f1, 2)
        })
    out = pd.DataFrame(rows)
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_csv, index=False)
    return out

def collect_table_col_names_from_sqls(df_combined):
    names = set()
    for s in df_combined['gold_sql'].astype(str).tolist():
        tokens = re.findall(r'[A-Za-z_][A-Za-z0-9_]{1,40}', s)
        for t in tokens:
            if len(t) > 1:
                names.add(t)
    return list(names)

# ----------------- FastAPI app (with async background training) -----------------
app = FastAPI(title="Text2SQL API")

# In-memory job store (non-persistent). For production use Redis/DB.
JOBS: Dict[str, Dict] = {}
EXECUTOR = ThreadPoolExecutor(max_workers=1)  # change if you want parallel background jobs (careful with GPU/CPU)

class TrainRequest(BaseModel):
    # Either provide 'data_path' (CSV/XLSX with cols question,gold_sql) OR 'pairs' list
    data_path: Optional[str] = None
    pairs: Optional[List[Dict[str,str]]] = None
    model_name: str = "t5-base"
    output_dir: str = "./models/text2sql_lora"
    epochs: int = 3
    batch_size: int = 1
    top_k: int = 6
    fp16: bool = False

class PredictRequest(BaseModel):
    question: str
    model_dir: str = "./models/text2sql_lora"
    schema: Optional[str] = None
    top_k: int = 6
    num_beams: int = 4
    max_len: int = 256
    use_retrieval: bool = False
    retrieval_df_path: Optional[str] = None  # optional sampled dataset for retrieval

class EvalRequest(BaseModel):
    data_path: str
    model_dir: str = "./models/text2sql_lora"
    results_dir: str = "./results"
    top_k: int = 6

@app.get("/health")
def health():
    return {"status": "ok"}

# helper that executes the actual training and updates JOBS
def _run_training_job(job_id: str, df: pd.DataFrame, params: dict):
    try:
        JOBS[job_id]["status"] = "running"
        JOBS[job_id]["detail"] = "started"
        # Prepare retrieval index if available
        sbert = None; emb = None; questions_all = None
        if params.get("top_k") and _HAS_SBERT:
            questions_all = df['question'].tolist()
            sbert, emb = build_sbert_index(questions_all)

        tokenizer = AutoTokenizer.from_pretrained(params.get("model_name", "t5-base"))
        # split again deterministically
        n = len(df)
        n_train = int(0.8 * n)
        n_val = int(0.1 * n)
        train_df = df.iloc[:n_train].reset_index(drop=True)
        val_df = df.iloc[n_train:n_train+n_val].reset_index(drop=True)

        tokenized_train = prepare_tokenized_dataset(train_df, tokenizer, sbert=sbert, emb=emb, questions_list=questions_all, top_k=params.get("top_k", 6), df_for_retrieval=df)
        tokenized_val = prepare_tokenized_dataset(val_df, tokenizer, sbert=sbert, emb=emb, questions_list=questions_all, top_k=params.get("top_k", 6), df_for_retrieval=df)

        out_dir = params.get("output_dir", "./models/text2sql_lora")
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        # call blocking train function
        model_dir = train_lora(tokenized_train, tokenized_val, params.get("model_name","t5-base"),
                                out_dir, epochs=params.get("epochs",3), batch_size=params.get("batch_size",1), fp16=params.get("fp16", False))
        JOBS[job_id]["status"] = "done"
        JOBS[job_id]["detail"] = "completed"
        JOBS[job_id]["model_dir"] = model_dir
    except Exception as e:
        JOBS[job_id]["status"] = "failed"
        JOBS[job_id]["detail"] = repr(e)

@app.post("/train")
async def api_train(req: TrainRequest):
    # basic validation & load dataframe (fail early)
    if req.data_path is None and req.pairs is None:
        raise HTTPException(status_code=400, detail="Provide data_path or pairs")
    if req.pairs is not None:
        df = pd.DataFrame(req.pairs)
        if 'question' not in df.columns or 'gold_sql' not in df.columns:
            raise HTTPException(status_code=400, detail="Pairs must have 'question' and 'gold_sql'")
        df['db_path'] = None
    else:
        if not os.path.exists(req.data_path):
            raise HTTPException(status_code=400, detail=f"data_path not found: {req.data_path}")
        df = load_input(req.data_path)

    n = len(df)
    if n < 2:
        raise HTTPException(status_code=400, detail="Need >=2 rows to train")

    # create job
    job_id = str(uuid.uuid4())
    JOBS[job_id] = {
        "status": "pending",
        "detail": "queued",
        "trained_on": n,
        "model_dir": None
    }

    # prepare params and submit job to executor (non-blocking)
    params = {
        "model_name": req.model_name,
        "output_dir": req.output_dir,
        "epochs": req.epochs,
        "batch_size": req.batch_size,
        "top_k": req.top_k,
        "fp16": req.fp16
    }

    # schedule background run
    loop = asyncio.get_running_loop()
    # use executor to run blocking training
    future = loop.run_in_executor(EXECUTOR, _run_training_job, job_id, df, params)
    # store future (not serializable) for debug if needed
    JOBS[job_id]["future"] = future

    return {"status": "started", "job_id": job_id, "trained_on": n, "model_dir": req.output_dir}

@app.get("/job/{job_id}")
async def get_job_status(job_id: str):
    if job_id not in JOBS:
        raise HTTPException(status_code=404, detail="job_id not found")
    info = JOBS[job_id].copy()
    info.pop("future", None)
    return info

@app.post("/predict")
async def api_predict(req: PredictRequest):
    # load model + tokenizer (blocking) but run generation in executor
    if not os.path.exists(req.model_dir):
        raise HTTPException(status_code=400, detail=f"model_dir not found: {req.model_dir}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        model = AutoModelForSeq2SeqLM.from_pretrained(req.model_dir).to(device)
        tokenizer = AutoTokenizer.from_pretrained(req.model_dir)
    except Exception:
        # fallback to adapter load
        base_name = "t5-base"
        try:
            base = AutoModelForSeq2SeqLM.from_pretrained(base_name)
            tokenizer = AutoTokenizer.from_pretrained(req.model_dir)
            model = PeftModel.from_pretrained(base, req.model_dir)
            model.to(device)
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Failed to load model: {repr(e)}")

    # optional retrieval
    retrieved = []
    df_for_retrieval = None
    if req.use_retrieval and req.retrieval_df_path:
        if not _HAS_SBERT:
            raise HTTPException(status_code=400, detail="Retrieval requested but sentence-transformers not installed on server")
        if not os.path.exists(req.retrieval_df_path):
            raise HTTPException(status_code=400, detail="retrieval_df_path not found")
        df_for_retrieval = load_input(req.retrieval_df_path)
        questions_all = df_for_retrieval['question'].tolist()
        sbert, emb = build_sbert_index(questions_all)
        retrieved = retrieve_topk(sbert, emb, questions_all, req.question, k=req.top_k)

    prompt = make_prompt(req.question, retrieved, df_for_retrieval if df_for_retrieval is not None else pd.DataFrame([{"question":req.question,"gold_sql":""}]), schema_snip=req.schema or "")

    # run generation in executor to avoid blocking event loop
    loop = asyncio.get_running_loop()
    def gen_fn():
        return generate_predictions_constrained(model, tokenizer, device, [prompt], table_col_names=[], max_len=req.max_len, num_beams=req.num_beams)
    preds = await loop.run_in_executor(EXECUTOR, gen_fn)
    return {"question": req.question, "prediction": preds[0] if preds else ""}

@app.post("/evaluate")
def api_evaluate(req: EvalRequest):
    # load dataset
    if not os.path.exists(req.data_path):
        raise HTTPException(status_code=400, detail="data_path not found")
    df = load_input(req.data_path)
    n = len(df)
    n_train = int(0.8 * n)
    n_val = int(0.1 * n)
    train = df.iloc[:n_train].reset_index(drop=True)
    val = df.iloc[n_train:n_train+n_val].reset_index(drop=True)
    test = df.iloc[n_train+n_val:].reset_index(drop=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if not os.path.exists(req.model_dir):
        raise HTTPException(status_code=400, detail=f"model_dir not found: {req.model_dir}")

    try:
        model = AutoModelForSeq2SeqLM.from_pretrained(req.model_dir).to(device)
        tokenizer = AutoTokenizer.from_pretrained(req.model_dir)
    except Exception:
        base = AutoModelForSeq2SeqLM.from_pretrained("t5-base")
        tokenizer = AutoTokenizer.from_pretrained(req.model_dir)
        model = PeftModel.from_pretrained(base, req.model_dir)
        model.to(device)

    def build_prompts(split_df):
        return [make_prompt(q, [], df) for q in split_df['question'].tolist()]

    prompts_train = build_prompts(train)
    prompts_val = build_prompts(val)
    prompts_test = build_prompts(test)

    table_col_names = collect_table_col_names_from_sqls(df)

    preds_train = generate_predictions_constrained(model, tokenizer, device, prompts_train, table_col_names=table_col_names)
    preds_val   = generate_predictions_constrained(model, tokenizer, device, prompts_val,   table_col_names=table_col_names)
    preds_test  = generate_predictions_constrained(model, tokenizer, device, prompts_test,  table_col_names=table_col_names)

    out_train = evaluate_split(train, preds_train, out_csv=os.path.join(req.results_dir, 'text2sql_eval_train.csv'))
    out_val   = evaluate_split(val,   preds_val,   out_csv=os.path.join(req.results_dir, 'text2sql_eval_val.csv'))
    out_test  = evaluate_split(test,  preds_test,  out_csv=os.path.join(req.results_dir, 'text2sql_eval_test.csv'))

    summary = {
        "train_exact_pct": round(100 * out_train['exact'].mean(), 2),
        "val_exact_pct": round(100 * out_val['exact'].mean(), 2),
        "test_exact_pct": round(100 * out_test['exact'].mean(), 2),
        "results_dir": req.results_dir
    }
    return {"summary": summary, "files_written": [os.path.join(req.results_dir, f) for f in ['text2sql_eval_train.csv','text2sql_eval_val.csv','text2sql_eval_test.csv']]}

# ----------------- CLI convenience -----------------
def cli_main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', required=False, help='CSV/XLSX path (cols: question, gold_sql)')
    parser.add_argument('--serve', action='store_true', help='Start FastAPI server (default host=0.0.0.0 port=8000)')
    args = parser.parse_args()
    if args.serve:
        uvicorn.run(app, host="0.0.0.0", port=8000)
    else:
        print("Run with --serve to start FastAPI server")

if __name__ == "__main__":
    cli_main()
    